# Copyright 2023 AstroLab Software
# Author: Тимофей Пшеничный
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pandas as pd
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from py4j.protocol import Py4JError
from pyspark.errors import PySparkException
from pyspark.sql.utils import AnalysisException, ParseException


from fink_filters.ztf.filter_anomaly_notification import filter_utils

from fink_filters.tester import spark_unit_tests


# Accept row-local expressions, without subqueries, named parameters or user-defined functions.
FILTER_NODES = frozenset("""
    Literal UnresolvedAttribute UnresolvedFunction And Or Not EqualTo EqualNullSafe
    LessThan LessThanOrEqual GreaterThan GreaterThanOrEqual IsNull IsNotNull IsNaN
    IsTrue IsFalse IsNotTrue IsNotFalse In Like LikeAll LikeAny Between
    Add Subtract Multiply Divide IntegralDivide Remainder UnaryMinus UnaryPositive
    BitwiseAnd BitwiseOr BitwiseXor BitwiseNot Cast TryCast TryEval
    CaseWhen If Coalesce CurrentDate CurrentTimestamp
""".split())
FILTER_FUNCTIONS = frozenset("""
    abs acos asin atan atan2 ceil ceiling cos cosh exp floor ln log log10 log2
    pow power radians degrees round bround sign signum sin sinh sqrt tan tanh
    ascii contains endswith instr left length locate lower lcase
    ltrim right rtrim startswith substr substring translate
    trim upper ucase coalesce greatest least if ifnull nullif nvl nvl2 isnan
    nanvl pmod try_add try_subtract try_multiply try_divide try_mod
    current_date current_timestamp now year month day dayofmonth dayofweek
    dayofyear hour minute second date_add date_sub datediff date_trunc trunc
    to_date to_timestamp try_to_timestamp unix_date unix_timestamp
""".split())


def validate_spark_filter(frame, expression):
    """Parse safely, then let Spark resolve the predicate against the alert schema."""
    try:
        spark = frame.sparkSession
        parser = spark._jsparkSession.sessionState().sqlParser()
        pending = [(parser.parseExpression(expression), 0)]
        checked_functions = set()
        visited = 0
        while pending:
            node, depth = pending.pop()
            visited += 1
            kind = node.getClass().getSimpleName()
            if kind not in FILTER_NODES or depth > 40 or visited > 256:
                return None, "unsupported"
            if kind == "UnresolvedFunction":
                parts = node.nameParts()
                if parts.size() != 1:
                    return None, "unsupported"
                name = parts.apply(0).lower()
                if name not in FILTER_FUNCTIONS:
                    return None, "unsupported"
                if name not in checked_functions:
                    function = spark.catalog.getFunction(name)
                    if not (function.className or "").startswith(
                        "org.apache.spark.sql.catalyst.expressions."
                    ):
                        return None, "unsupported"
                    checked_functions.add(name)
            if kind == "UnresolvedAttribute" and node.nameParts().size() != 1:
                return None, "unsupported"
            children = node.children()
            pending.extend((children.apply(i), depth + 1) for i in range(children.size()))

        filtered = frame.filter(expression)
        # Force analysis without touching observations or sending anything.
        _ = filtered.schema
        return filtered, "valid"
    except ParseException:
        return None, "syntax"
    except AnalysisException:
        return None, "analysis"
    except (PySparkException, Py4JError):
        return None, "unsupported"


def select_candidates(frame, model, threshold, trick_par):
    scores = f"anomaly_score{model}"
    frame = frame.filter(f"not isnull({scores})")
    if frame.rdd.isEmpty():
        return pd.DataFrame(), None
    med = round(frame.select(scores).approxQuantile(scores, [0.5], 0.05)[0], 2)
    ranked = (
        frame.sort([scores], ascending=True)
        .limit(trick_par * threshold)
        .toPandas()
        .drop_duplicates(["objectId"])
    )
    upper_bound = np.max(ranked[scores].to_numpy()[:threshold])
    return ranked[ranked[scores] <= upper_bound].head(threshold), med


def anomaly_notification_(
    df_proc,
    threshold=10,
    send_to_tg=False,
    channel_id=None,
    send_to_slack=False,
    channel_name=None,
    trick_par=10,
    cut_coords=False,
    history_period=90,
    send_to_anomaly_base=False,
    timeout=25,
    model="",
    curve_last_days=None,
    custom_filter=None,
):
    """Create event notifications with a high `anomaly_score` value

    Notes
    -----
    Notifications can be sent to a Slack or Telegram channels.

    Parameters
    ----------
    df : Spark DataFrame
        Mandatory columns are:
            objectId : unique identifier for this object
            ra: Right Ascension of candidate; J2000 [deg]
            dec: Declination of candidate; J2000 [deg]
            rb: RealBogus quality score
            anomaly_score: Anomaly score
            timestamp : UTC time
    threshold: optional, int
        Number of notifications. Default is 10
    send_to_tg: optional, boolean
        If true, send message to Telegram. Default is False
    channel_id: str
        If `send_to_tg` is True, `channel_id` is the name of the
        Telegram channel.
    send_to_slack: optional, boolean
        If true, send message to Slack. Default is False
    channel_name: str
        If `send_to_slack` is True, `channel_name` is the name of the
        Slack channel.
    trick_par: int, optional
        Internal buffer to reduce the number of candidates while giving
        space to reach the `threshold`. Defaut is 10.
    cut_coords: bool
        If this is True, only objects from the area bounded
        by the following coordinates are considered:
            1) delta <= 20°
            2) alpha ∈ (160°, 240°)
    history_period: int
            Time period in days for which the number
            of references is calculated
    model: str
        Name of the model used.
        Name must start with a ‘_’ and be ‘_{user_name}’,
        where user_name is the user name of the model at https://anomaly.fink-portal.org/.
    timeout: int
        Timeout for Telegram, in seconds. Default is 25.
    send_to_anomaly_base: bool
        If True, notifications are uploaded to
        https://anomaly.fink-portal.org/ in the selected model's
        account. Only works for model != ‘’
    curve_last_days: int, optional
        The number of recent days for which the light curve is displayed
    custom_filter: str, optional
        Alert filtering condition



    Returns
    -------
    out: Pandas DataFrame
        Pandas DataFrame with anomaly information for the selected candidates

    Examples
    --------
    >>> import pyspark.sql.functions as F
    >>> from fink_utils.spark.utils import concat_col
    >>> from fink_science.ztf.ad_features.processor import extract_features_ad
    >>> from fink_science.ztf.anomaly_detection.processor import anomaly_score

    >>> df = spark.read.format('parquet').load('datatest/regular')
    >>> MODELS = ['_beta', ''] # '' corresponds to the model for a telegram channel
    >>> what = [
    ...     'jd', 'fid', 'magpsf', 'sigmapsf',
    ...     'magnr', 'sigmagnr', 'isdiffpos', 'distnr']

    >>> prefix = 'c'
    >>> what_prefix = [prefix + i for i in what]
    >>> for colname in what:
    ...    df = concat_col(df, colname, prefix=prefix)

    >>> # Add a fake distnr to skip dcmag computation
    >>> df = df\
            .withColumn('tmp', F.expr('TRANSFORM(cdistnr, el -> el + 100)'))\
            .drop('cdistnr').withColumnRenamed('tmp', 'cdistnr')

    >>> ad_args = [
    ...     'cmagpsf', 'cjd', 'csigmapsf', 'cfid', 'objectId',
    ...     'cdistnr', 'cmagnr', 'csigmagnr', 'cisdiffpos']

    >>> df = df.withColumn('lc_features', extract_features_ad(*ad_args))
    >>> for model in MODELS:
    ...     df = df.withColumn(f'anomaly_score{model}', anomaly_score("lc_features", F.lit(model)))

    >>> for model in MODELS:
    ...     df_proc = df.select(
    ...         'objectId', 'candidate.ra',
    ...         'candidate.dec', 'candidate.rb',
    ...         f'anomaly_score{model}', 'timestamp', 'candid')
    ...     df_out = anomaly_notification_(df_proc, send_to_tg=False,
    ...     send_to_slack=False, send_to_anomaly_base=True, model=model, custom_filter="objectId LIKE '%ZTF21%'")

    # Disable communication
    >>> df_proc = df.select(
    ...         'objectId', 'candidate.ra',
    ...         'candidate.dec', 'candidate.rb',
    ...         'anomaly_score', 'timestamp', 'candid')
    >>> pdf_anomalies = anomaly_notification_(df_proc, threshold=10,
    ...     send_to_tg=True, channel_id='@fink_test',
    ...     send_to_slack=False, channel_name=None, custom_filter="objectId LIKE '%ZTF21%'")

    # Check cut_coords
    >>> pdf_anomalies = anomaly_notification_(df_proc, threshold=10,
    ...     send_to_tg=False, channel_id=None,
    ...     send_to_slack=False, channel_name=None, cut_coords=True)

    # Not empty in this case
    >>> assert not pdf_anomalies.empty
    """
    validation = None
    if model and send_to_anomaly_base:
        threshold, custom_filter, validation = filter_utils.notification_overrides(
            model, threshold, custom_filter, timeout
        )
    if threshold == 0 and validation is None:
        return pd.DataFrame()

    # Filtering by coordinates
    if cut_coords:
        df_proc = df_proc.filter("dec <= 20 AND (ra >= 160 AND ra <= 240)")
        # We need to know the total number of objects per night which satisfy the condition on coordinates
        cut_count = df_proc.count()
    pdf_anomalies = None
    if validation is not None:
        token, expression = validation
        filtered, result = validate_spark_filter(df_proc, expression)
        if filtered is not None and threshold:
            try:
                pdf_anomalies, med = select_candidates(
                    filtered, model, threshold, trick_par
                )
            except (PySparkException, Py4JError):
                result = "execution"
        filter_utils.report_filter_validation(token, expression, result, timeout)

    if not threshold:
        return pd.DataFrame()
    if pdf_anomalies is None:
        default_frame = df_proc.filter(custom_filter) if custom_filter else df_proc
        pdf_anomalies, med = select_candidates(default_frame, model, threshold, trick_par)
    if pdf_anomalies.empty:
        return pdf_anomalies

    history_objects = filter_utils.get_an_history(history_period)

    tg_data, slack_data, base_data = [], [], []

    for _, row in pdf_anomalies.iterrows():
        gal = SkyCoord(
            ra=row.ra * u.degree, dec=row.dec * u.degree, frame="icrs"
        ).galactic
        oid = filter_utils.get_oid(row.ra, row.dec)
        t1a = f"**ID**: [{row.objectId}](https://ztf.fink-portal.org/{row.objectId})"
        t1b = f"ID: <https://ztf.fink-portal.org/{row.objectId}|{row.objectId}>"
        t_oid_1a = f"**DR OID (<1'')**: [{oid}](https://ztf.snad.space/view/{oid})"
        t_oid_1b = f"DR OID (<1''): <https://ztf.snad.space/view/{oid}|{oid}>"
        t2_ = f"**GAL coordinates**: {round(gal.l.deg, 6)},   {round(gal.b.deg, 6)}"
        t_ = f"""
**EQU**: {row.ra},   {row.dec}"""
        t2_ += t_
        t3_ = f"**UTC**: {str(row.timestamp)[:-3]}"
        t4_ = f"**Real bogus**: {round(row.rb, 2)}"
        t5_ = f"**Anomaly score**: {round(row[f'anomaly_score{model}'], 2)}"
        t5_ += f"""
Detected as top-{threshold} in the last {history_period} days: {history_objects[row.objectId] + 1} {"times" if (history_objects[row.objectId] + 1) > 1 else "time"}."""
        cutout, curve, cutout_perml, curve_perml = (
            filter_utils.get_data_permalink_slack(
                ztf_id=row.objectId, last_days=curve_last_days
            )
        )
        curve.seek(0)
        cutout.seek(0)
        cutout_perml = f"<{cutout_perml}|{' '}>"
        curve_perml = f"<{curve_perml}|{' '}>"
        if model == "":
            tg_data.append(
                (
                    f"""{t1a}
{t_oid_1a}
{t2_}
{t3_}
{t4_}
{t5_}""",
                    cutout,
                    curve,
                )
            )
            slack_data.append(f"""==========================
{t1b}
{t_oid_1b}
{t2_}
{t3_}
{t4_}
{t5_}
{cutout_perml}{curve_perml}""")
        base_data.append(
            (
                row.objectId,
                f"""{t1a}
{t_oid_1a}
{t2_}
{t3_}
{t4_}
{t5_}""".replace("\n", "  \n"),
                cutout,
                curve,
                row.candid,
            )
        )

    init_msg = f"Median anomaly score overnight: {med}."
    if cut_coords and model == "":
        init_msg += f"""
(of the objects in the sky area)
Sky area:
1) delta <= 20°
2) alpha ∈ (160°, 240°)
Total number of objects per night in the area: {cut_count}.
"""
    if send_to_slack:
        filter_utils.msg_handler_slack(slack_data, channel_name, init_msg)
    if send_to_tg:
        filter_utils.msg_handler_tg(tg_data, channel_id, init_msg, timeout=timeout)
    if model != "" and send_to_anomaly_base:
        filter_utils.load_to_anomaly_base(base_data, model, timeout=timeout)
    return pdf_anomalies


if __name__ == "__main__":
    """ Execute the test suite """

    # Run the test suite
    globs = globals()
    spark_unit_tests(globs)
