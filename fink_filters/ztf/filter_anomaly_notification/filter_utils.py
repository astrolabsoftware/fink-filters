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
import os
import logging
import re
import io
import time
import requests
from datetime import datetime, timedelta
from collections import Counter
import pandas as pd
import numpy as np
import json
from requests.exceptions import Timeout, ConnectionError, HTTPError


import matplotlib.pyplot as plt

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError


ANOMALY_BASE_URL = "https://anomaly.fink-broker.org:443"
logger = logging.getLogger(__name__)


def status_check(res, source="not defined", timeout=60):
    """Checks whether the request was successful.

    Notes
    -----
    In case of an error, sends information about the error to the @fink_test telegram channel

    Parameters
    ----------
    res : [Response, None] object
    source : source of log
    timeout: int
        Timeout in second. Default is 25.

    Returns
    -------
        result : bool
            True : The request was successful
            False: The request was executed with an error
    """
    if res is None or res.status_code != 200:
        url = "https://api.telegram.org/bot"
        url += os.environ["ANOMALY_TG_TOKEN"]
        method = url + "/sendMessage"
        time.sleep(8)
        requests.post(
            method,
            data={
                "chat_id": "@fink_test",
                "text": f"Source: {source}, error: {str((res.status_code if res is not None else ''))}, description: {(res.text if res is not None else '')}",
            },
            timeout=timeout,
        )
        return False
    return True


def send_post_request_with_retry(
    session: requests.Session,
    url: str,
    method: str = "POST",
    timeout=60,
    max_retries=3,
    backoff_factor=2,
    allowed_exceptions=(Timeout, ConnectionError, HTTPError),
    source="not defined",
    **kwargs,
) -> requests.Response:
    """
    Executes a POST request with automatic retry mechanism using a session.

    Notes
    -----
    This function sends a POST request and automatically retries in case of network-related
    failures. It uses exponential backoff between retries to avoid overwhelming the server.

    Parameters
    ----------
    session : requests.Session
        Active session object for maintaining persistent connections.
    url : str
        The URL to send the request to.
    timeout : int, optional
        Request timeout in seconds. Default is 30 seconds.
    max_retries : int, optional
        Maximum number of retry attempts. Default is 3.
    backoff_factor : int, optional
        Multiplier for exponential backoff delay (delay = backoff_factor * 2^attempt).
        Default is 2.
    allowed_exceptions : tuple, optional
        Tuple of exceptions that trigger a retry. Defaults to (Timeout, ConnectionError).
    source : str
        source of request
    **kwargs
        Additional keyword arguments passed to `requests.Session.post`.

    Returns
    -------
    requests.Response
        The server's response object.
    """
    for attempt in range(max_retries):
        try:
            if method == "POST":
                response = session.post(
                    url,
                    timeout=timeout,
                    **kwargs,
                )
            elif method == "GET":
                response = session.get(
                    url,
                    timeout=timeout,
                    **kwargs,
                )
            if response.status_code == 429:
                retry_after = (
                    response.json().get("parameters", {}).get("retry_after", 1)
                )
                time.sleep(retry_after)
                raise HTTPError("429 Too Many Requests", response=response)
            status_check(response, source)
            return response

        except allowed_exceptions as e:  # noqa: PERF203
            if attempt < max_retries - 1:
                files = kwargs.get("files")
                if files is not None:
                    for file in files.values():
                        file.seek(0)
                wait = backoff_factor * (2**attempt)
                status_check(
                    None,
                    f"Error: {e}. Retrying attempt {attempt + 1}/{max_retries} in {wait} seconds. ({source})",
                )
                time.sleep(wait)
            else:
                status_check(
                    None,
                    f"Failed after {max_retries} attempts. Last error: {e} ({source})",
                )
                raise
        except Exception as e:
            status_check(None, f"Unexpected error: {e} ({source})")
            raise


def get_an_history(delta_date=90):
    """Retrieve all anomaly data from Fink database

    Parameters
    ----------
    delta_date : int
        Time period in days for which objects are considered

    Returns
    -------
    res_obj : Counter
        object Counter of the following content:
            key : object ID
            value : number of top-10 hits for the period
    """
    session = requests.Session()
    history_data = send_post_request_with_retry(
        session=session,
        url="https://api.ztf.fink-portal.org/api/v1/anomaly",
        json={
            "n": 100000000,
            "columns": "i:objectId",
            "start_date": str((datetime.now() - timedelta(days=delta_date)).date()),
        },
        timeout=60,
        source="get_an_history",
    )
    if status_check(history_data, "checking history"):
        res_obj = Counter(
            pd.read_json(io.BytesIO(history_data.content))["i:objectId"].values
        )
        return res_obj
    return Counter()


def get_data_permalink_slack(
    ztf_id,
    last_days=None,
    slack_token_env="ANOMALY_SLACK_TOKEN",
    tg_token_env="ANOMALY_TG_TOKEN",
):
    """Loads cutout and light curve via the Fink API and copies them to the Slack server

    Parameters
    ----------
    ztf_id : str
        unique identifier for this object
    slack_token_env: str
        Environment variable holding the Slack bot token.
        It is used to send valid message.
        Default is ANOMALY_SLACK_TOKEN.
    tg_token_env: str
        Environment variable holding the Telegram bot token.
        It is used to redirect error messages.
        Default is ANOMALY_TG_TOKEN.
    last_days : int or None
        if set, include only the latest N days of observations.
        if None, include all available data (default)

    Returns
    -------
    cutout : BytesIO stream
        cutout image in png format
    curve : BytesIO stream
        light curve picture
    cutout_perml : str
        Link to the cutout image uploaded to the Slack server
    curve_perml : str
        Link to the light curve image uploaded to the Slack server

    """
    assert tg_token_env in os.environ, "A Telegram token is required!"
    assert slack_token_env in os.environ, "A Slack token is required!"
    cutout = get_cutout(ztf_id)
    curve = get_curve(ztf_id, last_days)
    session = requests.Session()

    slack_client = WebClient(os.environ[slack_token_env])
    try:
        curve.seek(0)
        cutout.seek(0)
        result = slack_client.files_upload_v2(
            file_uploads=[
                {"file": cutout, "title": "cutout"},
                {"file": curve, "title": "light curve"},
            ]
        )
        time.sleep(3)
    except (SlackApiError, AttributeError) as e:
        if e.response["ok"] is False:
            send_post_request_with_retry(
                session=session,
                url=f"https://api.telegram.org/bot{os.environ[tg_token_env]}/sendMessage",
                data={
                    "chat_id": "@fink_test",
                    "text": "{}: {}".format(ztf_id, e.response["error"]),
                },
                timeout=60,
                source="slack_api_error",
            )
            return cutout, curve, None, None
    return (
        cutout,
        curve,
        result["files"][0]["permalink"],
        result["files"][1]["permalink"],
    )


def msg_handler_slack(
    slack_data,
    channel_name,
    init_msg,
    slack_token_env="ANOMALY_SLACK_TOKEN",
    tg_token_env="ANOMALY_TG_TOKEN",
):
    """Slack handler

    Notes
    -----
    The function sends notifications to the "channel_name" channel of Slack.

    Parameters
    ----------
    slack_data: list
        List of lines. Each item is a separate notification
    channel_name: string
        Channel name in Slack
    init_msg: str
        Initial message
    slack_token_env: str
        Environment variable holding the Slack bot token.
        It is used to send valid message.
        Default is ANOMALY_SLACK_TOKEN.
    tg_token_env: str
        Environment variable holding the Telegram bot token.
        It is used to redirect error messages.
        Default is ANOMALY_TG_TOKEN.

    Returns
    -------
        None
    """
    assert tg_token_env in os.environ, "A Telegram token is required!"
    assert slack_token_env in os.environ, "A Slack token is required!"
    slack_client = WebClient(os.environ[slack_token_env])
    slack_data = [init_msg] + slack_data
    try:
        for slack_obj in slack_data:
            slack_client.chat_postMessage(
                channel=channel_name,
                text=slack_obj,
                blocks=[
                    {"type": "section", "text": {"type": "mrkdwn", "text": slack_obj}}
                ],
            )
            time.sleep(3)
    except SlackApiError as e:
        if e.response["ok"] is False:
            requests.post(
                "https://api.telegram.org/bot"
                + os.environ[tg_token_env]
                + "/sendMessage",
                data={"chat_id": "@fink_test", "text": e.response["error"]},
                timeout=60,
            )


def msg_handler_tg(tg_data, channel_id, init_msg, timeout=60):
    """Telegram handler

    Notes
    -----
    The function sends notifications to the "channel_id" channel of Telegram.

    Parameters
    ----------
    tg_data: list
        List of tuples. Each item is a separate notification.
        Content of the tuple:
            text_data : str
                Notification text
            cutout : BytesIO stream
                cutout image in png format
            curve : BytesIO stream
                light curve picture
    channel_id: string
        Channel id in Telegram
    init_msg: str
        Initial message
    timeout: int
        Timeout in seconds. Default is 25.

    Returns
    -------
        None
    """
    url = "https://api.telegram.org/bot"
    url += os.environ["ANOMALY_TG_TOKEN"]
    method = url + "/sendMediaGroup"
    session = requests.Session()

    res = send_post_request_with_retry(
        session=session,
        url=url + "/sendMessage",
        data={"chat_id": channel_id, "text": init_msg, "parse_mode": "markdown"},
        timeout=timeout,
        source="tg_init_message",
    )
    status_check(res, "sending to tg_channel (init)")
    time.sleep(10)

    inline_keyboard = {
        "inline_keyboard": [
            [
                {"text": "Anomaly", "callback_data": "ANOMALY"},
                {"text": "Not anomaly", "callback_data": "NOTANOMALY"},
            ]
        ]
    }

    for text_data, cutout, curve in tg_data:
        res = send_post_request_with_retry(
            session=session,
            url=method,
            params={
                "chat_id": channel_id,
                "media": json.dumps([
                    {
                        "type": "photo",
                        "media": "attach://second",
                        "caption": text_data,
                        "parse_mode": "markdown",
                    },
                    {"type": "photo", "media": "attach://first"},
                ]),
                "reply_markup": inline_keyboard,
            },
            files={
                "second": cutout,
                "first": curve,
            },
            timeout=timeout,
            source="tg_main_messages",
        )
        status_check(res, "sending to tg_channel (main messages)")
        time.sleep(15)


def load_to_anomaly_base(data, model, timeout=60):
    """Load anomaly data from user database

    Parameters
    ----------
    data: list
        Tuples containing the ZTF identifier, notification text, cutout,
        light curve and candidate ID.
    model: str
        Name of the model used.
        Name must start with a ‘_’ and be ‘_{user_name}’,
        where user_name is the user name of the model at https://anomaly.fink-portal.org/.
    timeout: int
        Timeout in second. Default is 25

    Returns
    -------
    NONE
    """
    username = model[1:]
    caption_account = "".join("\\" + char if char in "\\_*`[" else char for char in username)
    session = requests.Session()
    res = send_post_request_with_retry(
        session=session,
        url=f"{ANOMALY_BASE_URL}/user/signin",
        data={"username": username, "password": os.environ["ANOMALY_TG_TOKEN"]},
        timeout=timeout,
        source=f"load_to_anomaly_base_login_{username}",
    )
    if status_check(res, f"load_to_anomaly_base_login_{username}"):
        access_token = json.loads(res.text)["access_token"]
        tg_id_response = send_post_request_with_retry(
            method="GET",
            session=session,
            url=f"{ANOMALY_BASE_URL}/user/get_tgid/{username}",
            timeout=timeout,
            source="tg_id_loading",
        )
        tg_id = None
        if status_check(tg_id_response, "tg_id loading"):
            try:
                tg_id = int(tg_id_response.content.decode("utf-8").strip('"'))
            except ValueError:
                pass
        for ztf_id, text_data, cutout, curve, candid_id in data:
            cutout.seek(0)
            curve.seek(0)
            files = {"image1": cutout, "image2": curve}
            data_payload = {"description": text_data}
            params = {"ztf_id": ztf_id, "candid_id": candid_id}
            headers = {"Authorization": f"Bearer {access_token}"}
            response = send_post_request_with_retry(
                session=session,
                url=f"{ANOMALY_BASE_URL}/images/upload",
                files=files,
                params=params,
                data=data_payload,
                headers=headers,
                timeout=timeout,
                source="upload_to_anomaly_base",
            )
            if not status_check(response, "upload to anomaly base") or not tg_id:
                continue
            cutout.seek(0)
            curve.seek(0)
            try:
                uploaded = response.json()
            except ValueError:
                uploaded = None
            card_id = uploaded.get("id") if isinstance(uploaded, dict) else None
            if not isinstance(card_id, str) or not re.fullmatch(r"[0-9a-f]{24}|[1-9][0-9]{0,18}", card_id):
                # Older Anomaly Base versions can report upload errors with HTTP 200.
                logger.warning("Anomaly Base did not return a card ID for %s (%s).", ztf_id, username)
                continue

            key = uploaded.get("telegram_feedback_key")
            keyboard = [[{"text": "Open Notifications", "url": f"{ANOMALY_BASE_URL}/#notifications"}]]
            if isinstance(key, str) and re.fullmatch(r"[0-9a-f]{24}", key):
                keyboard.insert(0, [
                    {"text": "Anomaly", "callback_data": f"v2:A:{card_id}:{key}"},
                    {"text": "Not anomaly", "callback_data": f"v2:NA:{card_id}:{key}"},
                ])
            res = send_post_request_with_retry(
                session=session,
                url=f"https://api.telegram.org/bot{os.environ['ANOMALY_TG_TOKEN']}/sendMediaGroup",
                params={
                    "chat_id": tg_id,
                    "media": json.dumps([
                        {
                            "type": "photo",
                            "media": "attach://second",
                            "caption": f"Account: {caption_account}\n\n{text_data}",
                            "parse_mode": "markdown",
                        },
                        {"type": "photo", "media": "attach://first"},
                    ]),
                },
                files={
                    "second": cutout,
                    "first": curve,
                },
                timeout=timeout,
                source=f"individual_sending_to_{tg_id}",
            )
            if status_check(res, f"individual sending to {tg_id}"):
                res = send_post_request_with_retry(
                    session=session,
                    url=f"https://api.telegram.org/bot{os.environ['ANOMALY_TG_TOKEN']}/sendMessage",
                    json={
                        "chat_id": tg_id,
                        "text": f"Account: {username}\nFeedback for {ztf_id}:",
                        "reply_markup": {"inline_keyboard": keyboard},
                    },
                    timeout=timeout,
                    source=f"button_individual_sending_to_{tg_id}",
                )
                status_check(res, f"button individual sending to {tg_id}")


def get_oid(ra, dec):
    """Get OID from SNAD

    Notes
    -----
    The function determines the nearest ZTF DR OID by the given ra and dec.

    Parameters
    ----------
    dec: float
        Declination of candidate; J2000 [deg]
    ra: float
        Right Ascension of candidate; J2000 [deg]

    Returns
    -------
        out: str
            ZTF DR OID
    """
    try:
        r = requests.get(
            url=f"http://db.ztf.snad.space/api/v3/data/latest/circle/full/json?ra={ra}&dec={dec}&radius_arcsec=1"
        )
    except Exception:
        return None
    if not status_check(r, "get cross from snad"):
        return None
    oids = list(r.json().keys())
    if oids:
        return oids[0]
    return None


def get_cutout(ztf_id):
    """Load cutout image via Fink API

    Parameters
    ----------
        ztf_id : str
            unique identifier for this object

    Returns
    -------
        out : BytesIO stream
            cutout image in png format

    """
    # transfer cutout data
    r = requests.post(
        "https://api.ztf.fink-portal.org/api/v1/cutouts",
        json={"objectId": ztf_id, "kind": "Science", "output-format": "array"},
    )
    if not status_check(r, "Anomaly: get cutouts ({})".format(ztf_id)):
        return io.BytesIO()
    data = np.log(np.array(r.json()["b:cutoutScience_stampData"], dtype=float))
    plt.axis("off")
    plt.imshow(data, cmap="PuBu_r")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    buf.seek(0)
    return buf


def get_curve(ztf_id, last_days=None):
    """Load light curve image via Fink API and optionally plot only the latest data points (optional).

    Parameters
    ----------
        ztf_id : str
            unique identifier for this object
        last_days : int or None
            if set, include only the latest N days of observations.
            if None, include all available data (default)

    Returns
    -------
        out : BytesIO stream
            light curve picture
    """
    r = requests.post(
        "https://api.ztf.fink-portal.org/api/v1/objects",
        json={"objectId": ztf_id, "withupperlim": "True"},
    )
    if not status_check(r, "Anomaly: get curve ({})".format(ztf_id)):
        return io.BytesIO()

    # Format output in a DataFrame
    pdf = pd.read_json(io.BytesIO(r.content))

    # Convert JD to MJD
    pdf["mjd"] = pdf["i:jd"].apply(lambda x: x - 2400000.5)

    # Optionally filter by last N days
    if last_days is not None:
        latest_mjd = pdf["mjd"].max()
        pdf_filtered = pdf[pdf["mjd"] >= (latest_mjd - last_days)]
    else:
        pdf_filtered = pdf  # use all data

    plt.figure(figsize=(15, 6))

    colordic = {1: "C0", 2: "C1"}
    filter_dict = {1: "g band", 2: "r band"}

    for filt in np.unique(pdf_filtered["i:fid"]):
        if filt == 3:
            continue
        maskFilt = pdf_filtered["i:fid"] == filt

        # Valid points
        maskValid = pdf_filtered["d:tag"] == "valid"
        plt.errorbar(
            pdf_filtered[maskValid & maskFilt]["mjd"],
            pdf_filtered[maskValid & maskFilt]["i:magpsf"],
            pdf_filtered[maskValid & maskFilt]["i:sigmapsf"],
            ls="",
            marker="o",
            color=colordic[filt],
            label=filter_dict[filt],
        )

        # Upper limits
        maskUpper = pdf_filtered["d:tag"] == "upperlim"
        plt.plot(
            pdf_filtered[maskUpper & maskFilt]["mjd"],
            pdf_filtered[maskUpper & maskFilt]["i:diffmaglim"],
            ls="",
            marker="^",
            color=colordic[filt],
            markerfacecolor="none",
        )

        # Bad quality
        maskBadquality = pdf_filtered["d:tag"] == "badquality"
        plt.errorbar(
            pdf_filtered[maskBadquality & maskFilt]["mjd"],
            pdf_filtered[maskBadquality & maskFilt]["i:magpsf"],
            pdf_filtered[maskBadquality & maskFilt]["i:sigmapsf"],
            ls="",
            marker="v",
            color=colordic[filt],
        )

    plt.gca().invert_yaxis()
    plt.legend()
    plt.xlabel("Modified Julian Date")
    plt.ylabel("Difference magnitude")

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    return buf
