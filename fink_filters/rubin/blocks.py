# Copyright 2019-2026 AstroLab Software
# Author: Julien Peloton and Anais Moller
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
"""Blocks used to build filters"""

import pandas as pd
import numpy as np
from astropy.coordinates import SkyCoord

from fink_utils.xmatch.simbad import return_list_of_eg_host
from fink_utils.xmatch.vsx import return_list_of_stellar, return_list_of_nonstellar

from fink_filters.rubin.utils import (
    compute_diff_flux_from_mean,
    extract_flux_information_static,
    compute_mc_sampling_flux_rate,
    flux_to_apparent_mag,
    mag_rate_to_flux_rate,
)

BAD_VALUES = ["Unknown", "Fail", "Fail 504", None, np.nan]


def b_is_solar_system(is_sso: pd.Series) -> pd.Series:
    """Return alerts that are asteroids according to Rubin

    Parameters
    ----------
    is_sso: pd.Series of booleans
        `pred.is_sso`

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_is_solar_system")
    >>> df2.count()
    3
    """
    return is_sso


def b_outside_galactic_plane_20_deg(diaSource: pd.DataFrame) -> pd.Series:
    """Return alerts outside the galactic plane (+/- |20| deg)

    Parameters
    ----------
    diaSource: pd.DataFrame
        Field containing `ra` and `dec` in degree

    Returns
    -------
    out: pd.Series of booleans
        True if outside the plane. False otherwise

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_outside_galactic_plane_20_deg")
    >>> df2.count()
    27
    """
    coords = SkyCoord(
        diaSource.ra.astype(float), diaSource.dec.astype(float), unit="deg"
    )
    b = coords.galactic.b.deg
    mask_away_from_galactic_plane = np.abs(b) > 20
    return pd.Series(mask_away_from_galactic_plane)


def b_outside_galactic_plane_5_deg(diaSource: pd.DataFrame) -> pd.Series:
    """Return alerts outside the galactic plane (+/- |5| deg)

    Parameters
    ----------
    diaSource: pd.DataFrame
        Field containing `ra` and `dec` in degree

    Returns
    -------
    out: pd.Series of booleans
        True if outside the plane. False otherwise

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_outside_galactic_plane_5_deg")
    >>> df2.count()
    27
    """
    coords = SkyCoord(
        diaSource.ra.astype(float), diaSource.dec.astype(float), unit="deg"
    )
    b = coords.galactic.b.deg
    mask_away_from_galactic_plane = np.abs(b) > 5
    return pd.Series(mask_away_from_galactic_plane)


def b_xmatched_simbad_galaxy(simbad_otype: pd.Series) -> pd.Series:
    """Return alerts xmatched to a galaxy with SIMBAD.

    Parameters
    ----------
    simbad_otype : pd.Series
        Series of cross-matched SIMBAD types

    Returns
    -------
    out: pd.Series of bool
        Boolean series indicating galaxy or failed matches

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_xmatched_simbad_galaxy")
    >>> df2.count()
    0
    """
    f_galaxy = simbad_otype.isin(return_list_of_eg_host())
    return f_galaxy


def b_xmatched_simbad_unknown(simbad_otype: pd.Series) -> pd.Series:
    """Return alerts xmatched as unknown or failed with SIMBAD.

    Parameters
    ----------
    simbad_otype : pd.Series
        Series of cross-matched SIMBAD types

    Returns
    -------
    out: pd.Series of bool
        Boolean series indicating unknown or failed matches

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_xmatched_simbad_unknown")
    >>> df2.count()
    27
    """
    f_unknown = simbad_otype.isin(BAD_VALUES)
    return f_unknown


def b_xmatched_mangrove(mangrove_lum_dist: pd.Series) -> pd.Series:
    """Return alerts xmatched with a Mangrove galaxy.

    Parameters
    ----------
    mangrove_lum_dist : pd.Series
        Luminosity distance values from Mangrove/Glade catalog

    Returns
    -------
    out: pd.Series of booleans
        Boolean series indicating extragalactic sources with mangrove_lum_dist > 0

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_xmatched_mangrove")
    >>> df2.count()
    0
    """
    f_mangrove = mangrove_lum_dist > 0
    return f_mangrove


def b_xmatched_gaia_star(
    gaiadr3_DR3Name: pd.Series,
    gaiadr3_Plx: pd.Series,
    gaiadr3_e_Plx: pd.Series,
) -> pd.Series:
    """Return alerts xmatched to stars with good parallax with Gaia.

    Parameters
    ----------
    gaiadr3_DR3Name : pd.Series
        Gaia DR3 source names from cross-match
    gaiadr3_Plx : pd.Series
        Parallax values from Gaia cross-match
    gaiadr3_e_Plx : pd.Series
        Parallax errors from Gaia cross-match

    Returns
    -------
    out: pd.Series of booleans
        Boolean series indicating stellar sources with good parallax (Plx/e_Plx > 5)

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_xmatched_gaia_star")
    >>> df2.count()
    0
    """
    f_xmatched_star = ~gaiadr3_DR3Name.isin(BAD_VALUES)
    f_plx = gaiadr3_Plx / gaiadr3_e_Plx > 5  # select good parallaxes

    f_gaia = f_xmatched_star & f_plx
    return f_gaia


def b_xmatched_vsx_star(vsx_Type: pd.Series) -> pd.Series:
    """Return alerts xmatched with stellar sources from VSX catalogue.

    Parameters
    ----------
    vsx_Type: pd.Series
        VSX cross-match results

    Returns
    -------
    out: pd.Series of booleans
        Boolean series indicating stellar variable sources

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_xmatched_vsx_star")
    >>> df2.count()
    0
    """
    # All known tags except AGN
    f_vsx = vsx_Type.isin(return_list_of_stellar())
    return f_vsx


def b_xmatched_vsx(vsx_Type: pd.Series) -> pd.Series:
    """Return alerts xmatched with stellar and non-stellar sources from VSX catalogue.

    Parameters
    ----------
    vsx_Type: pd.Series
        VSX cross-match results

    Returns
    -------
    out: pd.Series of booleans
        Boolean series indicating successful VSX matches

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_xmatched_vsx")
    >>> df2.count()
    0
    """
    f_vsx = vsx_Type.isin(return_list_of_nonstellar() + return_list_of_stellar())
    return f_vsx


def b_is_rising(diaSource: pd.DataFrame, diaObject: pd.DataFrame) -> pd.Series:
    """Return alerts with rising lightcurve in one filter.

    Notes
    -----
    Uses any current flux measurement compared to its mean object
    measurement, taking into account errors.

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)
    diaObject: pd.DataFrame
        Full diaObject section of an alert (dictionary exploded)

    Returns
    -------
    out: pd.Series of booleans
        True if rising, False otherwise

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_is_rising")
    >>> df2.count()
    1
    """
    # FIXME: get rid of SSO?
    psfFlux, band_psfFluxMean, band_psfFluxMeanErr = extract_flux_information_static(
        diaSource, diaObject
    )

    diff, is_significant = compute_diff_flux_from_mean(
        psfFlux, band_psfFluxMean, band_psfFluxMeanErr
    )
    is_rising = is_significant & (diff > 0)

    return is_rising


def b_is_fading(diaSource: pd.DataFrame, diaObject: pd.DataFrame) -> pd.Series:
    """Return alerts with fading lightcurve in one filter.

    Notes
    -----
    Uses any current flux measurement compared to its mean object
    measurement, taking into account errors.

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)
    diaObject: pd.DataFrame
        Full diaObject section of an alert (dictionary exploded)

    Returns
    -------
    out: pd.Series of booleans
        True if fading, False otherwise

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_is_fading")
    >>> df2.count()
    0
    """
    # FIXME: get rid of SSO?
    psfFlux, band_psfFluxMean, band_psfFluxMeanErr = extract_flux_information_static(
        diaSource, diaObject
    )

    diff, is_significant = compute_diff_flux_from_mean(
        psfFlux, band_psfFluxMean, band_psfFluxMeanErr
    )
    is_fading = is_significant & (diff < 0)

    return is_fading


def b_is_new(
    midpointMjdTai: pd.Series, firstDiaSourceMjdTaiFink: pd.Series
) -> pd.Series:
    """Return alerts for which the underlying object is seen for the first time by Rubin

    Parameters
    ----------
    midpointMjdTai: pd.Series
        Alert emission date
    firstDiaSourceMjdTaiFink: pd.Series
        MJD for the first detection by Rubin. Temporary
        replacement for diaObject.firstDiaSourceMjdTai
        which is not yet populated by the project.

    Returns
    -------
    out: pd.Series of booleans
        True if new. False otherwise

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_is_new")
    >>> df2.count()
    26
    """
    is_new = midpointMjdTai == firstDiaSourceMjdTaiFink
    return is_new


def b_good_quality(diaSource) -> pd.Series:
    """Select alerts with good quality for science

    Notes
    -----
    psfFlux/psfFluxErr is used as a clear snr ratio

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)

    Returns
    -------
    pd.Series of booleans
        True if good quality. False otherwise

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_good_quality")
    >>> df2.count()
    7
    """
    mask_flagged = (
        diaSource.isDipole
        | diaSource.pixelFlags
        | diaSource.pixelFlags_bad
        | diaSource.pixelFlags_saturated
        | diaSource.pixelFlags_streakCenter
        | diaSource.pixelFlags_interpolated
        | diaSource.pixelFlags_cr
        | diaSource.pixelFlags_nodata
        | diaSource.pixelFlags_streak
        | diaSource.pixelFlags_edge
        | diaSource.psfFlux_flag
        | diaSource.apFlux_flag
        | diaSource.forced_PsfFlux_flag
        | diaSource.forced_PsfFlux_flag_edge
        | diaSource.shape_flag
        | diaSource.centroid_flag
        | (diaSource.psfFlux < 0)
        | (diaSource.psfFlux / diaSource.psfFluxErr < 6)
    )

    f_good_quality = ~mask_flagged
    return f_good_quality


def extragalactic_base(
    diaSource: pd.DataFrame,
    simbad_otype: pd.Series,
    mangrove_lum_dist: pd.Series,
    is_sso: pd.Series,
    gaiadr3_DR3Name: pd.Series,
    gaiadr3_Plx: pd.Series,
    gaiadr3_e_Plx: pd.Series,
    vsx_Type: pd.Series,
    legacydr8_zphot: pd.Series,
    flavor: pd.Series = "loose",
) -> pd.Series:
    """Base function for selecting extragalactic candidates

    Notes
    -----
    This is not a block. Based on `kind`, the selection is refined.

    Notes
    -----
    flavor is type str. In the signature, we use pd.Series for type inference in Spark.

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)
    simbad_otype: pd.Series
        Series containing labels from `xm.simbad_otype`
    mangrove_lum_dist: pd.Series
        Series containing floats from `xm.mangrove_lum_dist`
    is_sso: pd.Series
        Series containing booleans from solar system object classification
    gaiadr3_DR3Name: pd.Series
        Series containing Gaia DR3 names from `xm.gaiadr3_DR3Name`
    gaiadr3_Plx: pd.Series
        Series containing parallax values from `xm.gaiadr3_Plx`
    gaiadr3_e_Plx: pd.Series
        Series containing parallax errors from `xm.gaiadr3_e_Plx`
    vsx_Type: pd.Series
        Series containing VSX variable star catalog matches
    legacydr8_zphot: pd.Series
        Series containing photometric redshift from `xm.legacydr8_zphot` (Duncan 2022)
    flavor: str
        FLavor specialise the search for extragalactic candidates. Available:
            - loose: based on source quality, xmatch with catalogues, galactic coordinates, and asteroid veto.
            - near_galaxy: same as loose, but discard unknowns in SIMBAD

    Returns
    -------
    out: pd.Series
        Booleans: True for good quality alerts extragalactic candidates,
        False otherwise.

    Examples
    --------
    >>> import pyspark.sql.functions as F
    >>> from pyspark.sql.types import BooleanType
    >>> cols = [df[col] for col in ["diaSource", "xm.simbad_otype", "xm.mangrove_lum_dist", "pred.is_sso", "xm.gaiadr3_DR3Name", "xm.gaiadr3_Plx", "xm.gaiadr3_e_Plx", "xm.vsx_Type", "xm.legacydr8_zphot"]]
    >>> extragalactic_base_spark = F.pandas_udf(BooleanType())(extragalactic_base)
    >>> df2 = df.filter(extragalactic_base_spark(*cols))
    >>> df2.count()
    4
    """
    # Good quality
    mask_good_quality = b_good_quality(diaSource)

    # Xmatch galaxy or Unknown
    mask_in_galaxy_simbad = b_xmatched_simbad_galaxy(simbad_otype)
    mask_in_galaxy_mangrove = b_xmatched_mangrove(mangrove_lum_dist)
    mask_unknown_simbad = b_xmatched_simbad_unknown(simbad_otype)

    # Outside galactic plane
    mask_outside_galactic_plane = b_outside_galactic_plane_20_deg(diaSource)

    # Not a roid
    mask_roid = b_is_solar_system(is_sso)

    # Not a catalogued star
    mask_in_gaia = b_xmatched_gaia_star(gaiadr3_DR3Name, gaiadr3_Plx, gaiadr3_e_Plx)
    mask_in_vsx_star = b_xmatched_vsx_star(vsx_Type)
    mask_not_star = ~mask_in_gaia & ~mask_in_vsx_star

    # Xmatched to a source with photometric redshift
    mask_in_legacy = legacydr8_zphot > 0

    # Keep only if not catalogued as star in simbad
    mask_legacy_valid = mask_in_legacy & (mask_unknown_simbad | mask_in_galaxy_simbad)

    if flavor == "near_galaxy":
        f_extragalactic = (
            mask_good_quality
            & (mask_in_galaxy_simbad | mask_in_galaxy_mangrove | mask_legacy_valid)
            & (mask_outside_galactic_plane)
            & ~mask_roid
            & mask_not_star
        )
    elif flavor == "loose":
        f_extragalactic = (
            mask_good_quality
            & (
                mask_in_galaxy_simbad
                | mask_in_galaxy_mangrove
                | mask_legacy_valid
                | mask_unknown_simbad
            )
            & (mask_outside_galactic_plane)
            & ~mask_roid
            & mask_not_star
        )

    return f_extragalactic


def b_extragalactic_near_galaxy_candidate(
    diaSource: pd.DataFrame,
    simbad_otype: pd.Series,
    mangrove_lum_dist: pd.Series,
    is_sso: pd.Series,
    gaiadr3_DR3Name: pd.Series,
    gaiadr3_Plx: pd.Series,
    gaiadr3_e_Plx: pd.Series,
    vsx_Type: pd.Series,
    legacydr8_zphot: pd.Series,
) -> pd.Series:
    """Flag for alerts in Rubin that are extragalactic candidates near a known galaxy

    Notes
    -----
    based on source quality, xmatch with catalogues, galactic coordinates,
    and asteroid veto. Beware, due to cross-match radius of 1.5'' this is not
    realiable for close-by galaxies

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)
    simbad_otype: pd.Series
        Series containing labels from `xm.simbad_otype`
    mangrove_lum_dist: pd.Series
        Series containing floats from `xm.mangrove_lum_dist`
    is_sso: pd.Series
        Series containing booleans from solar system object classification
    gaiadr3_DR3Name: pd.Series
        Series containing Gaia DR3 names from `xm.gaiadr3_DR3Name`
    gaiadr3_Plx: pd.Series
        Series containing parallax values from `xm.gaiadr3_Plx`
    gaiadr3_e_Plx: pd.Series
        Series containing parallax errors from `xm.gaiadr3_e_Plx`
    vsx_Type: pd.Series
        Series containing VSX variable star catalog matches
    legacydr8_zphot: pd.Series
        Series containing photometric redshift from `xm.legacydr8_zphot` (Duncan 2022)

    Returns
    -------
    out: pd.Series
        Booleans: True for good quality alerts extragalactic candidates,
        False otherwise.

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_extragalactic_near_galaxy_candidate")
    >>> df2.count()
    0
    """
    f_extragalactic = extragalactic_base(
        diaSource,
        simbad_otype,
        mangrove_lum_dist,
        is_sso,
        gaiadr3_DR3Name,
        gaiadr3_Plx,
        gaiadr3_e_Plx,
        vsx_Type,
        legacydr8_zphot,
        flavor="near_galaxy",
    )

    return f_extragalactic


def b_extragalactic_loose_candidate(
    diaSource: pd.DataFrame,
    simbad_otype: pd.Series,
    mangrove_lum_dist: pd.Series,
    is_sso: pd.Series,
    gaiadr3_DR3Name: pd.Series,
    gaiadr3_Plx: pd.Series,
    gaiadr3_e_Plx: pd.Series,
    vsx_Type: pd.Series,
    legacydr8_zphot: pd.Series,
) -> pd.Series:
    """Flag for alerts in Rubin that are extragalactic candidates

    Notes
    -----
    based on source quality, xmatch with catalogues, galactic coordinates,
    and asteroid veto

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)
    simbad_otype: pd.Series
        Series containing labels from `xm.simbad_otype`
    mangrove_lum_dist: pd.Series
        Series containing floats from `xm.mangrove_lum_dist`
    is_sso: pd.Series
        Series containing booleans from solar system object classification
    gaiadr3_DR3Name: pd.Series
        Series containing Gaia DR3 names from `xm.gaiadr3_DR3Name`
    gaiadr3_Plx: pd.Series
        Series containing parallax values from `xm.gaiadr3_Plx`
    gaiadr3_e_Plx: pd.Series
        Series containing parallax errors from `xm.gaiadr3_e_Plx`
    vsx_Type: pd.Series
        Series containing VSX variable star catalog matches
    legacydr8_zphot: pd.Series
        Series containing photometric redshift from `xm.legacydr8_zphot` (Duncan 2022)

    Returns
    -------
    out: pd.Series
        Booleans: True for good quality alerts extragalactic candidates,
        False otherwise.

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_extragalactic_loose_candidate")
    >>> df2.count()
    4
    """
    f_extragalactic = extragalactic_base(
        diaSource,
        simbad_otype,
        mangrove_lum_dist,
        is_sso,
        gaiadr3_DR3Name,
        gaiadr3_Plx,
        gaiadr3_e_Plx,
        vsx_Type,
        legacydr8_zphot,
        flavor="loose",
    )

    return f_extragalactic


def b_mag_rate_mc_sampling(
    diaSource: pd.DataFrame, prvDiaSources: pd.Series
) -> pd.Series:
    """Flag for alerts with a fast-evolving flux rate via Monte Carlo sampling

    Notes
    -----
    The flux rate is estimated via Monte Carlo sampling to propagate flux
    uncertainties. A source is flagged as fast-evolving if its mean flux rate
    exceeds a threshold derived from a maximum magnitude rate of 0.3 mag/day,
    and if the flux rate is statistically significant (SNR > 3). Sources with
    no valid previous detection in the same band are flagged as False.

    Parameters
    ----------
    diaSource: pd.DataFrame
        Current alert sources. Must contain columns midpointMjdTai,
        psfFlux, psfFluxErr, and band.
    prvDiaSources: pd.Series
        Previous detections indexed by alert. Each entry is either None
        (no previous detection) or a list of diaSource-like dicts, each
        containing midpointMjdTai, psfFlux, psfFluxErr and band fields.

    Returns
    -------
    out: pd.Series
        Booleans: True for sources with a fast-evolving flux rate,
        False otherwise.

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.blocks.b_mag_rate_mc_sampling")
    >>> df2.count()
    0
    """
    # Maximum allowed magnitude rate of change (mag/day), negative = brightening
    max_mag_rate = -0.3

    # Estimate flux rate, uncertainty, and baseline dt via Monte Carlo sampling
    flux_mean, flux_std, _, _, dt = compute_mc_sampling_flux_rate(
        diaSource, prvDiaSources, 1_000, return_dt=True
    )

    # Convert magnitude rate threshold to exact secant flux rate over dt
    max_flux_rate = mag_rate_to_flux_rate(
        np.full(len(diaSource), max_mag_rate, dtype=float),
        flux_to_apparent_mag(diaSource.psfFlux),
        dt=dt,
    )

    # Mean flux rate exceeds the threshold
    f_mean_fast = flux_mean > max_flux_rate

    # Flux rate is statistically significant (SNR > 3)
    snr_rate = np.abs(flux_mean) / (flux_std + 1e-10)
    f_significant = snr_rate > 3.0

    # Mask sources with no valid previous detection (NaN flux rate)
    f_no_previous = np.isnan(flux_mean)

    # Flag sources that are fast-evolving, significant, and have a previous detection
    f_fast_evolving_transient = f_mean_fast & f_significant & ~f_no_previous

    return pd.Series(f_fast_evolving_transient, index=diaSource.index, dtype=bool)


if __name__ == "__main__":
    """Test suite for blocks"""
    # Run the test suite

    from fink_filters.tester import spark_unit_tests

    globs = globals()
    spark_unit_tests(globs, load_rubin_df=True)
