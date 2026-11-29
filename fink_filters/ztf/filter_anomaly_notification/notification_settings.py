"""Load optional per-account overrides for the nightly anomaly filter."""

import logging
import math
import os

import requests


ANOMALY_BASE_URL = "https://anomaly.fink-broker.org:443"
logger = logging.getLogger(__name__)


def selection_expression(settings):
    """Construct a Spark SQL predicate from validated values returned by Anomaly Base."""
    if not isinstance(settings, dict):
        raise ValueError("Expected filter settings")
    years = settings.get("ztf_years", [])
    latitude = settings.get("min_abs_galactic_latitude")
    if (
        not isinstance(years, list)
        or len(years) > 100
        or any(type(year) is not int or not 2000 <= year <= 2099 for year in years)
    ):
        raise ValueError("Invalid ZTF years")
    if latitude is not None and (
        type(latitude) not in (int, float) or not 0 <= latitude <= 90
    ):
        raise ValueError("Invalid galactic latitude")

    conditions = []
    if years:
        prefixes = " OR ".join(
            f"objectId LIKE 'ZTF{year % 100:02d}%'" for year in sorted(set(years))
        )
        conditions.append(f"({prefixes})")
    if latitude is not None:
        sin_latitude = round(math.sin(math.radians(latitude)), 15)
        conditions.append(
            "(ABS(SIN(RADIANS(dec)) * SIN(RADIANS(27.12825)) + "
            "COS(RADIANS(dec)) * COS(RADIANS(27.12825)) * "
            f"COS(RADIANS(ra - 192.85948))) > {sin_latitude})"
        )
    return " AND ".join(conditions) or None


def notification_overrides(model, threshold, custom_filter, timeout):
    """Return the configured count and filter, falling back to the supplied defaults."""
    secret = os.environ.get("ANOMALY_TG_TOKEN")
    if not secret:
        return threshold, custom_filter

    try:
        options = {"timeout": min(timeout, 5), "allow_redirects": False}
        with requests.Session() as session:
            signin = session.post(
                f"{ANOMALY_BASE_URL}/user/signin",
                data={"username": model[1:], "password": secret},
                **options,
            )
            if signin.status_code != 200:
                return threshold, custom_filter
            login = signin.json()
            token = login.get("access_token") if isinstance(login, dict) else None
            if not isinstance(token, str) or not token:
                return threshold, custom_filter

            response = session.get(
                f"{ANOMALY_BASE_URL}/user/notification-settings",
                headers={"Authorization": f"Bearer {token}"},
                **options,
            )
            if response.status_code != 200:
                return threshold, custom_filter
            preferences = response.json()
            if not isinstance(preferences, dict):
                return threshold, custom_filter
    except (requests.RequestException, ValueError):
        logger.warning(
            "Could not load notification settings for %s. Using Fink defaults.", model
        )
        return threshold, custom_filter

    count = preferences.get("notification_count")
    if type(count) is int and 0 <= count <= 500:
        threshold = count
    filters = preferences.get("filter")
    if filters is not None:
        try:
            custom_filter = selection_expression(filters)
        except ValueError:
            logger.warning(
                "Invalid notification filter settings for %s. Using Fink's filter.",
                model,
            )
    return threshold, custom_filter
