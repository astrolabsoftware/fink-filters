from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
import ast

import pytest
import requests

from fink_filters.ztf.filter_anomaly_notification import (
    notification_settings as settings,
)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setenv("ANOMALY_TG_TOKEN", "local-fixture-token")
    client = MagicMock()
    client.__enter__.return_value = client
    client.post.return_value = Mock(
        status_code=200, json=Mock(return_value={"access_token": "fixture"})
    )
    monkeypatch.setattr(settings.requests, "Session", lambda: client)
    return client


def test_overrides_are_loaded_for_model_account(session):
    session.get.return_value = Mock(
        status_code=200,
        json=Mock(
            return_value={
                "notification_count": 42,
                "filter": {"ztf_years": [2027, 2026], "min_abs_galactic_latitude": 30},
            }
        ),
    )
    count, predicate = settings.notification_overrides(
        "_observer", 10, "code default", 50
    )
    assert count == 42
    assert predicate.startswith(
        "(objectId LIKE 'ZTF26%' OR objectId LIKE 'ZTF27%') AND "
    )
    assert predicate.endswith("> 0.5)")
    assert session.post.call_args.kwargs["data"]["username"] == "observer"
    assert session.get.call_args.kwargs["headers"] == {
        "Authorization": "Bearer fixture"
    }
    assert session.get.call_args.kwargs["timeout"] == 5
    assert session.post.call_args.kwargs["allow_redirects"] is False


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"notification_count": None, "filter": None}, (10, "code default")),
        ({"notification_count": 0}, (0, "code default")),
        ({"filter": {}}, (10, None)),
        (
            {"notification_count": 7, "filter": {"ztf_years": ["bad"]}},
            (7, "code default"),
        ),
        (
            {
                "notification_count": True,
                "filter": {"min_abs_galactic_latitude": float("nan")},
            },
            (10, "code default"),
        ),
        ([], (10, "code default")),
    ],
)
def test_fields_fall_back_independently(session, payload, expected):
    session.get.return_value = Mock(status_code=200, json=Mock(return_value=payload))
    assert (
        settings.notification_overrides("_observer", 10, "code default", 5) == expected
    )


@pytest.mark.parametrize("failure", [404, 502, requests.Timeout(), ValueError()])
def test_unavailable_optional_endpoint_keeps_defaults(session, failure):
    if isinstance(failure, requests.Timeout):
        session.get.side_effect = failure
    elif isinstance(failure, ValueError):
        session.get.return_value = Mock(status_code=200, json=Mock(side_effect=failure))
    else:
        session.get.return_value = Mock(status_code=failure)
    assert settings.notification_overrides(
        "_observer", 200, "existing expression", 5
    ) == (
        200,
        "existing expression",
    )


def test_zero_count_skips_processing_before_spark_or_delivery():
    path = Path(settings.__file__).with_name("filter.py")
    syntax = ast.parse(path.read_text())
    function = next(
        node
        for node in syntax.body
        if isinstance(node, ast.FunctionDef) and node.name == "anomaly_notification_"
    )
    resolve = Mock(return_value=(0, "existing expression"))
    globals_ = {
        "notification_overrides": resolve,
        "pd": SimpleNamespace(DataFrame=Mock()),
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        globals_,
    )
    result = globals_["anomaly_notification_"](
        object(),
        threshold=200,
        model="_observer",
        send_to_anomaly_base=True,
        custom_filter="existing expression",
    )
    assert result is globals_["pd"].DataFrame.return_value
    resolve.assert_called_once_with("_observer", 200, "existing expression", 25)
