import datetime as dt
from test.ci_system.minimax_deadline import deadline_value, owned_containers

import pytest


def test_only_minimax_containers_are_selected():
    raw = "\n".join(
        [
            '{"ID":"abcdef123456","Names":"ts-minimax-kernels-123-1"}',
            '{"ID":"123456abcdef","Names":"other-user-server"}',
            '{"ID":"abcdefabcdef","Names":"prefix-ts-minimax"}',
        ]
    )
    assert owned_containers(raw) == [
        {"ID": "abcdef123456", "Names": "ts-minimax-kernels-123-1"}
    ]


def test_reject_malformed_owned_container_id():
    with pytest.raises(ValueError, match="container ID"):
        owned_containers('{"ID":"bad;id","Names":"ts-minimax-kernels"}')


def test_deadline_requires_explicit_utc():
    assert deadline_value("2026-12-15T17:38:49+00:00").utcoffset() == dt.timedelta(0)
    with pytest.raises(ValueError, match="UTC"):
        deadline_value("2026-12-15T17:38:49")
    with pytest.raises(ValueError, match="UTC"):
        deadline_value("2026-12-15T23:08:49+05:30")
