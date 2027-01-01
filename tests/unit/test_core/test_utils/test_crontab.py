"""Pins that a cron expression runs on the weekdays that cron means by it."""

from __future__ import annotations

from datetime import timedelta

import pytest

from everos.core.utils.crontab import crontab_trigger
from everos.core.utils.datetime import get_utc_now


def _days(weekday_field: str) -> set[str]:
    """The days on which the first seven runs of the schedule fall."""
    trigger = crontab_trigger(f"0 2 * * {weekday_field}")
    now, days = get_utc_now(), set()
    for _ in range(7):
        run = trigger.get_next_fire_time(None, now)
        days.add(run.strftime("%a"))
        now = run + timedelta(minutes=1)
    return days


@pytest.mark.parametrize(
    ("weekday_field", "days"),
    [
        ("0", "Sun"),
        ("1", "Mon"),
        ("6", "Sat"),
        ("7", "Sun"),
        ("1,3", "Mon Wed"),
        ("1-5", "Mon Tue Wed Thu Fri"),
        ("5-7", "Fri Sat Sun"),
        ("0-2", "Sun Mon Tue"),
        ("1-5/2", "Mon Wed Fri"),
        ("*/2", "Sun Tue Thu Sat"),
        ("mon", "Mon"),
        ("MON-FRI", "Mon Tue Wed Thu Fri"),
        ("sun,3", "Sun Wed"),
        ("*", "Sun Mon Tue Wed Thu Fri Sat"),
    ],
)
def test_weekdays_are_those_of_cron(weekday_field: str, days: str) -> None:
    assert _days(weekday_field) == set(days.split())


@pytest.mark.parametrize("weekday_field", ["8", "5-1", "1-8", "*/0", "1-", "someday"])
def test_invalid_weekday_is_refused(weekday_field: str) -> None:
    with pytest.raises(ValueError):
        crontab_trigger(f"0 2 * * {weekday_field}")


@pytest.mark.parametrize("expr", ["", "0 2 * *", "0 2 * * 1 *", "60 2 * * 1"])
def test_what_is_no_crontab_is_refused(expr: str) -> None:
    with pytest.raises(ValueError):
        crontab_trigger(expr)
