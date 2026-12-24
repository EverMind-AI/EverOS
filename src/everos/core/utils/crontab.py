"""The one parser for the cron expressions of strategies.

APScheduler 3 reads a crontab, but it counts the days of the week from
Monday = 0, while cron counts them from Sunday = 0: ``0 2 * * 1`` would run on
Tuesdays. That can't change before APScheduler 4, see
https://github.com/agronholm/apscheduler/issues/286.
"""

from __future__ import annotations

import re

from apscheduler.triggers.cron import CronTrigger

# By their numbers in cron: 0 and 7 are both Sunday.
_WEEKDAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat", "sun")
_NUMBERS = re.compile(r"(?:\*(?=/)|(\d+)(?:-(\d+))?)(?:/(\d+))?")


def crontab_trigger(expr: str) -> CronTrigger:
    """Build the trigger for a crontab with the weekday numbers of cron.

    Raises ``ValueError`` if ``expr`` is not a crontab.
    """
    fields = expr.split()
    if len(fields) == 5:
        fields[4] = ",".join(_name_weekdays(part) for part in fields[4].split(","))
    return CronTrigger.from_crontab(" ".join(fields))


def _name_weekdays(part: str) -> str:
    """Replace the numbers in one part of the weekday field, like ``1-5``, by names.

    Names mean the same days to cron and APScheduler, so they are left alone,
    and so is ``*``.
    """
    match = _NUMBERS.fullmatch(part)
    if match is None:
        return part
    first, last, step = match.groups()
    start = int(first or 0)
    end = int(last) if last else start if first and not step else 6
    days = _WEEKDAYS[start : end + 1 : int(step or 1)]
    if not days or end > 7:
        raise ValueError(f"invalid weekday in a crontab: {part!r}")
    return ",".join(days)
