"""Stateless helpers every layer may import directly (one capability per module).

Modules:
    crontab: the parser for cron expressions, with cron's weekday numbers.
    datetime: the two-zone (UTC storage / display-timezone) datetime helpers.
    language: the output language extracted text is written in.
    open_files: the process's open-file soft limit, raised moderately at start.
"""
