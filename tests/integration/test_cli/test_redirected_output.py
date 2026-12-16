"""Real pipes exercise the output encoding that CliRunner bypasses (#744)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from everos.entrypoints.cli.commands.init import _EVEROS_TEMPLATE


@pytest.mark.parametrize(
    "args", [("--help",), ("cascade", "--help"), ("init", "--print")]
)
def test_redirected_output_is_utf8(tmp_path: Path, args: tuple[str, ...]) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "everos.entrypoints.cli.main", *args],
        capture_output=True,
        env={**os.environ, "EVEROS_ROOT": str(tmp_path), "PYTHONIOENCODING": "cp1252"},
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    output = done.stdout.decode("utf-8").replace("\r\n", "\n")
    if args[0] == "init":
        assert output == _EVEROS_TEMPLATE.read_text(encoding="utf-8")
    else:
        assert "→" in output
