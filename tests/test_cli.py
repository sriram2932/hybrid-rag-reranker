"""Tests for the command line interface, run as a subprocess."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "rag", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_search_exits_zero_and_lists_results():
    result = run_cli("search", "retention money", "--top", "3")
    assert result.returncode == 0
    assert "[1]" in result.stdout
    assert "Retention" in result.stdout
    assert "score=" in result.stdout


def test_cli_ask_exits_zero_and_prints_citations():
    result = run_cli("ask", "What is retention?", "--top", "2")
    assert result.returncode == 0
    assert "[1]" in result.stdout
    assert "Sources:" in result.stdout


def test_cli_ask_with_no_match_still_exits_zero():
    result = run_cli("ask", "zyxwvu qwerty")
    assert result.returncode == 0
    assert "could not find" in result.stdout
