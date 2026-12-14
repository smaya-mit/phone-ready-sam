# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Tests for resolve_who(), the results.csv ``who`` column. No models or data needed."""

import pytest

from samphone import config


@pytest.fixture
def sources(monkeypatch):
    """Fake the three sources and count prompt calls; clears the cache around each test."""
    calls = {"prompt": 0}
    state = {"git": None, "typed": None}

    def fake_prompt():
        calls["prompt"] += 1
        return state["typed"]

    monkeypatch.delenv("SAMPHONE_USER", raising=False)
    monkeypatch.setattr(config, "_git_user_name", lambda: state["git"])
    monkeypatch.setattr(config, "_prompt_for_who", fake_prompt)
    config.resolve_who.cache_clear()
    yield state, calls
    config.resolve_who.cache_clear()


def test_env_var_wins(sources, monkeypatch):
    state, calls = sources
    monkeypatch.setenv("SAMPHONE_USER", "krish")
    state["git"] = "Someone Else"
    assert config.resolve_who() == "krish"
    assert calls["prompt"] == 0


def test_git_name_is_normalized(sources):
    state, calls = sources
    state["git"] = "Jack Tanny"
    assert config.resolve_who() == "jack"
    assert calls["prompt"] == 0


def test_prompt_asked_once_and_written_back(sources):
    state, calls = sources
    state["typed"] = "Seetha"
    assert config.resolve_who() == "seetha"
    assert config.resolve_who() == "seetha"  # cached: no second prompt
    assert calls["prompt"] == 1
    assert config.os.environ["SAMPHONE_USER"] == "seetha"  # subprocesses inherit it


@pytest.mark.parametrize("typed", [None, "", "   "])
def test_nothing_available_is_unknown(sources, typed):
    state, _ = sources
    state["typed"] = typed
    assert config.resolve_who() == "unknown"
