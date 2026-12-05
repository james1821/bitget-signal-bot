"""Regression tests for dashboard JS wiring.

A structural bug shipped where the search button did nothing: render() replaces
#app's innerHTML, so listeners attached once at DOMContentLoaded were destroyed
the first time the download poller re-rendered. These tests assert the wiring
pattern that fixes it, so the bug cannot come back unnoticed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

TEMPLATE = Path("src/bot/web/template.py")


@pytest.fixture(scope="module")
def js() -> str:
    source = TEMPLATE.read_text(encoding="utf-8")
    match = re.search(r"<script>\n(.*?)</script>", source, re.S)
    assert match, "dashboard script block not found"
    return match.group(1)


def test_script_braces_are_balanced(js: str) -> None:
    """An unbalanced edit would break the whole page silently."""
    for opener, closer in (("{", "}"), ("(", ")"), ("[", "]")):
        assert js.count(opener) == js.count(closer), f"{opener}{closer} unbalanced"


def test_listeners_are_attached_inside_render(js: str) -> None:
    """The fix: wiring happens on every render, not once at load.

    render() replaces #app wholesale, so a listener attached at DOMContentLoaded
    is lost as soon as the poller re-renders.
    """
    assert "function wireEvents()" in js
    assert "populateTester(s);\n  wireEvents();" in js
    render_body = js[js.index("function render(s){") :]
    assert "wireEvents();" in render_body


def test_search_button_is_wired(js: str) -> None:
    assert 'search.addEventListener("click", searchCatalog)' in js
    assert "s-refresh" in js
    assert 'refreshCat.addEventListener("click", refreshCatalog)' in js


def test_enter_key_triggers_search(js: str) -> None:
    assert 'e.key === "Enter"' in js


def test_catalog_results_survive_a_re_render(js: str) -> None:
    """Polling re-renders the page; results must not vanish."""
    assert "let lastCatalog = null;" in js
    assert "lastCatalog = data;" in js
    assert "if (lastCatalog) renderCatalog(lastCatalog);" in js


def test_user_inputs_survive_a_re_render(js: str) -> None:
    assert "function captureUiState()" in js
    assert "function restoreUiState()" in js
    assert "restoreUiState();" in js


def test_only_one_domcontentloaded_listener(js: str) -> None:
    assert js.count('window.addEventListener("DOMContentLoaded"') == 1


def test_no_orphaned_listener_fragments(js: str) -> None:
    """Guards against the broken cut that left code outside any function."""
    for fragment in (
        "const sSearch = document.getElementById",
        "const sRefresh = document.getElementById",
    ):
        assert fragment not in js, f"orphaned fragment reintroduced: {fragment}"


def test_download_poller_starts_once(js: str) -> None:
    """Re-rendering must not stack timers."""
    assert "window.__jobPollerStarted" in js


@pytest.mark.parametrize(
    "function",
    [
        "render",
        "populateTester",
        "wireEvents",
        "renderCatalog",
        "searchCatalog",
        "refreshCatalog",
        "addSymbol",
        "renderJobs",
        "pollJobs",
        "runBacktest",
        "renderResult",
        "captureUiState",
        "restoreUiState",
        "kpi",
    ],
)
def test_required_functions_are_defined(js: str, function: str) -> None:
    assert f"function {function}(" in js


def test_no_stray_server_placeholders(js: str) -> None:
    """${opts.x} inside a JS template literal renders literally, not resolved."""
    assert "${opts." not in js
