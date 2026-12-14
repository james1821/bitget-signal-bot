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


def test_datepicker_is_wired_inside_render(js: str) -> None:
    """Calendar picker buttons re-attach on every render, like all controls.

    wireDatePickers is called from populateTester (which render() calls on
    every rebuild), so assert it in that call chain rather than directly in
    render()'s body.
    """
    assert "function wireDatePickers()" in js
    assert "function openDatePicker(inputId, anchor)" in js
    assert "function renderDatePicker()" in js
    assert "wireDatePickers();" in js
    populate_body = js[js.index("function populateTester(s){") :]
    populate_body = populate_body[: populate_body.index("\n}\n")]
    assert "populateYearOptions();" in populate_body
    assert "wireDatePickers();" in populate_body


def test_datepicker_writes_the_native_inputs(js: str) -> None:
    """runBacktest reads t-from/t-to; the picker must write valid YYYY-MM-DD
    there, keep From <= To, and close on Escape / outside click."""
    assert "t-pick-from" in js
    assert "t-pick-to" in js
    assert "inp.value = ymd(new Date(viewYear, viewMonth, Number(b.dataset.day)))" in js
    assert "from.value > to.value" in js
    assert 'ev.key === "Escape"' in js
    assert "closeDatePicker();" in js


def test_strategy_dropdown_is_rebuilt_from_state(js: str) -> None:
    """The select is a NEW node after every re-render, so it must be refilled
    from the state catalogue each time.

    A "filled once" dataset flag cannot survive render(), and when the list
    moved from a hard-coded array to the server, the first /api/state refresh
    (which lacked the catalogue) produced an empty dropdown. Assert both: the
    source is state, and there is no once-only guard.
    """
    body = js[js.index("function populateTester(s){") :]
    body = body[: body.index("\n}\n")]
    assert "s.strategy_names" in body
    assert "s.strategy_combos" in body
    assert "dataset.filled" not in body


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


# ---------------------------------------------- validation sparkline hover
# The green cumulative-R line in the "Latest validation" section had no hover.
# These assert it uses the same interactive pattern as the tester chart.


def test_sparkline_is_interactive(js: str) -> None:
    assert "function sparkline(points)" in js
    assert 'id="spark-chart"' in js
    assert 'id="spark-tip"' in js
    assert 'id="spark-cursor"' in js
    assert 'id="spark-dot"' in js


def test_sparkline_has_hover_bands(js: str) -> None:
    """Without hit rectangles there is nothing for the mouse to enter."""
    assert "s-hit" in js
    assert 'class="hit s-hit"' in js


def test_sparkline_carries_its_own_y_per_point(js: str) -> None:
    """The dot must follow the curve, not sit at the top edge."""
    assert 'data-y="${y(v).toFixed(2)}"' in js
    assert "hit.dataset.y" in js


def test_sparkline_shows_a_value_in_the_tooltip(js: str) -> None:
    assert "R</div>" in js
    assert "after trade ${i} of ${last}" in js


def test_sparkline_is_labelled(js: str) -> None:
    """Value gridlines make the chart readable without hovering."""
    assert "R</text>" in js
    assert 'class="axis"' in js


def test_spark_hover_is_wired_inside_render(js: str) -> None:
    """Same rule as every other listener: attach after each rebuild."""
    assert "function wireSparkHover()" in js
    assert "wireSparkHover();" in js
    render_body = js[js.index("function render(s){") :]
    assert "wireSparkHover();" in render_body
