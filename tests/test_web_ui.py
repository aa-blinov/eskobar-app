"""Regression tests for the web UI shell: responsive layout and system theme.

These guard the index.html contract that playwright checks verify live:
system-following theme (auto/light/dark), phone/tablet breakpoints and
touch targets. Kept as static HTML assertions so CI (no browser) catches
accidental removal.
"""

import re
from pathlib import Path

HTML = (Path(__file__).parent.parent / "web" / "index.html").read_text(encoding="utf-8")


def test_viewport_meta_present():
    assert 'name="viewport"' in HTML
    assert "width=device-width" in HTML


def test_system_theme_auto_mode():
    """The theme must follow the OS by default (prefers-color-scheme)."""
    assert "prefers-color-scheme: dark" in HTML
    assert "THEME_MODES = ['auto', 'light', 'dark']" in HTML
    # Default mode when nothing is stored must be auto, not light.
    assert "localStorage.getItem('eskobar-theme')" in HTML
    assert re.search(r"THEME_MODES\.includes\(m\) \? m : 'auto'", HTML)


def test_theme_applied_before_first_paint():
    """No light/dark flash: an inline script in <head> sets data-theme."""
    head = HTML.split("<style>")[0]
    assert "document.documentElement.dataset.theme" in head
    assert "eskobar-theme" in head

def test_responsive_breakpoints_present():
    assert "@media (max-width: 640px)" in HTML       # phone
    assert "@media (min-width: 641px) and (max-width: 1024px)" in HTML  # tablet
    assert "@media (pointer: coarse)" in HTML        # touch targets


def test_touch_targets_min_44px():
    coarse = HTML.split("@media (pointer: coarse)")[1]
    assert "min-height: 44px" in coarse
    assert "font-size: 16px" in coarse  # no iOS zoom-on-focus


def test_theme_button_cycles_three_modes():
    assert "THEME_MODES.indexOf(themeMode()) + 1" in HTML
    assert "themeMedia.addEventListener('change'" in HTML  # follow OS in auto


def test_model_meta_uses_tabular_numerals():
    """Regression: switching Logreg/MLP changed the accuracy text
    ('80.3%' vs '81.5%'); with proportional digits the model button
    resized and the whole switch row shifted by 1-2px. tabular-nums on
    .model-meta keeps every accuracy string the same width."""
    meta_css = HTML.split(".model-meta {")[1].split("}")[0]
    assert "tabular-nums" in meta_css
