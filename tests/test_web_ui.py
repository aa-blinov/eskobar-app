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


def test_dark_theme_accent_surfaces_keep_dark_text():
    """Regression: in dark theme --ink becomes light, and accent surfaces
    (yellow/blue/red) are light in BOTH themes — so active buttons, btn-go,
    btn-add, status/error inherited white text on yellow (~1.25:1 WCAG).
    The dark-theme block must pin dark ink text on every accent surface."""
    dark_block = HTML.split('html[data-theme="dark"] {')[1]
    for selector in (".lang-btn.active", ".head-btn.active", ".model-btn.active",
                     ".btn-add", ".btn-go", "#status", "#error"):
        assert f'html[data-theme="dark"] {selector}' in dark_block, selector
    assert "color: #141414" in dark_block


def test_press_state_shadows_use_edge_not_ink():
    """Regression: .btn hover/active/disabled shadows used var(--ink).
    In dark theme --ink is LIGHT while rest shadows are black (--shadow-sm),
    so hovering a button flipped its shadow from black to near-white
    ('crooked frames on press'). Press states must use --edge, which is
    #141414 in light and #000000 in dark — matching the rest shadow."""
    assert "--edge: #141414" in HTML
    dark_block = HTML.split('html[data-theme="dark"] {')[1]
    assert "--edge: #000000" in dark_block
    for state in (".btn:hover:not(:disabled)", ".btn:active:not(:disabled)", ".btn:disabled"):
        rule = HTML.split(state)[1].split("}")[0]
        assert "var(--edge)" in rule, state
        assert "var(--ink)" not in rule, state


def test_dark_theme_focus_ring_uses_brand_yellow():
    """Regression: :focus-visible used var(--ink) for the outline; in dark
    theme --ink is near-white, so keyboard focus (and Safari mouse clicks)
    drew a stray white frame around controls. Dark theme now overrides the
    ring to the brand yellow; light theme keeps the dark ink ring."""
    assert ":focus-visible { outline: 3px solid var(--ink)" in HTML
    assert 'html[data-theme="dark"] :focus-visible { outline-color: var(--yellow); }' in HTML


def test_dark_theme_third_plate_keeps_dark_background():
    """Regression: #verdict .third used background: var(--ink); in dark
    theme --ink flips light, turning the plate into a white box with yellow
    text (~1.3:1 WCAG). The dark block must pin the light-theme appearance:
    dark plate, yellow text, pink span."""
    dark_block = HTML.split('html[data-theme="dark"] {')[1]
    assert 'html[data-theme="dark"] #verdict .third { background: #141414; color: var(--yellow); }' in dark_block
    assert 'html[data-theme="dark"] #verdict .third span { color: var(--pink); }' in dark_block


def test_social_and_theme_meta_tags():
    """The Pages build must carry sharing/metadata tags: description,
    Open Graph (with an absolute og:image on the Pages origin), twitter
    card, and per-scheme theme-color for mobile browser chrome."""
    head = HTML.split("<style>")[0]
    assert 'name="description"' in head
    assert 'property="og:title"' in head
    assert 'property="og:image" content="https://aa-blinov.github.io/eskobar-app/og-image.png"' in head
    assert 'name="twitter:card" content="summary_large_image"' in head
    assert head.count('name="theme-color"') == 2  # light + dark media variants
