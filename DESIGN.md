---
name: eskobar-app
description: Neobrutalist meme classifier with real ML behind it.
colors:
  primary: "#ffd500"
  ink: "#141414"
  neutral-bg: "#fff6e5"
  panel: "#ffffff"
  accent-pink: "#ff90e8"
  accent-blue: "#78d6ff"
  good: "#7cfc9b"
  bad: "#ff5c5c"
typography:
  body:
    fontFamily: "'Golos Text', 'Segoe UI', system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.5
  title:
    fontFamily: "'Unbounded', 'Segoe UI', sans-serif"
    fontSize: "48px"
    fontWeight: 800
    lineHeight: 1.15
    letterSpacing: "-0.02em"
rounded:
  none: "0"
spacing:
  sm: "8px"
  md: "16px"
  lg: "24px"
---

# Design System: eskobar-app

## Overview

Neobrutalism: flat acid colors on a cream background, thick black borders,
hard offset shadows, zero border radius, zero gradients. Loud by design —
the UI should look like the meme sounds.

## Colors

- Background `#fff6e5` (cream), panel `#ffffff`, ink `#141414`.
- Accents: yellow `#ffd500` (primary actions, highlight), pink `#ff90e8`
  (Escobar verdict), blue `#78d6ff` (secondary actions, loading),
  green `#7cfc9b` (fine), red `#ff5c5c` (crap, errors).
- Secondary text `#6b6353` (warm gray, tinted from the background hue).

## Typography

- Display: Unbounded 800, uppercase, tracking -0.02em (self-hosted, Cyrillic).
- Body: Golos Text 400/600/800 (self-hosted, Cyrillic + Latin).
- Numbers: tabular numerals for all percentages and scores.

## Layout

Single column, max-width 720px, centered. Generous space above headings,
tight groups inside panels. Mobile breakpoint at 560px: reduced padding,
stacked result headers, static language switch.

## Elevation & Depth

One elevation language only: 3px solid ink border + hard offset shadow
(`6px 6px 0 #141414`, small variant `4px 4px 0`). No soft blur shadows.
Press interaction: element translates toward the shadow and the shadow
shrinks (2px, then 0) — a physical button feel.

## Shapes

Zero border radius everywhere. Bars, chips, buttons, panels are all
rectangles. Icons are authored SVG strokes (plus, cross), never emoji.

## Components

- Option row: input + remove button.
- Buttons: add (blue), classify (yellow, large), remove (ghost → red hover),
  language switch (small, active = yellow).
- Result row: option text, score chip (color-coded), probability bar with
  ink border, probability chips per class.
- Verdict panel: pink (Escobar), green (choice), yellow (meh); black
  "third option" plate with yellow text on Escobar.
- Status/error plates: blue (working), red (error), ink border + shadow.

## Do's and Don'ts

Do keep every border 3px ink and every shadow hard-edged. Do animate bars
with an exponential ease-out. Don't introduce gradients, rounded corners,
soft shadows, or emoji icons. Don't add a second elevation style.

## Theme modes (added 2026-12)

Three modes cycled by the theme button: **auto** (follow the OS via
`prefers-color-scheme`, default), **light**, **dark**. The mode persists in
localStorage (`eskobar-theme`); the effective theme lands on
`<html data-theme>` and the mode on `data-theme-mode`. An inline script in
`<head>` applies the theme before first paint (no flash). In auto mode a
`matchMedia` listener re-applies on OS theme changes. Button icons:
auto `◐`, light `☀`, dark `☾`; tooltips are localized.

## Responsive breakpoints (added 2026-12)

- Desktop (>1024px): compact spacing — body padding 28px, panel padding 18px.
- Tablet (641–1024px): body padding 32px 20px, panel padding 20px.
- Phone (≤640px): single column, full-width controls, static lang switch,
  smaller title, panel padding 14px, wrapping action row.
- Touch (`pointer: coarse`): 44px minimum tap targets (48px model buttons),
  16px input font (no iOS zoom-on-focus).

Verified with playwright at 390×844, 768×1024, 1280×800 in both color
schemes: no horizontal overflow, theme cycling and OS-follow work.
