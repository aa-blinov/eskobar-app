# Product

<!-- impeccable:product-schema 1 -->

## Platform

web (browser-first demo) + local CLI/server (Python). Adaptive layout.

## Users

The primary user is a Russian-speaking developer who recognizes the Escobar
meme ("شو то хуйня, шо это хуйня") and wants to feed it two bad options and
get a verdict. Secondary audience: anyone curious about client-side ML
demos. No other audiences are confirmed.

## Product Purpose

To turn the Escobar meme into a working ML classifier demo: pass two or more
options, get per-option probabilities and a verdict. Success for the user is
a funny, instant, correct-enough verdict. Success for the product is an
honest, reproducible evaluation — no inflated metrics.

## Positioning

The mechanism a neighbouring product could not truthfully copy: a meme-grade
UI on top of a genuinely honest evaluation harness (stratified living-data
holdout, synthetic data excluded from test, JS-vs-Python inference parity
check). Most joke demos have no eval at all; this one publishes its failures.

## Operating Context

The user opens the Pages URL (or runs `python server.py` locally), types two
or more options, presses Classify. In the browser build the model weights
download once (~100 MB) and are cached; inference runs on-device. In the
server build the first request after startup pays a ~7 s encoder warmup.

## Capabilities and Constraints

Capabilities: three-class classification with probabilities; Russian and
English UI; local CLI; three inference backends; online head retraining from
new labels.

Constraints: no sarcasm understanding without context; the fine/meh boundary
is blurry even for humans; the browser full model is ~1 point below the server
model; lite/tiny are lower by design; first browser load downloads ~100 MB; server build is not hardened
for public production (no auth, no rate limiting).

## Brand Commitments

Neobrutalist visual style: cream background, 3px black borders, hard offset
shadows, flat acid colors, zero gradients. Profanity is part of the meme and
stayed in the Russian UI by the owner's explicit decision.

## Evidence on Hand

Measured: server BGE-m3+logreg 81.5%, browser bge-m3 80.3%, browser mpnet 72.3%,
browser e5-small 68.8%, NB 63.0% — all on the same 173-phrase living holdout. JS inference matches Python to 0.1% on
four probe phrases. Claimed but not measured: nothing. No users, no
testimonials, no uptime numbers exist.

## Product Principles

Honest metrics over flattering ones. Client-side inference over server
round-trips when quality allows. The meme is the product; the ML is real but
serves the joke, not the other way around.

## Accessibility & Inclusion

Keyboard-operable controls, visible focus outlines, aria-live result regions,
RU/EN language switch with browser-language detection. Contrast follows the
neobrutalist palette (black on cream/acid colors). No audio, no motion-only
information.
