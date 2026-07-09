# Handoff: Portfolio Redesign — "02 · Editorial"

## Overview
Personal portfolio site for Om Agrawal (CS student, UT Austin). Single-page layout: nav, split hero (headline + portrait), a "now" status strip, selected work list, recent writing index, experience timeline, contact. This is the "Editorial" direction — serif display type, generous whitespace, magnetic hover links, scroll-reveal animations.

## About the Design Files
The files in `reference/` are **design references written in HTML/React for prototyping only** — not production code to copy verbatim. `reference/preview.html` mounts the single component `V2Editorial` standalone at its native 1100×760 canvas size so you can open it directly in a browser and see exactly what to build. `v2-editorial.jsx` and `shared.jsx` are the prototype's React source — read them to lift exact colors, type scale, spacing, and copy, but recreate the UI using your codebase's existing stack (framework, component library, build tooling, responsive breakpoints) rather than dropping this JSX in as-is. If no frontend exists yet, plain semantic HTML/CSS with vanilla JS (or React, if you prefer) is a fine choice — nothing here depends on exotic tooling.

## Fidelity
**High-fidelity.** Colors, type, spacing, and copy below are final. The prototype was authored at a fixed 1100×760 desktop canvas — you'll need to make responsive decisions for tablet/mobile (stack the hero grid to one column, reduce type scale, collapse the nav) since that wasn't designed in this pass.

## Screens / Views
One long-scroll page, sections top to bottom:

1. **Nav** — sticky top bar, `padding: 20px 56px`, translucent background (`bg + "ee"`, `backdrop-filter: blur(10px)`), 1px bottom border. Left: wordmark "Om Agrawal" in display font, 18px. Right: flex row, 28px gap, 13px links — Work / Writing / Notes / Contact. Links use a "magnetic" hover effect (see Interactions).

2. **Hero** — `padding: 90px 56px 60px`, CSS grid `1.4fr 1fr`, 60px gap, vertically centered.
   - Left column: eyebrow label "Portfolio · 2026" (12px, uppercase, accent color, letter-spacing 1.5px, margin-bottom 24px). Headline (68px, display font, weight 300, line-height 1.05, letter-spacing -2px): "I build things **end-to-end** and write about it." — the italic span is in the accent color, weight 400. Below (32px margin-top, 16px body, line-height 1.65, max-width 480px, muted color): "CS at UT Austin. Researching inference systems with UTNS. Joining Anduril this summer. Trained GPT-2 from scratch on 4 A100s; writing about the stack as I learn it." Below that (36px margin-top): two magnetic links, 14px — "See selected work →" (accent color, underlined) and "Read the blog →" (muted).
   - Right column: portrait image, `aspect-ratio: 4/5`, `border-radius: 6px`, `object-fit: cover`.

3. **"Now" strip** — full-width bar, `padding: 24px 56px`, top+bottom 1px border, flex row, 18px gap, 13px, muted text. Pulsing 8px accent-colored dot (2s ease-in-out scale/opacity pulse) + "Now" label (bold, foreground color) + "Researching diffusion-model inference caching at UTNS." + right-aligned monospace "Austin · TX".

4. **Selected work** — heading "Selected work" (36px display font) + right-aligned monospace meta "2024 — 2026 · 9 projects". First 4 projects, each row: CSS grid `60px 1fr 280px`, 36px gap, `padding: 32px 0`, top 1px border. Columns: 2-digit index (monospace, muted) / title (30px display font) + blurb (14px, muted, max-width 540px) + tag list (11px monospace uppercase, muted, separated by "·") / project thumbnail (`aspect-ratio: 4/3`, `border-radius: 4px`, object-fit cover). Footer link: "View all 9 projects →" in accent, italic display font.

5. **Recent writing** — heading "Recent writing" + post count. Up to 5 rows, grid `120px 1fr 80px`, `padding: 18px 0`, top border: date (monospace, muted) / title (17px display font) / "read →" link (accent, italic, right-aligned).

6. **Experience** — heading "Experience". Rows per entry, grid `160px 1fr`, 24px gap, `padding: 20px 0`, top border: period (monospace, muted) / org name (22px display font) + role (13px, muted) inline, with an "INCOMING" pill badge (10px, accent border + text, pill radius) for the current/upcoming role + first bullet point (13px, muted, line-height 1.65) below when present.

7. **Contact** — large italic headline "Get in touch →" (56px, weight 300, accent arrow). Below: email / github / linkedin as underlined magnetic links, separated by "·", 16px, muted.

8. **Footer** — `padding: 24px 56px`, top border, 11px monospace, flex space-between: "© 2026 Om Agrawal" / "Austin, TX".

## Interactions & Behavior
- **Magnetic links**: on `mousemove`, the link translates toward the cursor within its own bounding box (max ~8px displacement), springs back on `mouseleave`. `transition: transform 0.25s cubic-bezier(0.2,0.8,0.2,1)`.
- **Scroll-reveal**: each major block (hero, each work row staggered by 80ms) fades/slides in (`opacity 0→1`, `translateY(16px)→0`) on entering the viewport, via IntersectionObserver, `0.7s cubic-bezier(0.2,0.8,0.2,1)`. Reveals once, doesn't re-trigger.
- **"Now" dot**: infinite pulse animation, scale 1→0.85, opacity 1→0.4, 2s ease-in-out, alternating.
- Nav links, work rows, and post rows are `cursor: pointer` (should route to their respective destinations — work → project detail, writing → blog post).
- No dark-mode toggle is in this screen, but the component accepts a `theme: 'light' | 'dark'` prop with a full dark palette baked in (see tokens) — worth wiring a toggle in production.

## State Management
Static content page — no client state beyond scroll-triggered reveal flags and per-link hover position. Data (projects, experience, blog posts, profile) should come from wherever your site already sources content (CMS, markdown, JSON) — see `data.jsx` for the current shape.

## Design Tokens

**Colors (light theme):**
- Background: `#faf8f3`
- Foreground text: `#1a1815`
- Muted text: `#6e6963`
- Subtle fill (image placeholders): `#f0ece4`
- Border: `#e7e1d6`
- Accent (chosen): Warm Terracotta `#c96442` — alternates offered: UT Burnt Orange `#bf5700`, Amber `#d4a04a`, Cool Blue `#3b6cdb`, Cyan `#2ba3a8`, Mono `#1a1a1a`

**Colors (dark theme, if wired up):**
- Background `#15130f` / Foreground `#ebe7e0` / Muted `#8a8680` / Subtle `#1f1c17` / Border `#2a2620`

**Typography:**
- Display font: `'Fraunces'` (serif, optical-size variable, weights 300–700) — used for headings, nav wordmark, "Get in touch". Alt option used weight-300 `'Geist'` sans for the same slots.
- Body/UI font: `'Geist'` sans, weights 300–700.
- Monospace (dates, tags, meta labels): `'JetBrains Mono'`.
- Scale: hero H1 68px/1.05 (-2px tracking) · section H2 36px · contact H2 56px italic · project title 30px · post title 17px · body 16px/1.65 · meta/labels 11–13px.

**Spacing:** section horizontal padding `56px`; section vertical rhythm `60–90px` top; row gaps `18–36px`.

**Radius:** images 4–6px; pill badges/buttons `999px` (full pill).

**Borders:** hairline `1px solid` in the border token above, used between every section and table row.

## Assets
- `profile.jpg` — portrait photo (real photo, already final).
- `images/nn.png`, `arbor.png`, `cornocopia.png`, `webserver.png` — project thumbnails (placeholders/real screenshots as available).
- `images/Anduril.png`, `UT-logo.png`, `foreflight.png`, `faa_seal.png` — experience org logos (referenced in data but not used in this particular screen's layout — kept for parity with the full site).
- Icons: Font Awesome 6.5.1 (CDN) — only used for a dark/light toggle icon not present on this screen by default.
- Font Awesome and Google Fonts are loaded via CDN `<link>` tags in `preview.html`; swap for your own font-loading strategy in production.

## Files
- `reference/preview.html` — open this directly in a browser for the full-fidelity, standalone reference render.
- `reference/v2-editorial.jsx` — the component source (React, inline Babel JSX).
- `reference/shared.jsx` — shared primitives used by the component (`SiteFrame`, `ProjectImage` placeholder pattern, tag chip).
- `reference/data.jsx` — current content (profile, projects, experience, blog posts) in its source shape.
- `reference/profile.jpg`, `reference/images/*` — asset files referenced above.
