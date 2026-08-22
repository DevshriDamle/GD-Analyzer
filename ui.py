"""Presentation layer — design tokens, CSS, and chart builders.

Kept out of `app.py` so the page file stays readable as a sequence of screens,
and out of `core/` so the pipeline stays framework-free.

Chart colours are the validated reference palette. The slot *order* is the
colour-vision-deficiency safety mechanism, not a cosmetic choice: both modes
clear adjacent-pair CVD dE >= 8 and normal-vision dE >= 15. Re-run the palette
validator before editing any hex here, and never cycle past slot 8 — fold the
tail into "Other" instead.
"""

from __future__ import annotations

from string import Template
from typing import Any, Dict, Sequence

import altair as alt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- tokens

CATEGORICAL = {
    'light': ['#2a78d6', '#eb6834', '#1baf7a', '#eda100',
              '#e87ba4', '#008300', '#4a3aa7', '#e34948'],
    'dark':  ['#3987e5', '#d95926', '#199e70', '#c98500',
              '#d55181', '#008300', '#9085e9', '#e66767'],
}

SEQUENTIAL = {
    # Ordinal use (discrete ordered marks): the step nearest the surface must
    # still clear 2:1, so light starts at step 250 rather than 100.
    'light': ['#86b6ef', '#6da7ec', '#5598e7', '#3987e5',
              '#2a78d6', '#256abf', '#1c5cab', '#184f95'],
    'dark':  ['#184f95', '#1c5cab', '#256abf', '#2a78d6',
              '#3987e5', '#5598e7', '#6da7ec', '#86b6ef'],
}

HEATMAP = {
    # Continuous-magnitude use: the full 100->700 range, where the lightest step
    # means "near zero" and is allowed to recede toward the surface. The wider
    # span is what keeps the in-cell value labels legible at both ends.
    'light': ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec',
              '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab',
              '#184f95', '#0d366b'],
    'dark':  ['#0d366b', '#104281', '#184f95', '#1c5cab', '#256abf',
              '#2a78d6', '#3987e5', '#5598e7', '#6da7ec', '#86b6ef',
              '#9ec5f4', '#cde2fb'],
}

# Score at which the in-cell label flips from ink to white. Below this the fill
# is light enough that near-black wins; above it the fill is dark enough that
# white does. Both sides clear 3:1 against their fill.
_HEATMAP_FLIP = {'light': 6, 'dark': 5}

TOKENS = {
    'light': {
        'surface': '#fcfcfb', 'raised': '#ffffff', 'sunken': '#f4f3f0',
        'ink': '#0b0b0b', 'ink2': '#52514e', 'ink3': '#82817b',
        'line': '#e6e4df', 'grid': '#eeece8',
        'accent': '#2a78d6', 'accent_wash': '#eef4fd',
        'good': '#0ca30c', 'warning': '#fab219', 'critical': '#d03b3b',
        'shadow': '0 1px 2px rgba(16,15,14,.04), 0 4px 16px rgba(16,15,14,.05)',
    },
    'dark': {
        'surface': '#1a1a19', 'raised': '#232322', 'sunken': '#151514',
        'ink': '#ffffff', 'ink2': '#c3c2b7', 'ink3': '#8e8d85',
        'line': '#383835', 'grid': '#2b2b29',
        'accent': '#3987e5', 'accent_wash': '#182635',
        'good': '#0ca30c', 'warning': '#fab219', 'critical': '#d03b3b',
        'shadow': '0 1px 2px rgba(0,0,0,.3), 0 4px 16px rgba(0,0,0,.25)',
    },
}

FONT = ("Inter, 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', "
        "Arial, sans-serif")


def mode() -> str:
    """Active theme, 'light' or 'dark'.

    Streamlit reports this one rerun late while a theme change is in flight,
    which is why it is read fresh on every rerun rather than cached.
    """
    try:
        return 'dark' if st.context.theme.type == 'dark' else 'light'
    except Exception:
        return 'light'


def tokens() -> Dict[str, str]:
    return TOKENS[mode()]


def speaker_colors(speakers: Sequence[str]) -> Dict[str, str]:
    """Colour by identity, so filtering a speaker out never repaints the rest."""
    slots = CATEGORICAL[mode()]
    return {s: slots[i % len(slots)] for i, s in enumerate(speakers)}


def _esc(text: Any) -> str:
    return (str(text).replace('&', '&amp;').replace('<', '&lt;')
            .replace('>', '&gt;').replace('"', '&quot;'))


# ---------------------------------------------------------------- css

_CSS = Template("""
<style>
  :root {
    --gd-surface: $surface;  --gd-raised: $raised;  --gd-sunken: $sunken;
    --gd-ink: $ink;          --gd-ink2: $ink2;      --gd-ink3: $ink3;
    --gd-line: $line;        --gd-grid: $grid;
    --gd-accent: $accent;    --gd-accent-wash: $accent_wash;
    --gd-good: $good;        --gd-warning: $warning;  --gd-critical: $critical;
    --gd-shadow: $shadow;
  }

  /* Roomier page gutters; Streamlit's default crowds a wide dashboard. */
  .block-container { padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1280px; }

  h1, h2, h3, h4 { letter-spacing: -.018em; }

  /* ---- hero ---- */
  .gd-hero { margin: 0 0 1.75rem; }
  .gd-hero-eyebrow {
    display: inline-flex; align-items: center; gap: .45rem;
    font-size: .74rem; font-weight: 600; letter-spacing: .07em;
    text-transform: uppercase; color: var(--gd-accent);
    background: var(--gd-accent-wash); border-radius: 100px;
    padding: .3rem .7rem; margin-bottom: .85rem;
  }
  .gd-hero h1 {
    font-size: 2.3rem; font-weight: 680; line-height: 1.12;
    margin: 0 0 .45rem; color: var(--gd-ink);
  }
  .gd-hero p { margin: 0; color: var(--gd-ink2); font-size: 1.02rem; max-width: 60ch; }

  /* ---- section heading ---- */
  .gd-sec { margin: 2rem 0 .9rem; }
  .gd-sec:first-child { margin-top: .5rem; }
  .gd-sec h3 {
    font-size: 1.02rem; font-weight: 640; color: var(--gd-ink);
    margin: 0 0 .15rem; letter-spacing: -.01em;
  }
  .gd-sec p { margin: 0; font-size: .855rem; color: var(--gd-ink3); }

  /* ---- kpi cards ---- */
  .gd-kpis { display: grid; gap: .75rem; margin: .25rem 0 .5rem; }
  .gd-kpi {
    background: var(--gd-raised); border: 1px solid var(--gd-line);
    border-radius: .7rem; padding: .95rem 1.05rem; box-shadow: var(--gd-shadow);
  }
  .gd-kpi-label {
    font-size: .755rem; font-weight: 600; letter-spacing: .045em;
    text-transform: uppercase; color: var(--gd-ink3); margin-bottom: .38rem;
  }
  .gd-kpi-value {
    font-size: 1.85rem; font-weight: 620; line-height: 1.05; color: var(--gd-ink);
  }
  .gd-kpi-sub { font-size: .8rem; color: var(--gd-ink3); margin-top: .3rem; }
  .gd-kpi-value.is-good { color: var(--gd-good); }
  .gd-kpi-value.is-warn { color: var(--gd-warning); }
  .gd-kpi-value.is-bad  { color: var(--gd-critical); }

  /* Hero figure: exactly one per view. */
  .gd-hero-figure { display: flex; align-items: baseline; gap: .55rem; }
  .gd-hero-figure .n { font-size: 3.1rem; font-weight: 660; line-height: 1; color: var(--gd-ink); }
  .gd-hero-figure .d { font-size: 1.05rem; color: var(--gd-ink3); font-weight: 500; }

  /* ---- speaker chip ---- */
  .gd-chip {
    display: inline-flex; align-items: center; gap: .42rem;
    font-size: .82rem; font-weight: 570; color: var(--gd-ink);
  }
  .gd-chip .dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 9px; }

  /* ---- transcript ---- */
  .gd-utt {
    display: grid; grid-template-columns: 6rem 1fr; gap: .9rem;
    padding: .7rem .85rem; border-radius: .55rem; margin-bottom: .3rem;
    border-left: 3px solid var(--c);
    background: var(--gd-raised); border-top: 1px solid var(--gd-line);
    border-right: 1px solid var(--gd-line); border-bottom: 1px solid var(--gd-line);
  }
  .gd-utt .meta { text-align: left; }
  .gd-utt .who { display: flex; align-items: center; gap: .38rem; font-size: .8rem;
                 font-weight: 600; color: var(--gd-ink); }
  .gd-utt .who .dot { width: 8px; height: 8px; border-radius: 50%;
                      background: var(--c); flex: 0 0 8px; }
  .gd-utt .t { font-size: .72rem; color: var(--gd-ink3); margin-top: .18rem;
               font-variant-numeric: tabular-nums; }
  .gd-utt .text { color: var(--gd-ink); line-height: 1.58; font-size: .93rem; }

  /* ---- score meters ---- */
  .gd-meter { margin-bottom: .62rem; }
  .gd-meter-top {
    display: flex; justify-content: space-between; align-items: baseline;
    font-size: .82rem; margin-bottom: .28rem;
  }
  .gd-meter-top .k { color: var(--gd-ink2); }
  .gd-meter-top .v { color: var(--gd-ink); font-weight: 620;
                     font-variant-numeric: tabular-nums; }
  .gd-meter-track {
    height: 6px; border-radius: 100px; background: var(--gd-sunken);
    overflow: hidden;
  }
  .gd-meter-fill { height: 100%; border-radius: 100px; background: var(--gd-accent); }

  /* ---- generic card ---- */
  .gd-card {
    background: var(--gd-raised); border: 1px solid var(--gd-line);
    border-radius: .7rem; padding: 1.05rem 1.15rem; box-shadow: var(--gd-shadow);
    margin-bottom: .75rem;
  }
  .gd-card h4 {
    font-size: .78rem; font-weight: 620; letter-spacing: .045em;
    text-transform: uppercase; color: var(--gd-ink3); margin: 0 0 .6rem;
  }
  .gd-card ul { margin: 0; padding-left: 1.05rem; }
  .gd-card li { color: var(--gd-ink); font-size: .9rem; line-height: 1.55;
                margin-bottom: .32rem; }
  .gd-card li:last-child { margin-bottom: 0; }
  .gd-card p { color: var(--gd-ink); font-size: .93rem; line-height: 1.6; margin: 0; }
  .gd-empty { color: var(--gd-ink3); font-style: italic; }

  /* ---- widget polish (data-testid is the stable hook) ---- */
  [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: .35rem; }
  [data-testid="stTabs"] [data-baseweb="tab"] {
    font-weight: 560; letter-spacing: -.005em;
  }
  [data-testid="stFileUploaderDropzone"] {
    border-style: dashed; border-width: 1.5px; background: var(--gd-sunken);
  }
  [data-testid="stExpander"] details {
    border-radius: .7rem; border-color: var(--gd-line);
    background: var(--gd-raised);
  }
  [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
  [data-testid="stMetricValue"] { font-weight: 620; }
</style>
""")


def inject_css() -> None:
    """Emit the stylesheet with the active mode's values baked in.

    Concrete values rather than a `prefers-color-scheme` block: Streamlit's
    theme is chosen in its own settings menu, which is not necessarily the OS
    preference, so a media query would desync the cards from the app chrome.
    """
    st.markdown(_CSS.substitute(tokens()), unsafe_allow_html=True)


# ---------------------------------------------------------------- blocks

def hero(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    parts = ['<div class="gd-hero">']
    if eyebrow:
        parts.append(f'<div class="gd-hero-eyebrow">{_esc(eyebrow)}</div>')
    parts.append(f'<h1>{_esc(title)}</h1><p>{_esc(subtitle)}</p></div>')
    st.markdown(''.join(parts), unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    cap = f'<p>{_esc(caption)}</p>' if caption else ''
    st.markdown(f'<div class="gd-sec"><h3>{_esc(title)}</h3>{cap}</div>',
                unsafe_allow_html=True)


def kpi_row(items: List[Dict[str, Any]]) -> None:
    """items: [{label, value, sub?, tone?}] — tone in {good, warn, bad}."""
    cells = []
    for it in items:
        tone = it.get('tone')
        cls = f' is-{tone}' if tone else ''
        sub = (f'<div class="gd-kpi-sub">{_esc(it["sub"])}</div>'
               if it.get('sub') else '')
        cells.append(
            f'<div class="gd-kpi">'
            f'<div class="gd-kpi-label">{_esc(it["label"])}</div>'
            f'<div class="gd-kpi-value{cls}">{_esc(it["value"])}</div>'
            f'{sub}</div>'
        )
    st.markdown(
        f'<div class="gd-kpis" style="grid-template-columns:repeat({len(items)},1fr)">'
        f'{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def hero_figure(value: Any, denom: str) -> None:
    st.markdown(
        f'<div class="gd-hero-figure"><span class="n">{_esc(value)}</span>'
        f'<span class="d">{_esc(denom)}</span></div>',
        unsafe_allow_html=True,
    )


def chip(name: str, color: str) -> str:
    return (f'<span class="gd-chip"><span class="dot" '
            f'style="background:{color}"></span>{_esc(name)}</span>')


def utterance(speaker: str, color: str, start: float, end: float, text: str) -> str:
    return (
        f'<div class="gd-utt" style="--c:{color}">'
        f'<div class="meta">'
        f'<div class="who"><span class="dot"></span>{_esc(speaker)}</div>'
        f'<div class="t">{start:.1f}s – {end:.1f}s</div></div>'
        f'<div class="text">{_esc(text)}</div></div>'
    )


def meters(scores: Dict[str, Any], keys: Sequence[str]) -> None:
    t = tokens()
    rows = []
    for k in keys:
        v = scores.get(k, 0) or 0
        pct = max(0.0, min(100.0, float(v) * 10))
        rows.append(
            f'<div class="gd-meter"><div class="gd-meter-top">'
            f'<span class="k">{_esc(k.replace("_", " ").title())}</span>'
            f'<span class="v">{v}/10</span></div>'
            f'<div class="gd-meter-track"><div class="gd-meter-fill" '
            f'style="width:{pct:.0f}%;background:{t["accent"]}"></div></div></div>'
        )
    st.markdown(''.join(rows), unsafe_allow_html=True)


def card(title: str, items: Sequence[str], empty: str = 'None identified') -> str:
    if items:
        body = '<ul>' + ''.join(f'<li>{_esc(i)}</li>' for i in items) + '</ul>'
    else:
        body = f'<p class="gd-empty">{_esc(empty)}</p>'
    return f'<div class="gd-card"><h4>{_esc(title)}</h4>{body}</div>'


def prose_card(title: str, text: str) -> str:
    body = _esc(text) if text else '<span class="gd-empty">—</span>'
    return f'<div class="gd-card"><h4>{_esc(title)}</h4><p>{body}</p></div>'


# ---------------------------------------------------------------- charts

def _base(chart: alt.Chart) -> alt.Chart:
    """Shared chrome: hairline solid grid, no view border, one type family."""
    t = tokens()
    return (
        chart
        .configure_view(stroke=None)
        .configure_axis(
            labelFont=FONT, titleFont=FONT,
            labelColor=t['ink2'], titleColor=t['ink3'],
            labelFontSize=11, titleFontSize=11, titleFontWeight=500,
            gridColor=t['grid'], gridWidth=1, gridDash=[],
            domain=False, tickColor=t['grid'], tickSize=4,
            labelPadding=6, titlePadding=10,
        )
        .configure_legend(
            labelFont=FONT, titleFont=FONT,
            labelColor=t['ink2'], titleColor=t['ink3'],
            labelFontSize=11, titleFontSize=11, symbolType='circle',
            symbolSize=90, orient='top', direction='horizontal',
            offset=8, titlePadding=6,
        )
        .configure_text(font=FONT)
    )


def speaking_time_chart(speakers: Sequence[str], times: Dict[str, float]) -> alt.Chart:
    """Magnitude by identity. Values are direct-labelled at the bar tip, which
    also supplies the contrast relief the lighter palette slots require."""
    t = tokens()
    cmap = speaker_colors(speakers)
    total = sum(times.get(s, 0.0) for s in speakers) or 1.0
    df = pd.DataFrame({
        'Speaker': list(speakers),
        'Seconds': [round(times.get(s, 0.0), 1) for s in speakers],
        'Share': [times.get(s, 0.0) / total for s in speakers],
    })
    order = df.sort_values('Seconds', ascending=False)['Speaker'].tolist()

    base = alt.Chart(df).encode(
        y=alt.Y('Speaker:N', sort=order, title=None,
                axis=alt.Axis(labelFontSize=12, labelFontWeight=600,
                              labelColor=t['ink'])),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
        x=alt.X('Seconds:Q', title='Seconds',
                axis=alt.Axis(format='~s', tickCount=5)),
        color=alt.Color('Speaker:N',
                        scale=alt.Scale(domain=list(speakers),
                                        range=[cmap[s] for s in speakers]),
                        legend=None),
        tooltip=[alt.Tooltip('Speaker:N'),
                 alt.Tooltip('Seconds:Q', format='.1f', title='Seconds'),
                 alt.Tooltip('Share:Q', format='.1%', title='Share of talk')],
    )
    labels = base.mark_text(
        align='left', dx=7, fontSize=11, fontWeight=600, color=t['ink2'],
    ).encode(
        x=alt.X('Seconds:Q'),
        text=alt.Text('Seconds:Q', format='.0f'),
    )
    return _base((bars + labels).properties(
        height=max(110, 40 * len(speakers)), padding={'right': 34}))


def timeline_chart(turns: Sequence[Dict[str, Any]],
                   speakers: Sequence[str]) -> alt.Chart | None:
    """Who held the floor, when. One lane per speaker keeps turns from
    overplotting, and the lane label carries identity alongside the colour."""
    if not turns:
        return None
    t = tokens()
    cmap = speaker_colors(speakers)
    df = pd.DataFrame([
        {'Speaker': x['speaker'], 'Start': round(x['start'], 2),
         'End': round(x['end'], 2), 'Seconds': round(x['end'] - x['start'], 2)}
        for x in turns
    ])
    chart = alt.Chart(df).mark_bar(cornerRadius=2, size=14).encode(
        x=alt.X('Start:Q', title='Seconds', axis=alt.Axis(tickCount=8)),
        x2='End:Q',
        y=alt.Y('Speaker:N', sort=list(speakers), title=None,
                axis=alt.Axis(labelFontSize=12, labelFontWeight=600,
                              labelColor=t['ink'])),
        color=alt.Color('Speaker:N',
                        scale=alt.Scale(domain=list(speakers),
                                        range=[cmap[s] for s in speakers]),
                        legend=None),
        tooltip=[alt.Tooltip('Speaker:N'),
                 alt.Tooltip('Start:Q', format='.1f'),
                 alt.Tooltip('End:Q', format='.1f'),
                 alt.Tooltip('Seconds:Q', format='.1f', title='Turn length')],
    ).properties(height=max(110, 38 * len(speakers)))
    return _base(chart)


def scores_heatmap(individuals: Sequence[Dict[str, Any]],
                   keys: Sequence[str]) -> alt.Chart | None:
    """Six dimensions x N speakers.

    A heatmap rather than grouped bars: at six series the grouped form becomes a
    forest of thin bars and the cross-speaker comparison it exists for gets
    harder, not easier. Magnitude is one hue light->dark, and every cell is
    labelled so the value never depends on reading the colour.

    Dimensions run down the y-axis, not across the x: the dimension names are
    long ("Domain Depth", "Contribution") and collide into an unreadable row
    when laid horizontally, while speaker names are short and tile cleanly.
    """
    if not individuals:
        return None
    t = tokens()
    rows = []
    for a in individuals:
        for k in keys:
            rows.append({
                'Speaker': a['speaker'],
                'Dimension': k.replace('_', ' ').title(),
                'Score': a.get('scores', {}).get(k, 0) or 0,
            })
    df = pd.DataFrame(rows)
    dims = [k.replace('_', ' ').title() for k in keys]
    order = [a['speaker'] for a in individuals]

    base = alt.Chart(df).encode(
        x=alt.X('Speaker:N', sort=order, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=12, labelFontWeight=600,
                              labelColor=t['ink'], grid=False, ticks=False,
                              orient='top')),
        y=alt.Y('Dimension:N', sort=dims, title=None,
                axis=alt.Axis(labelFontSize=11, labelColor=t['ink2'],
                              grid=False, ticks=False)),
    )
    # 2px surface gap between cells, drawn as a stroke in the surface colour.
    cells = base.mark_rect(
        cornerRadius=4, stroke=t['surface'], strokeWidth=2,
    ).encode(
        color=alt.Color(
            'Score:Q',
            scale=alt.Scale(domain=[0, 10], range=HEATMAP[mode()]),
            legend=alt.Legend(title='Score', format='d', gradientLength=120),
        ),
        tooltip=[alt.Tooltip('Speaker:N'), alt.Tooltip('Dimension:N'),
                 alt.Tooltip('Score:Q', format='d')],
    )
    # Ink or white by cell luminance, so the label always clears its fill.
    ink = '#0b0b0b' if mode() == 'light' else '#ffffff'
    over = '#ffffff' if mode() == 'light' else '#0b0b0b'
    labels = base.mark_text(fontSize=11, fontWeight=600).encode(
        text=alt.Text('Score:Q', format='d'),
        color=alt.condition(alt.datum.Score >= _HEATMAP_FLIP[mode()],
                            alt.value(over), alt.value(ink)),
    )
    return _base((cells + labels).properties(height=42 * len(dims)))
