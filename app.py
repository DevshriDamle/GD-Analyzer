"""GD Analyzer — Streamlit front end.

Replaces the React + FastAPI pair. All processing runs in-process through
core.pipeline; there is no HTTP layer, no CORS, and no upload directory.
Presentation lives in `ui.py`; this file is the screen sequence.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import ui
from core import diarize, pipeline, transcribe
from core.analysis import AnalysisError
from core.diarize import DiarizationAuthError

load_dotenv()


def _flag(name: str) -> bool | None:
    raw = (os.getenv(name) or '').strip().lower()
    if raw in {'1', 'true', 'yes', 'on'}:
        return True
    if raw in {'0', 'false', 'no', 'off'}:
        return False
    return None


def _byok_mode() -> bool:
    """Whether each visitor must supply their own credentials.

    On a shared deployment the operator's own keys must never be used or shown:
    they would be spent on strangers' traffic, and pre-filling a password field
    ships the secret to the browser. So bring-your-own-key is the default on any
    hosted runtime, and only local runs fall back to `.env` for convenience.
    `GD_BYOK` overrides in either direction.
    """
    explicit = _flag('GD_BYOK')
    if explicit is not None:
        return explicit
    return bool(os.getenv('SPACE_ID') or os.getenv('SPACE_HOST'))


BYOK = _byok_mode()

if BYOK:
    # Defence in depth. core/diarize.py and core/analysis.py each fall back to
    # os.getenv when no key is passed in, so hiding the sidebar values would not
    # be enough on its own — an operator key set as a Space secret would still
    # be picked up silently. Removing them from the environment makes that
    # fallback impossible rather than merely unused.
    for _leak in ('GEMINI_API_KEY', 'HF_TOKEN', 'HUGGINGFACE_TOKEN',
                  'HUGGING_FACE_HUB_TOKEN', 'HF_API_TOKEN'):
        os.environ.pop(_leak, None)

st.set_page_config(
    page_title='GD Analyzer',
    page_icon='🎙️',
    layout='wide',
    initial_sidebar_state='expanded',
)

SCORE_KEYS = ['relevance', 'contribution', 'clarity',
              'teamwork', 'leadership', 'domain_depth']

ui.inject_css()


@st.cache_resource(show_spinner=False)
def get_whisper(model_size: str, compute_type: str):
    return transcribe.load_model(model_size, compute_type)


@st.cache_resource(show_spinner=False)
def get_diarizer(_hf_token: str, pipeline_name: str = diarize.PIPELINE_NAME):
    """Cached on the pipeline name, not the token.

    `st.cache_resource` is process-wide, shared by every visitor. The loaded
    pipeline is identical whoever fetched it — the token only authorises the
    download — so keying on the token would put visitor credentials into a
    shared cache key and hold one copy of a ~250 MB model per distinct token.
    The leading underscore is what tells Streamlit not to hash that argument.
    """
    return diarize.load_pipeline(_hf_token)


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f'{m}m {s:02d}s' if m else f'{s}s'


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown('#### Configuration')

    with st.expander('Credentials', expanded=BYOK):
        if BYOK:
            st.caption(
                'This app runs on **your own** API keys. They are used only to '
                'process this session\'s recording, are never written to disk, '
                'logged, or shared, and are gone when you close the tab.'
            )

        gemini_key = st.text_input(
            'Gemini API key',
            value='' if BYOK else os.getenv('GEMINI_API_KEY', ''),
            type='password',
            placeholder='AIza…' if BYOK else None,
            help='Free key from Google AI Studio: '
                 'https://aistudio.google.com/app/apikey',
        )
        hf_token = st.text_input(
            'Hugging Face token',
            value='' if BYOK else os.getenv('HF_TOKEN', ''),
            type='password',
            placeholder='hf_…' if BYOK else None,
            help='Read token from https://huggingface.co/settings/tokens. '
                 'Needed only for diarization.',
        )

        if BYOK:
            st.caption(
                'The diarization models are gated. With the **same** account as '
                'your token, accept the terms on all three:\n\n'
                '- [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)\n'
                '- [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)\n'
                '- [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)\n\n'
                'No token is needed if you upload one file per speaker.'
            )

    if not BYOK:
        loaded = []
        if os.getenv('GEMINI_API_KEY'):
            loaded.append('Gemini')
        if os.getenv('HF_TOKEN'):
            loaded.append('Hugging Face')
        if loaded:
            st.caption('Loaded from .env: ' + ', '.join(loaded))

    st.divider()
    st.markdown('###### Transcription')
    model_size = st.selectbox(
        'Whisper model', ['tiny.en', 'base.en', 'small.en', 'medium.en'],
        index=1,
        help='Larger is more accurate and slower. base.en is a good CPU default.',
    )
    compute_type = st.selectbox(
        'Compute type', ['int8', 'int8_float32', 'float32'], index=0,
        help='int8 is fastest on CPU and the quality cost is small.',
    )

    st.divider()
    run_analysis = st.checkbox(
        'Run Gemini analysis', value=True,
        help='Uncheck to only transcribe and diarize — no scoring, no PDFs.')

    st.caption('Models are cached after first load. The first run downloads '
               'roughly 250 MB and will be slow.')


# ---------------------------------------------------------------- input

ui.hero(
    'GD Analyzer',
    'Upload a group discussion and get a speaker-attributed transcript, '
    'per-speaker HR scoring, and downloadable PDF reports.',
    eyebrow='Speech analytics',
)

if BYOK:
    st.info(
        'This is a **bring-your-own-key** deployment: add your own Gemini API '
        'key (and a Hugging Face token, for single-file diarization) under '
        '**Credentials** in the sidebar. Keys are used for your session only — '
        'never stored or shared.',
        icon=':material/key:',
    )

col_left, col_right = st.columns([2, 1], gap='large')

with col_left:
    topic = st.text_input('Discussion topic',
                          value='Effects of Social Media on Youth')
    uploaded = st.file_uploader(
        'Audio files',
        type=['wav', 'mp3', 'm4a', 'ogg', 'flac', 'webm', 'mp4'],
        accept_multiple_files=True,
        help='One file = a group recording, which gets diarized. '
             'Multiple files = one recording per speaker, no diarization needed.',
    )

with col_right:
    known_count = st.checkbox('I know the speaker count', value=True)
    num_speakers = st.number_input(
        'Number of speakers', min_value=1, max_value=10, value=4,
        disabled=not known_count,
        help='Supplying the exact count measurably improves diarization accuracy.',
    )
    if uploaded:
        if len(uploaded) == 1:
            st.info('**Single recording** — diarization will separate speakers.')
        else:
            st.info(f'**{len(uploaded)} files** — one speaker per file, '
                    'no diarization needed.')

start = st.button('Analyze discussion', type='primary',
                  disabled=not uploaded, width='stretch')


# ---------------------------------------------------------------- run

if start:
    needs_diarization = len(uploaded) == 1

    if needs_diarization and not hf_token:
        st.error('A single group recording needs diarization, which requires a '
                 'Hugging Face token. Add yours under **Credentials** in the '
                 'sidebar, or upload one file per speaker instead — that route '
                 'needs no token.')
        st.stop()
    if run_analysis and not gemini_key:
        st.error('Add your Gemini API key under **Credentials** in the sidebar, '
                 'or uncheck "Run Gemini analysis" to transcribe only.')
        st.stop()

    work_dir = tempfile.mkdtemp(prefix='gd_')
    saved_paths = []
    for idx, f in enumerate(uploaded):
        # Index-prefixed basename: the browser-supplied name is untrusted and two
        # uploads can share one.
        safe_name = f'{idx}_{Path(f.name).name}'
        dest = Path(work_dir) / safe_name
        dest.write_bytes(f.getbuffer())
        saved_paths.append(str(dest))

    progress = st.progress(0.0)
    try:
        with st.status('Processing…', expanded=True) as status:
            def on_progress(fraction: float, message: str):
                progress.progress(fraction)
                status.update(label=message)

            status.update(label='Loading models…')
            whisper_model = get_whisper(model_size, compute_type)
            diar_pipeline = get_diarizer(hf_token) if needs_diarization else None

            result = pipeline.run_pipeline(
                saved_paths,
                topic=topic,
                whisper_model=whisper_model,
                diar_pipeline=diar_pipeline,
                num_speakers=int(num_speakers) if known_count and needs_diarization else None,
                work_dir=work_dir,
                gemini_api_key=gemini_key or None,
                run_analysis=run_analysis,
                progress_cb=on_progress,
            )
            status.update(label='Complete', state='complete')

        st.session_state['result'] = result

    except DiarizationAuthError as e:
        st.error(f'Diarization model unavailable.\n\n{e}')
        st.stop()
    except AnalysisError as e:
        st.error(f'Gemini analysis failed.\n\n{e}')
        st.stop()
    except Exception as e:
        # A raw traceback can carry request URLs and argument values, which is
        # a poor thing to render into a stranger's browser on a shared host.
        # Locally the full trace is far more useful than a tidy message.
        if BYOK:
            st.error(f'Processing failed: {type(e).__name__}: {e}')
        else:
            st.exception(e)
        st.stop()
    finally:
        progress.empty()


# ---------------------------------------------------------------- results

result = st.session_state.get('result')

if result:
    speakers = result['speakers']
    quality = result['attribution_quality']
    cmap = ui.speaker_colors(speakers)

    total_words = quality['total_words']
    unattributed = quality['unattributed_words']
    miss_pct = (unattributed / total_words * 100) if total_words else 0.0

    st.divider()
    ui.kpi_row([
        {'label': 'Speakers', 'value': len(speakers)},
        {'label': 'Duration', 'value': fmt_duration(result['duration_sec'])},
        {'label': 'Words', 'value': f'{total_words:,}'},
        {'label': 'Unattributed',
         'value': unattributed,
         'sub': f'{miss_pct:.1f}% of words',
         # Attribution quality is the one number that says whether to trust the
         # rest of the page, so it is toned rather than left neutral.
         'tone': 'good' if unattributed == 0 else
                 ('warn' if miss_pct < 2 else 'bad')},
    ])

    tab_overview, tab_transcript, tab_speakers, tab_downloads = st.tabs(
        ['Overview', 'Transcript', 'Speakers', 'Reports'])

    # ---- overview
    with tab_overview:
        analysis = result.get('analysis')

        if analysis:
            group = analysis['group']
            ui.section('Collaboration', 'How the group performed as a unit.')
            h1, h2 = st.columns([1, 2], gap='large')
            with h1:
                ui.hero_figure(group.get('collaboration_score', '—'), '/ 10')
                st.caption('Collaboration score')
            with h2:
                st.markdown(
                    ui.prose_card('Summary', group.get('summary', '')),
                    unsafe_allow_html=True,
                )

        ui.section('Speaking time', 'Total time each speaker held the floor.')
        st.altair_chart(
            ui.speaking_time_chart(speakers, result['speaking_times']),
            width='stretch', theme=None,
        )

        ui.section('Speaker timeline', 'Each bar is one uninterrupted turn.')
        timeline = ui.timeline_chart(result['turns'], speakers)
        if timeline is not None:
            st.altair_chart(timeline, width='stretch', theme=None)
        else:
            st.caption('No turns to plot.')

        if analysis:
            group = analysis['group']
            ui.section('Scores by speaker',
                       'Gemini rating on six dimensions, 0–10.')
            heat = ui.scores_heatmap(analysis['individuals'], SCORE_KEYS)
            if heat is not None:
                st.altair_chart(heat, width='stretch', theme=None)
                with st.expander('View as table'):
                    st.dataframe(
                        pd.DataFrame(
                            [[a.get('scores', {}).get(k, 0) for k in SCORE_KEYS]
                             for a in analysis['individuals']],
                            index=[a['speaker'] for a in analysis['individuals']],
                            columns=[k.replace('_', ' ').title()
                                     for k in SCORE_KEYS],
                        ),
                        width='stretch',
                    )

            ui.section('Group findings')
            g1, g2 = st.columns(2, gap='medium')
            with g1:
                st.markdown(ui.card('Key themes', group.get('key_themes', [])),
                            unsafe_allow_html=True)
                st.markdown(
                    ui.card('Leadership', [
                        str(lead.get('speaker')) + ' — '
                        + ', '.join(lead.get('evidence', []))
                        for lead in group.get('leadership', [])
                    ]),
                    unsafe_allow_html=True,
                )
            with g2:
                st.markdown(
                    ui.card('HR recommendations',
                            group.get('hr_recommendations', [])),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    ui.card('Conflicts', group.get('conflicts', []) or []),
                    unsafe_allow_html=True,
                )
            st.markdown(
                ui.prose_card('Discussion flow',
                              group.get('discussion_flow', '')),
                unsafe_allow_html=True,
            )
        else:
            st.info('Gemini analysis was not run, so scoring and group findings '
                    'are unavailable.')

    # ---- transcript
    with tab_transcript:
        ui.section('Transcript',
                   'Colour-coded by speaker. Scan this to judge attribution '
                   'quality.')

        f1, f2 = st.columns([3, 1], gap='large')
        with f1:
            pick = st.multiselect('Filter speakers', speakers, default=speakers,
                                  label_visibility='collapsed',
                                  placeholder='Filter speakers')
        with f2:
            query = st.text_input('Search', label_visibility='collapsed',
                                  placeholder='Search transcript…')

        rows = [
            u for u in result['utterances']
            if u['speaker'] in pick
            and (not query or query.lower() in u['text'].lower())
        ]
        st.caption(f'{len(rows)} of {len(result["utterances"])} utterances')

        if not rows:
            st.info('No utterances match the current filters.')
        else:
            st.markdown(
                ''.join(
                    ui.utterance(u['speaker'], cmap.get(u['speaker'], '#94a3b8'),
                                 u['start'], u['end'], u['text'])
                    for u in rows
                ),
                unsafe_allow_html=True,
            )

    # ---- speakers
    with tab_speakers:
        analysis = result.get('analysis')
        if not analysis:
            st.info('Gemini analysis was not run.')
        else:
            ui.section('Per-speaker breakdown',
                       'Scores, evidence, and recommended actions.')
            for a in analysis['individuals']:
                name = a['speaker']
                label = f"{name}  ·  {a.get('speaking_time_sec', 0):.0f}s spoken"
                with st.expander(label, expanded=False):
                    st.markdown(ui.chip(name, cmap.get(name, '#94a3b8')),
                                unsafe_allow_html=True)

                    s1, s2 = st.columns([1, 1], gap='large')
                    with s1:
                        ui.meters(a.get('scores', {}) or {}, SCORE_KEYS)
                    with s2:
                        st.markdown(
                            ui.prose_card('Summary', a.get('summary', '')),
                            unsafe_allow_html=True,
                        )

                    c1, c2 = st.columns(2, gap='medium')
                    with c1:
                        st.markdown(ui.card('Strengths', a.get('strengths', [])),
                                    unsafe_allow_html=True)
                        st.markdown(
                            ui.card('Ideas proposed', a.get('ideas_proposed', [])),
                            unsafe_allow_html=True)
                    with c2:
                        st.markdown(
                            ui.card('Improvements', a.get('improvements', [])),
                            unsafe_allow_html=True)
                        st.markdown(
                            ui.card('Action items', a.get('action_items', [])),
                            unsafe_allow_html=True)

                    st.markdown(
                        ui.prose_card('HR recommendation',
                                      a.get('hr_recommendation', '')),
                        unsafe_allow_html=True,
                    )

    # ---- reports
    with tab_downloads:
        reports = result.get('reports') or {}
        if not reports:
            st.info('Reports are generated only when Gemini analysis runs.')
        else:
            ui.section('Reports', 'Formatted PDFs, ready to share.')
            d1, d2 = st.columns(2, gap='medium')
            with d1:
                st.download_button('Group report (PDF)', reports['group'],
                                   file_name='group_report.pdf',
                                   mime='application/pdf', width='stretch',
                                   type='primary')
            with d2:
                st.download_button('Transcript (PDF)', reports['transcript'],
                                   file_name='transcript.pdf',
                                   mime='application/pdf', width='stretch')

            individual = reports.get('individual', {})
            if individual:
                ui.section('Individual reports')
                cols = st.columns(min(3, len(individual)), gap='medium')
                for i, (speaker, pdf_bytes) in enumerate(individual.items()):
                    with cols[i % len(cols)]:
                        st.download_button(
                            speaker, pdf_bytes,
                            file_name='report_' + speaker.replace(' ', '_') + '.pdf',
                            mime='application/pdf', key=f'dl_{speaker}',
                            width='stretch',
                        )
