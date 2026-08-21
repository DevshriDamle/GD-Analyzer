"""GD Analyzer — Streamlit front end.

Replaces the React + FastAPI pair. All processing runs in-process through
core.pipeline; there is no HTTP layer, no CORS, and no upload directory.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core import diarize, pipeline, transcribe
from core.analysis import AnalysisError
from core.diarize import DiarizationAuthError

load_dotenv()
# Fall back to the legacy location so an existing backend/.env keeps working.
load_dotenv(Path(__file__).parent / 'backend' / '.env', override=False)

st.set_page_config(page_title='GD Analyzer', page_icon='🎙️', layout='wide')

SPEAKER_COLORS = ['#2563eb', '#10b981', '#f59e0b', '#8b5cf6',
                  '#ef4444', '#06b6d4', '#ec4899', '#84cc16']
SCORE_KEYS = ['relevance', 'contribution', 'clarity',
              'teamwork', 'leadership', 'domain_depth']


@st.cache_resource(show_spinner=False)
def get_whisper(model_size: str, compute_type: str):
    return transcribe.load_model(model_size, compute_type)


@st.cache_resource(show_spinner=False)
def get_diarizer(hf_token: str):
    return diarize.load_pipeline(hf_token)


def speaker_color(speaker: str, speakers: list) -> str:
    try:
        return SPEAKER_COLORS[speakers.index(speaker) % len(SPEAKER_COLORS)]
    except ValueError:
        return '#94a3b8'


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header('Configuration')

    gemini_key = st.text_input(
        'Gemini API key',
        value=os.getenv('GEMINI_API_KEY', ''),
        type='password',
        help='Free key from Google AI Studio. Read from .env if set.',
    )
    hf_token = st.text_input(
        'Hugging Face token',
        value=os.getenv('HF_TOKEN', ''),
        type='password',
        help='Needed for pyannote diarization. You must also accept the terms for '
             'pyannote/segmentation-3.0 and pyannote/speaker-diarization-3.1.',
    )

    st.divider()
    model_size = st.selectbox(
        'Whisper model', ['tiny.en', 'base.en', 'small.en', 'medium.en'],
        index=1,
        help='Larger is more accurate and slower. base.en is a good CPU default.',
    )
    compute_type = st.selectbox('Compute type', ['int8', 'int8_float32', 'float32'], index=0)

    st.divider()
    run_analysis = st.checkbox('Run Gemini analysis', value=True,
                               help='Uncheck to only transcribe and diarize.')

    st.caption('Models are cached after first load. The first run downloads '
               'them and will be slow.')


# ---------------------------------------------------------------- input

st.title('🎙️ GD Analyzer')
st.caption('Upload a group discussion, get speaker-attributed transcripts and HR reports.')

col_left, col_right = st.columns([2, 1])

with col_left:
    topic = st.text_input('Discussion topic', value='Effects of Social Media on Youth')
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
    mode = ('Single recording → diarization' if len(uploaded) == 1
            else f'{len(uploaded)} files → one speaker per file')
    st.info(f'**Mode:** {mode}')

start = st.button('Analyze', type='primary', disabled=not uploaded, use_container_width=True)


# ---------------------------------------------------------------- run

if start:
    needs_diarization = len(uploaded) == 1

    if needs_diarization and not hf_token:
        st.error('A single group recording needs diarization, which requires a '
                 'Hugging Face token. Add one in the sidebar, or upload one file '
                 'per speaker instead.')
        st.stop()
    if run_analysis and not gemini_key:
        st.error('Add a Gemini API key in the sidebar, or uncheck "Run Gemini analysis".')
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
        st.exception(e)
        st.stop()
    finally:
        progress.empty()


# ---------------------------------------------------------------- results

result = st.session_state.get('result')

if result:
    speakers = result['speakers']
    quality = result['attribution_quality']

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Speakers', len(speakers))
    m2.metric('Duration', f"{result['duration_sec']:.0f}s")
    m3.metric('Words', quality['total_words'])
    m4.metric('Unattributed', f"{quality['unattributed_words']}",
              help='Words whose timing matched no speaker turn. A high number '
                   'means ASR and diarization disagree.')

    tab_overview, tab_transcript, tab_speakers, tab_downloads = st.tabs(
        ['Overview', 'Transcript', 'Speakers', 'Downloads'])

    # ---- overview
    with tab_overview:
        times = result['speaking_times']
        st.subheader('Speaking time')
        st.bar_chart(pd.DataFrame(
            {'seconds': [times.get(s, 0.0) for s in speakers]}, index=speakers))

        st.subheader('Speaker timeline')
        timeline = pd.DataFrame([
            {'Speaker': t['speaker'], 'Start': t['start'], 'End': t['end']}
            for t in result['turns']
        ])
        if not timeline.empty:
            import altair as alt
            chart = alt.Chart(timeline).mark_bar(height=18).encode(
                x=alt.X('Start:Q', title='Seconds'),
                x2='End:Q',
                y=alt.Y('Speaker:N', title=None, sort=speakers),
                color=alt.Color('Speaker:N',
                                scale=alt.Scale(domain=speakers,
                                                range=SPEAKER_COLORS[:len(speakers)]),
                                legend=None),
                tooltip=['Speaker', 'Start', 'End'],
            ).properties(height=max(120, 34 * len(speakers)))
            st.altair_chart(chart, use_container_width=True)

        analysis = result.get('analysis')
        if analysis:
            group = analysis['group']
            st.subheader('Group analysis')
            g1, g2 = st.columns(2)
            g1.metric('Collaboration score', f"{group.get('collaboration_score', '—')}/10")
            g2.metric('Most active', group.get('most_active', '—'))
            st.write(f"**Discussion flow:** {group.get('discussion_flow', '—')}")
            st.write(group.get('summary', ''))

            c1, c2 = st.columns(2)
            with c1:
                st.write('**Key themes**')
                for t in group.get('key_themes', []):
                    st.write(f'- {t}')
                st.write('**Leadership**')
                for lead in group.get('leadership', []):
                    st.write(f"- **{lead.get('speaker')}**: "
                             f"{', '.join(lead.get('evidence', []))}")
            with c2:
                st.write('**HR recommendations**')
                for r in group.get('hr_recommendations', []):
                    st.write(f'- {r}')
                st.write('**Conflicts**')
                for c in group.get('conflicts', []) or ['None identified']:
                    st.write(f'- {c}')

            st.subheader('Scores by speaker')
            st.bar_chart(pd.DataFrame(
                [[a.get('scores', {}).get(k, 0) for k in SCORE_KEYS]
                 for a in analysis['individuals']],
                index=[a['speaker'] for a in analysis['individuals']],
                columns=SCORE_KEYS,
            ))

    # ---- transcript
    with tab_transcript:
        st.caption('Colour-coded by speaker. Scan this to judge attribution quality.')
        pick = st.multiselect('Filter speakers', speakers, default=speakers)
        for u in result['utterances']:
            if u['speaker'] not in pick:
                continue
            color = speaker_color(u['speaker'], speakers)
            st.markdown(
                f"<div style='border-left:4px solid {color};padding:2px 0 2px 10px;"
                f"margin-bottom:8px'>"
                f"<span style='color:{color};font-weight:600'>{u['speaker']}</span>"
                f"<span style='color:#94a3b8;font-size:0.8em'> "
                f"[{u['start']:.1f}s – {u['end']:.1f}s]</span><br/>{u['text']}</div>",
                unsafe_allow_html=True,
            )

    # ---- speakers
    with tab_speakers:
        analysis = result.get('analysis')
        if not analysis:
            st.info('Gemini analysis was not run.')
        else:
            for a in analysis['individuals']:
                with st.expander(
                        f"{a['speaker']} — {a.get('speaking_time_sec', 0):.0f}s spoken",
                        expanded=False):
                    cols = st.columns(6)
                    for col, key in zip(cols, SCORE_KEYS):
                        col.metric(key.replace('_', ' ').title(),
                                   f"{a.get('scores', {}).get(key, 0)}/10")
                    st.write(a.get('summary', ''))

                    c1, c2 = st.columns(2)
                    with c1:
                        st.write('**Strengths**')
                        for s in a.get('strengths', []) or ['—']:
                            st.write(f'- {s}')
                        st.write('**Ideas proposed**')
                        for i in a.get('ideas_proposed', []) or ['—']:
                            st.write(f'- {i}')
                    with c2:
                        st.write('**Improvements**')
                        for i in a.get('improvements', []) or ['—']:
                            st.write(f'- {i}')
                        st.write('**Action items**')
                        for i in a.get('action_items', []) or ['—']:
                            st.write(f'- {i}')
                    st.info(f"**HR recommendation:** {a.get('hr_recommendation', '—')}")

    # ---- downloads
    with tab_downloads:
        reports = result.get('reports') or {}
        if not reports:
            st.info('Reports are generated only when Gemini analysis runs.')
        else:
            st.download_button('📄 Group report (PDF)', reports['group'],
                               file_name='group_report.pdf', mime='application/pdf')
            st.download_button('📝 Transcript (PDF)', reports['transcript'],
                               file_name='transcript.pdf', mime='application/pdf')
            st.write('**Individual reports**')
            for speaker, pdf_bytes in reports.get('individual', {}).items():
                st.download_button(
                    f'📄 {speaker}', pdf_bytes,
                    file_name=f"report_{speaker.replace(' ', '_')}.pdf",
                    mime='application/pdf', key=f'dl_{speaker}',
                )
