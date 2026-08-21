"""End-to-end orchestration, free of any web framework.

This is the old /process endpoint body, minus FastAPI. Models are passed in
rather than loaded here so the UI layer can cache them across reruns.
"""

import os
import tempfile
from typing import Any, Callable, Dict, List, Optional

from . import analysis as analysis_mod
from . import attribute, audio, diarize, report, transcribe

ProgressCb = Optional[Callable[[float, str], None]]


def _report(cb: ProgressCb, fraction: float, message: str) -> None:
    if cb:
        cb(max(0.0, min(1.0, fraction)), message)


def _turns_from_words(words: List[Dict[str, Any]], speaker: str,
                      max_gap: float = 0.5) -> List[Dict[str, Any]]:
    """Derive speech turns from word timings (used for one-file-per-speaker input)."""
    turns: List[Dict[str, Any]] = []
    for w in words:
        start, end = float(w['start']), float(w['end'])
        if turns and start - turns[-1]['end'] <= max_gap:
            turns[-1]['end'] = max(turns[-1]['end'], end)
        else:
            turns.append({'speaker': speaker, 'start': start, 'end': end})
    return turns


def run_pipeline(
    audio_paths: List[str],
    topic: str,
    whisper_model,
    diar_pipeline=None,
    num_speakers: Optional[int] = None,
    work_dir: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    run_analysis: bool = True,
    build_reports: bool = True,
    progress_cb: ProgressCb = None,
) -> Dict[str, Any]:
    """Normalise -> diarize -> transcribe -> attribute -> analyse -> report.

    One input file is treated as a group recording and diarized. Multiple files
    are treated as one recording per speaker, which needs no diarization.
    """
    if not audio_paths:
        raise ValueError('No audio files supplied.')

    work_dir = work_dir or tempfile.mkdtemp(prefix='gd_')

    _report(progress_cb, 0.02, 'Normalising audio…')
    normalised = [audio.ensure_mono16k_wav(p, out_dir=work_dir) for p in audio_paths]
    total_duration = sum(audio.duration_sec(p) for p in normalised)

    words: List[Dict[str, Any]] = []
    turns: List[Dict[str, Any]] = []
    utterances: List[Dict[str, Any]] = []
    asr_meta: Dict[str, Any] = {}

    if len(normalised) == 1:
        path = normalised[0]

        if diar_pipeline is None:
            raise ValueError(
                'A single group recording needs the diarization pipeline. '
                'Set HF_TOKEN, or upload one file per speaker instead.'
            )

        _report(progress_cb, 0.08, 'Identifying speakers…')
        turns = diarize.diarize(diar_pipeline, path, num_speakers=num_speakers)
        if not turns:
            raise ValueError('Diarization found no speech in the recording.')

        _report(progress_cb, 0.45, 'Transcribing…')
        words, asr_meta = transcribe.transcribe_words(
            whisper_model, path,
            progress_cb=lambda f: _report(progress_cb, 0.45 + 0.35 * f, 'Transcribing…'),
        )
    else:
        # One file per speaker: the file *is* the attribution, so each track is
        # merged on its own. The tracks share a timeline and overlap freely, so
        # re-deriving speakers from timing here would be actively wrong.
        for idx, path in enumerate(normalised, start=1):
            speaker = f'Speaker {idx}'
            _report(progress_cb, 0.05 + 0.75 * (idx - 1) / len(normalised),
                    f'Transcribing {speaker}…')
            file_words, meta = transcribe.transcribe_words(whisper_model, path)
            labelled = [{**w, 'speaker': speaker} for w in file_words]

            words.extend(labelled)
            turns.extend(_turns_from_words(file_words, speaker))
            utterances.extend(attribute.merge_into_utterances(labelled))
            asr_meta = {
                'language': meta.get('language'),
                'duration': asr_meta.get('duration', 0.0) + meta.get('duration', 0.0),
                'word_count': asr_meta.get('word_count', 0) + meta.get('word_count', 0),
            }
        words.sort(key=lambda w: w['start'])

    _report(progress_cb, 0.82, 'Attributing speech to speakers…')
    if len(normalised) == 1:
        attributed = attribute.attribute(words, turns)
    else:
        attributed = attribute.summarise(utterances, turns, 0, len(words))

    result: Dict[str, Any] = {
        'topic': topic,
        'duration_sec': total_duration,
        'turns': turns,
        'utterances': attributed['utterances'],
        'by_speaker': attributed['by_speaker'],
        'speaking_times': attributed['speaking_times'],
        'speakers': [e['speaker'] for e in attributed['by_speaker']],
        'asr_meta': asr_meta,
        'attribution_quality': {
            'total_words': attributed['total_word_count'],
            'unattributed_words': attributed['unknown_word_count'],
        },
        'analysis': None,
        'reports': {},
    }

    if not attributed['by_speaker']:
        raise ValueError('No speech could be attributed to any speaker.')

    if run_analysis:
        _report(progress_cb, 0.86, 'Analysing discussion…')
        result['analysis'] = analysis_mod.analyze_discussion(
            topic,
            attributed['by_speaker'],
            attributed['speaking_times'],
            api_key=gemini_api_key,
        )

    if build_reports and result['analysis']:
        _report(progress_cb, 0.95, 'Building reports…')
        individuals = result['analysis']['individuals']
        result['reports'] = {
            'individual': {a['speaker']: report.individual_pdf(a) for a in individuals},
            'group': report.group_pdf(result['analysis']['group'], individuals),
            'transcript': report.transcript_pdf(topic, attributed['utterances']),
        }

    _report(progress_cb, 1.0, 'Done')
    return result
