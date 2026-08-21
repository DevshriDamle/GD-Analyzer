"""Speaker diarization via pyannote.audio 3.1.

Replaces the previous MFCC-mean + AgglomerativeClustering approach, which
clustered phonetic content rather than speaker identity (and in practice never
ran at all: its WebRTC VAD loop raised on the final partial frame of nearly
every file, and the caller silently fell back to a single speaker).

Labels come back as "Speaker 1..N" ordered by first appearance. The returned
turn list is deliberately identity-agnostic so enrollment-based naming can be
layered on later without changing anything downstream.
"""

import os
from typing import Any, Dict, List, Optional

PIPELINE_NAME = os.getenv('PYANNOTE_PIPELINE', 'pyannote/speaker-diarization-3.1')

# Every gated repo the pipeline touches. pyannote.audio 4.x builds the 3.1
# pipeline with newer machinery that also pulls PLDA weights from
# speaker-diarization-community-1, so accepting only the first two still 403s.
GATED_REPOS = (
    'https://huggingface.co/pyannote/segmentation-3.0',
    'https://huggingface.co/pyannote/speaker-diarization-3.1',
    'https://huggingface.co/pyannote/speaker-diarization-community-1',
)


class DiarizationAuthError(RuntimeError):
    """Raised when the gated pyannote model cannot be fetched."""


def load_pipeline(hf_token: Optional[str] = None):
    """Load the diarization pipeline onto CPU. Callers should cache this.

    The models are gated: the token holder must have accepted the terms on every
    repo in GATED_REPOS.
    """
    import torch
    from pyannote.audio import Pipeline

    repo_list = '\n  '.join(GATED_REPOS)

    token = hf_token or os.getenv('HF_TOKEN') or os.getenv('HUGGINGFACE_TOKEN')
    if not token:
        raise DiarizationAuthError(
            'HF_TOKEN is not set. Create a read token at '
            'https://huggingface.co/settings/tokens, then accept the terms on '
            f'each of these pages with that same account:\n  {repo_list}'
        )

    # pyannote.audio 4.x takes `token`; 3.x called it `use_auth_token`. Probe by
    # calling rather than by inspecting the signature: importing speechbrain
    # installs lazy modules whose __getattr__ raises for optional extras, so any
    # inspect call that walks sys.modules can blow up unpredictably.
    try:
        try:
            pipeline = Pipeline.from_pretrained(PIPELINE_NAME, token=token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(PIPELINE_NAME, use_auth_token=token)
    except Exception as e:
        # Only call it an auth problem when it actually looks like one. Blanket
        # wrapping sends people hunting for a token fault when the real cause is
        # an unrelated import or runtime error.
        text = str(e).lower()
        if any(marker in text for marker in ('401', '403', 'gated', 'unauthorized',
                                             'authorized list', 'token')):
            raise DiarizationAuthError(
                f'Could not load {PIPELINE_NAME}.\n\n{e}\n\n'
                'A 401 means the token is wrong (or, if fine-grained, lacks '
                '"Read access to public gated repos"). A 403 means the token is fine '
                'but that specific repo has not been accepted. Terms are needed on '
                f'all of:\n  {repo_list}'
            ) from e
        raise RuntimeError(
            f'Could not load {PIPELINE_NAME}, and it does not look like an '
            f'authentication problem:\n\n{e}'
        ) from e

    if pipeline is None:
        raise DiarizationAuthError(
            f'{PIPELINE_NAME} returned no pipeline. The token is likely valid but the '
            'gated model terms have not been accepted for this account.'
        )

    return pipeline.to(torch.device('cpu'))


def _relabel_by_first_appearance(raw_turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Map pyannote's SPEAKER_xx labels to Speaker 1..N in order of first speech."""
    order: Dict[str, str] = {}
    for t in sorted(raw_turns, key=lambda x: x['start']):
        if t['speaker'] not in order:
            order[t['speaker']] = f'Speaker {len(order) + 1}'
    return [{**t, 'speaker': order[t['speaker']]} for t in raw_turns]


# Turns below this are diarization artifacts - too short to hold a word, but long
# enough to steal one from the speaker actually talking. Observed in practice as
# 0.02 s blips inside another speaker's stretch.
MIN_TURN_SEC = 0.2


def _drop_slivers(turns: List[Dict[str, Any]],
                  min_duration: float = MIN_TURN_SEC) -> List[Dict[str, Any]]:
    return [t for t in turns if (t['end'] - t['start']) >= min_duration]


def _merge_adjacent(turns: List[Dict[str, Any]], max_gap: float = 0.4) -> List[Dict[str, Any]]:
    """Join consecutive turns from the same speaker split by a negligible gap."""
    merged: List[Dict[str, Any]] = []
    for t in sorted(turns, key=lambda x: x['start']):
        if merged and merged[-1]['speaker'] == t['speaker'] and t['start'] - merged[-1]['end'] <= max_gap:
            merged[-1]['end'] = max(merged[-1]['end'], t['end'])
        else:
            merged.append(dict(t))
    return merged


def _load_waveform(audio_path: str):
    """Decode to a (channel, time) float32 tensor with soundfile.

    Handing pyannote an in-memory waveform avoids torchcodec, which needs FFmpeg
    *shared libraries* — absent from static ffmpeg builds (the usual Windows
    case) and an extra apt package on Linux. Everything reaching this point has
    already been normalised to mono 16 kHz WAV by core.audio, so soundfile is
    sufficient and we skip a redundant second decode.
    """
    import numpy as np
    import soundfile as sf
    import torch

    data, sample_rate = sf.read(audio_path, dtype='float32', always_2d=True)
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    return {'waveform': waveform, 'sample_rate': int(sample_rate)}


def diarize(
    pipeline,
    audio_path: str,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return [{'speaker', 'start', 'end'}] ordered by start time.

    Passing an exact `num_speakers` when it is known measurably improves accuracy
    over letting the pipeline estimate it.
    """
    kwargs: Dict[str, Any] = {}
    if num_speakers:
        kwargs['num_speakers'] = int(num_speakers)
    else:
        if min_speakers:
            kwargs['min_speakers'] = int(min_speakers)
        if max_speakers:
            kwargs['max_speakers'] = int(max_speakers)

    try:
        source = _load_waveform(audio_path)
    except Exception:
        # Unusual container soundfile cannot read: let pyannote decode it.
        source = audio_path

    output = pipeline(source, **kwargs)

    # pyannote 3.x returns an Annotation; 4.x wraps it in a DiarizeOutput whose
    # `speaker_diarization` field keeps overlapped speech (an instant may belong
    # to more than one speaker), which is what we want for honest speaking times.
    annotation = getattr(output, 'speaker_diarization', output)

    raw = [
        {'speaker': speaker, 'start': float(turn.start), 'end': float(turn.end)}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    if not raw:
        return []

    # Drop slivers before relabelling: a stray blip from a speaker who never
    # really speaks would otherwise claim a label and inflate the speaker count.
    cleaned = _drop_slivers(raw)
    if not cleaned:
        return []

    return _merge_adjacent(_relabel_by_first_appearance(cleaned))
