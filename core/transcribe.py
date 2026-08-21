"""ASR via faster-whisper, returning word-level timestamps.

Word timestamps are the point of this module. The previous Vosk path produced
multi-sentence blocks whose boundaries ignored speaker changes, so attribution
could never be better than the block. Whisper also transcribes noticeably better
than vosk-model-small-en-us.
"""

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_MODEL = os.getenv('WHISPER_MODEL', 'base.en')
DEFAULT_COMPUTE = os.getenv('WHISPER_COMPUTE_TYPE', 'int8')


def load_model(model_size: str = DEFAULT_MODEL, compute_type: str = DEFAULT_COMPUTE):
    """Load a CPU faster-whisper model. Callers should cache this."""
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device='cpu', compute_type=compute_type)


def transcribe_words(
    model,
    audio_path: str,
    language: Optional[str] = 'en',
    vad_filter: bool = True,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Transcribe to a flat word list.

    Returns (words, info) where each word is {'word', 'start', 'end'} and info
    carries duration/language for display.
    """
    segments, info = model.transcribe(
        audio_path,
        language=language,
        word_timestamps=True,
        vad_filter=vad_filter,
        beam_size=5,
    )

    total = float(getattr(info, 'duration', 0.0)) or 0.0
    words: List[Dict[str, Any]] = []

    # `segments` is a generator; transcription only happens as it is consumed.
    for seg in segments:
        for w in (seg.words or []):
            text = (w.word or '').strip()
            if not text:
                continue
            words.append({
                'word': text,
                'start': float(w.start),
                'end': float(w.end),
            })
        if progress_cb and total > 0:
            progress_cb(min(1.0, float(seg.end) / total))

    if progress_cb:
        progress_cb(1.0)

    meta = {
        'language': getattr(info, 'language', language),
        'duration': total,
        'word_count': len(words),
    }
    return words, meta
