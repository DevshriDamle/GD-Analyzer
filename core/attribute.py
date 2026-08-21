"""Attach speaker labels to transcript words, then rebuild readable utterances.

This replaces the old segment-level overlap scoring in backend/app.py. Attributing
at word level matters: an ASR segment routinely spans a speaker change, and
assigning the whole block to one speaker was a large source of error.
"""

from typing import Any, Dict, List, Optional

UNKNOWN = 'Unknown'


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _gap(word_mid: float, turn: Dict[str, Any]) -> float:
    if turn['start'] <= word_mid <= turn['end']:
        return 0.0
    return min(abs(word_mid - turn['start']), abs(word_mid - turn['end']))


def assign_words_to_turns(words: List[Dict[str, Any]],
                          turns: List[Dict[str, Any]],
                          max_snap_sec: float = 2.0) -> List[Dict[str, Any]]:
    """Label every word with a speaker.

    A word goes to the turn it overlaps most. Words that overlap nothing (ASR and
    diarization disagree at boundaries) snap to the nearest turn within
    `max_snap_sec`; anything further away is marked UNKNOWN rather than guessed.
    """
    if not words:
        return []
    if not turns:
        return [{**w, 'speaker': UNKNOWN} for w in words]

    ordered = sorted(turns, key=lambda t: t['start'])
    labelled: List[Dict[str, Any]] = []

    for w in words:
        ws = float(w.get('start', 0.0))
        we = max(float(w.get('end', ws)), ws)

        best_turn = None
        best_overlap = 0.0
        for t in ordered:
            ov = _overlap(ws, we, t['start'], t['end'])
            if ov > best_overlap:
                best_overlap = ov
                best_turn = t

        if best_turn is None:
            mid = (ws + we) / 2.0
            nearest = min(ordered, key=lambda t: _gap(mid, t))
            speaker = nearest['speaker'] if _gap(mid, nearest) <= max_snap_sec else UNKNOWN
        else:
            speaker = best_turn['speaker']

        labelled.append({**w, 'speaker': speaker})

    return labelled


def merge_into_utterances(labelled_words: List[Dict[str, Any]],
                          max_gap_sec: float = 1.0) -> List[Dict[str, Any]]:
    """Collapse consecutive same-speaker words into utterances.

    A new utterance starts on a speaker change or a silence longer than
    `max_gap_sec`, so the transcript stays readable instead of one wall of text.
    """
    utterances: List[Dict[str, Any]] = []

    for w in labelled_words:
        text = str(w.get('word', '')).strip()
        if not text:
            continue

        start = float(w.get('start', 0.0))
        end = float(w.get('end', start))
        speaker = w.get('speaker', UNKNOWN)

        current = utterances[-1] if utterances else None
        if (current is not None
                and current['speaker'] == speaker
                and start - current['end'] <= max_gap_sec):
            current['text'] = f"{current['text']} {text}".strip()
            current['end'] = max(current['end'], end)
        else:
            utterances.append({
                'speaker': speaker,
                'start': start,
                'end': end,
                'text': text,
            })

    return utterances


def group_by_speaker(utterances: List[Dict[str, Any]],
                     include_unknown: bool = False) -> List[Dict[str, Any]]:
    """Reshape to [{'speaker', 'transcript': [{'start','end','text'}]}].

    This is the shape the analysis prompts already expect, so the Gemini layer
    carries over unchanged.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for u in utterances:
        if u['speaker'] == UNKNOWN and not include_unknown:
            continue
        grouped.setdefault(u['speaker'], []).append({
            'start': u['start'],
            'end': u['end'],
            'text': u['text'],
        })

    return [
        {'speaker': speaker, 'transcript': sorted(segs, key=lambda s: s['start'])}
        for speaker, segs in sorted(grouped.items())
    ]


def speaking_times(turns: List[Dict[str, Any]]) -> Dict[str, float]:
    """Speaking time per speaker, measured from the diarization timeline.

    Derived from audio rather than asked of the LLM, which used to invent it.
    """
    totals: Dict[str, float] = {}
    for t in turns:
        totals[t['speaker']] = totals.get(t['speaker'], 0.0) + (t['end'] - t['start'])
    return totals


def summarise(utterances: List[Dict[str, Any]],
              turns: List[Dict[str, Any]],
              unknown_word_count: int = 0,
              total_word_count: int = 0) -> Dict[str, Any]:
    """Assemble the standard result payload from already-built utterances."""
    return {
        'utterances': sorted(utterances, key=lambda u: u['start']),
        'by_speaker': group_by_speaker(utterances),
        'speaking_times': speaking_times(turns),
        'unknown_word_count': unknown_word_count,
        'total_word_count': total_word_count,
    }


def attribute(words: List[Dict[str, Any]],
              turns: List[Dict[str, Any]],
              max_gap_sec: float = 1.0) -> Dict[str, Any]:
    """Full attribution pass: words + turns -> utterances, per-speaker view, timings.

    For diarized single-file input only. When words already carry a trustworthy
    speaker label (one recording per speaker), merge each track separately with
    `merge_into_utterances` and combine via `summarise` instead — running the
    overlap assignment there would throw the known labels away and, because
    per-speaker tracks share one timeline, collapse everyone into whoever was
    matched first.
    """
    labelled = assign_words_to_turns(words, turns)
    utterances = merge_into_utterances(labelled, max_gap_sec=max_gap_sec)
    return summarise(
        utterances,
        turns,
        unknown_word_count=sum(1 for w in labelled if w['speaker'] == UNKNOWN),
        total_word_count=len(labelled),
    )
