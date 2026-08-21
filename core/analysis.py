"""Gemini analysis of the attributed transcript.

Two changes from the old backend/analysis.py:

* One batched request covers every speaker plus the group summary. The previous
  code issued N+1 requests separated by a hard 15 s sleep, so six speakers spent
  well over a minute asleep before any result appeared.
* Gemini is asked for JSON directly (response_mime_type) instead of having JSON
  scraped out of prose with a regex.

Speaking time is measured from the diarization timeline and injected afterwards
rather than asked of the model, which used to invent it.
"""

import json
import os
import random
import time
from typing import Any, Dict, List, Optional

import requests

DEFAULT_MODEL = 'gemini-2.5-flash-lite'
DEFAULT_URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'

MAX_RETRIES = 4
BASE_BACKOFF = 4.0
MAX_BACKOFF = 60.0


class AnalysisError(RuntimeError):
    pass


def _env(name: str, default: str) -> str:
    """os.getenv returns '' for a present-but-empty key; treat that as unset."""
    value = (os.getenv(name) or '').strip()
    return value or default


INDIVIDUAL_SCHEMA = {
    'speaker': 'string (must match the given speaker label exactly)',
    'scores': {
        'relevance': 'number 0-10',
        'contribution': 'number 0-10',
        'clarity': 'number 0-10',
        'teamwork': 'number 0-10',
        'leadership': 'number 0-10',
        'domain_depth': 'number 0-10',
    },
    'ideas_proposed': ['string'],
    'examples_evidence': ['string'],
    'strengths': ['string'],
    'improvements': ['string'],
    'action_items': ['string'],
    'hr_recommendation': 'string',
    'summary': '2-3 sentences',
}

GROUP_SCHEMA = {
    'key_themes': ['string'],
    'discussion_flow': 'short string',
    'leadership': [{'speaker': 'label', 'evidence': ['string']}],
    'subject_matter_experts': [{'speaker': 'label', 'area': 'string', 'evidence': ['string']}],
    'most_active': 'speaker label',
    'collaboration_score': 'number 0-10',
    'conflicts': ['string'],
    'actionable_feedback': ['string'],
    'hr_recommendations': ['string'],
    'summary': '2-3 sentences',
}


def build_prompt(topic: str,
                 by_speaker: List[Dict[str, Any]],
                 speaking_times: Dict[str, float]) -> str:
    blocks = []
    for entry in by_speaker:
        speaker = entry['speaker']
        secs = speaking_times.get(speaker, 0.0)
        lines = '\n'.join(
            f"  [{s.get('start', 0.0):.1f}-{s.get('end', 0.0):.1f}s] {s.get('text', '')}"
            for s in entry['transcript']
        )
        blocks.append(f'{speaker} (speaking time {secs:.1f}s):\n{lines}')
    transcript = '\n\n'.join(blocks)

    labels = [e['speaker'] for e in by_speaker]
    schema = {'individuals': [INDIVIDUAL_SCHEMA], 'group': GROUP_SCHEMA}

    return (
        'You are an expert HR evaluator assessing a Group Discussion for recruitment.\n'
        f'Topic: {topic}\n'
        f'Participants: {", ".join(labels)}\n\n'
        f'Speaker-attributed transcript with timestamps:\n{transcript}\n\n'
        'Evaluate each participant on relevance, contribution quality, communication '
        'clarity, teamwork, leadership and domain depth. Then evaluate the discussion '
        'as a whole: themes, how it flowed, who led, who showed expertise, points of '
        'conflict, and overall collaboration.\n\n'
        f'Return one object per participant in "individuals", covering exactly these '
        f'labels and no others: {", ".join(labels)}.\n'
        'Base every judgement only on what the transcript supports. Where a '
        'participant said little, say so plainly rather than inflating scores.\n\n'
        f'Respond with JSON matching this schema: {json.dumps(schema)}'
    )


def _call_gemini(prompt: str, api_key: str, model: str, url_template: str) -> Dict[str, Any]:
    url = url_template.format(model=model)
    payload = {
        'contents': [{'parts': [{'text': prompt}]}],
        'generationConfig': {
            'response_mime_type': 'application/json',
            'temperature': 0.3,
            'maxOutputTokens': 8192,
        },
    }

    last_detail = 'no attempts made'
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(
                url,
                headers={'Content-Type': 'application/json'},
                params={'key': api_key},
                json=payload,
                timeout=120,
            )
        except requests.exceptions.RequestException as e:
            last_detail = f'request failed: {e}'
        else:
            if r.status_code == 200:
                body = r.json()
                try:
                    text = body['candidates'][0]['content']['parts'][0]['text']
                except (KeyError, IndexError):
                    raise AnalysisError(f'Unexpected Gemini response shape: {str(body)[:300]}')
                try:
                    return json.loads(text)
                except json.JSONDecodeError as e:
                    raise AnalysisError(f'Gemini returned invalid JSON: {e}. Text: {text[:300]}')

            if r.status_code == 429 or r.status_code >= 500:
                last_detail = f'HTTP {r.status_code}: {r.text[:200]}'
            else:
                raise AnalysisError(f'Gemini call failed with HTTP {r.status_code}: {r.text[:300]}')

        if attempt < MAX_RETRIES - 1:
            backoff = min(BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 1), MAX_BACKOFF)
            time.sleep(backoff)

    raise AnalysisError(f'Gemini call failed after {MAX_RETRIES} attempts. Last error: {last_detail}')


def analyze_discussion(topic: str,
                       by_speaker: List[Dict[str, Any]],
                       speaking_times: Dict[str, float],
                       api_key: Optional[str] = None,
                       model: Optional[str] = None) -> Dict[str, Any]:
    """Analyse every speaker and the group in a single request.

    Returns {'individuals': [...], 'group': {...}} with topic and measured
    speaking time filled in locally.
    """
    key = (api_key or os.getenv('GEMINI_API_KEY') or '').strip()
    if not key:
        raise AnalysisError('GEMINI_API_KEY is not set. Add it to .env or the app sidebar.')
    if not by_speaker:
        raise AnalysisError('No attributed speech to analyse.')

    resolved_model = model or _env('GEMINI_MODEL', DEFAULT_MODEL)
    url_template = _env('GEMINI_URL', DEFAULT_URL)

    prompt = build_prompt(topic, by_speaker, speaking_times)
    result = _call_gemini(prompt, key, resolved_model, url_template)

    individuals = result.get('individuals') or []
    group = result.get('group') or {}

    # Backfill anything the model omitted, and overwrite timings with measured values.
    by_label = {i.get('speaker'): i for i in individuals if isinstance(i, dict)}
    completed: List[Dict[str, Any]] = []
    for entry in by_speaker:
        label = entry['speaker']
        analysis = by_label.get(label) or {
            'speaker': label,
            'scores': {k: 0 for k in INDIVIDUAL_SCHEMA['scores']},
            'ideas_proposed': [],
            'examples_evidence': [],
            'strengths': [],
            'improvements': [],
            'action_items': [],
            'hr_recommendation': f'No analysis returned for {label}. Manual review recommended.',
            'summary': f'The model did not return an assessment for {label}.',
        }
        analysis['topic'] = topic
        analysis['speaker'] = label
        analysis['speaking_time_sec'] = round(speaking_times.get(label, 0.0), 1)
        completed.append(analysis)

    group['topic'] = topic
    group.setdefault('participation_summary', [
        {
            'speaker': e['speaker'],
            'speaking_time_sec': round(speaking_times.get(e['speaker'], 0.0), 1),
            'ideas': [],
        }
        for e in by_speaker
    ])

    return {'individuals': completed, 'group': group}
