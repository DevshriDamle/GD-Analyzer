"""Headless render checks for the results view.

Runs the real app through Streamlit's AppTest harness with a synthetic
result in session_state, so every branch of the presentation layer is
executed without needing audio, models, or API keys.

Run:  .venv/Scripts/python.exe tests/test_render.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
APP = os.path.join(ROOT, 'app.py')  # AppTest resolves relative paths
                                    # against THIS file, not the cwd.
import warnings, logging
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
from streamlit.testing.v1 import AppTest

KS = ['relevance','contribution','clarity','teamwork','leadership','domain_depth']
SP = ['Speaker 1','Speaker 2','Speaker 3','Speaker 4']

utts, turns, t = [], [], 0.0
for i in range(24):
    s = SP[i % 4]
    utts.append({'speaker': s, 'start': t, 'end': t+6.5,
                 'text': f'Utterance {i} from {s} with <angle> & "quote" characters.'})
    turns.append({'speaker': s, 'start': t, 'end': t+6.5})
    t += 7.0

result = {
    'topic': 'Will AI replace humans?',
    'duration_sec': t,
    'turns': turns,
    'utterances': utts,
    'by_speaker': {s: {} for s in SP},
    'speaking_times': {'Speaker 1':129.9,'Speaker 2':100.2,'Speaker 3':38.9,'Speaker 4':73.4},
    'speakers': SP,
    'asr_meta': {},
    'attribution_quality': {'total_words': 972, 'unattributed_words': 0},
    'analysis': {
        'group': {
            'collaboration_score': 8,
            'most_active': 'Speaker 1',
            'discussion_flow': 'Balanced, with two clear pivots.',
            'summary': 'The group debated automation and reskilling.',
            'key_themes': ['Automation', 'Reskilling', 'Ethics'],
            'leadership': [{'speaker': 'Speaker 1', 'evidence': ['opened the frame', 'summarised']}],
            'hr_recommendations': ['Coach Speaker 3 on airtime'],
            'conflicts': [],
        },
        'individuals': [
            {'speaker': s, 'speaking_time_sec': 100 - i*20,
             'scores': {k: (i*2 + j) % 11 for j, k in enumerate(KS)},
             'summary': f'{s} argued consistently.',
             'strengths': ['Clear structure'], 'improvements': ['More evidence'],
             'ideas_proposed': ['Reskilling fund'], 'action_items': ['Prepare data'],
             'hr_recommendation': 'Consider for team lead.'}
            for i, s in enumerate(SP)
        ],
    },
    'reports': {'group': b'%PDF-1.4 group', 'transcript': b'%PDF-1.4 tr',
                'individual': {s: b'%PDF-1.4 x' for s in SP}},
}

def run(label, res, **state):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state['result'] = res
    at.run()
    if at.exception:
        print(f'  {label}: EXCEPTION')
        for e in at.exception:
            print('   ', e.value if hasattr(e,'value') else e)
        return False
    print(f'  {label}: OK  (tabs={len(at.tabs)}, markdown={len(at.markdown)}, '
          f'errors={len(at.error)})')
    return True

ok = True
print('render checks:')
ok &= run('full result', result)

no_analysis = {**result, 'analysis': None, 'reports': {}}
ok &= run('analysis disabled', no_analysis)

one = {**result, 'speakers': ['Speaker 1'],
       'speaking_times': {'Speaker 1': 129.9},
       'turns': [x for x in turns if x['speaker']=='Speaker 1'],
       'utterances': [u for u in utts if u['speaker']=='Speaker 1'],
       'analysis': {'group': result['analysis']['group'],
                    'individuals': result['analysis']['individuals'][:1]}}
ok &= run('single speaker', one)

empty = {**result, 'turns': [], 'utterances': [],
         'attribution_quality': {'total_words': 0, 'unattributed_words': 0}}
ok &= run('no turns / zero words', empty)

degraded = {**result, 'attribution_quality': {'total_words': 972, 'unattributed_words': 61}}
ok &= run('degraded attribution (bad tone)', degraded)

print('ALL PASS' if ok else 'FAILURES ABOVE')
raise SystemExit(0 if ok else 1)
