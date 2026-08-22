"""Credential-isolation checks.

The deployed app must never use or reveal the operator's own keys. These drive
the real app in both modes and assert on what reaches the widgets.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
APP = os.path.join(ROOT, 'app.py')

import warnings, logging
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
from streamlit.testing.v1 import AppTest

OPERATOR = {'GEMINI_API_KEY': 'AIza-OPERATOR-SECRET-do-not-leak',
            'HF_TOKEN': 'hf_OPERATOR_SECRET_do_not_leak'}
SECRETS = set(OPERATOR.values())

def drive(env):
    saved = {k: os.environ.get(k) for k in
             ('GEMINI_API_KEY','HF_TOKEN','SPACE_ID','GD_BYOK','HUGGINGFACE_TOKEN')}
    try:
        for k in saved:
            os.environ.pop(k, None)
        os.environ.update(env)
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        return at
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

def widget_values(at):
    return [ti.value for ti in at.sidebar.text_input]

def rendered_text(at):
    out = []
    for coll in (at.markdown, at.caption, at.info, at.error, at.warning):
        out += [str(getattr(e, 'value', e)) for e in coll]
    return '\n'.join(out)

fails = []

# --- hosted: operator secrets present in env, must NOT be used or shown ------
at = drive({**OPERATOR, 'SPACE_ID': 'someuser/gd-analyzer'})
vals = widget_values(at)
if any(v for v in vals):
    fails.append(f'hosted: credential fields pre-filled -> {vals!r}')
blob = rendered_text(at) + '\n' + '\n'.join(map(str, vals))
for s in SECRETS:
    if s in blob:
        fails.append(f'hosted: operator secret rendered into the page: {s[:12]}...')
print('hosted  : fields =', vals, '| exception =', bool(at.exception))

# --- explicit GD_BYOK=1 locally ---------------------------------------------
at2 = drive({**OPERATOR, 'GD_BYOK': '1'})
vals2 = widget_values(at2)
if any(v for v in vals2):
    fails.append(f'GD_BYOK=1: credential fields pre-filled -> {vals2!r}')
print('byok=1  : fields =', vals2, '| exception =', bool(at2.exception))

# --- local: convenience pre-fill SHOULD work --------------------------------
at3 = drive(OPERATOR)
vals3 = widget_values(at3)
if not any(v for v in vals3):
    fails.append('local: expected .env pre-fill, got empty fields')
print('local   : prefilled =', [bool(v) for v in vals3],
      '| exception =', bool(at3.exception))

# --- the scrub must defeat core/'s own os.getenv fallback -------------------
def core_fallback_visible(env):
    saved = {k: os.environ.get(k) for k in ('GEMINI_API_KEY','HF_TOKEN','SPACE_ID')}
    try:
        for k in saved: os.environ.pop(k, None)
        os.environ.update(env)
        at = AppTest.from_file(APP, default_timeout=120); at.run()
        # app.py ran; if BYOK it should have emptied these
        return os.environ.get('GEMINI_API_KEY'), os.environ.get('HF_TOKEN')
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None: os.environ[k] = v

g, h = core_fallback_visible({**OPERATOR, 'SPACE_ID': 'u/s'})
if g is not None or h is not None:
    fails.append(f'hosted: env still holds credentials after startup: {g!r}, {h!r}')
print('scrub   : GEMINI_API_KEY =', g, '| HF_TOKEN =', h)

print()
if fails:
    print('FAIL')
    for f in fails: print('  -', f)
    raise SystemExit(1)
print('ALL PASS')
