---
title: GD Analyzer
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
short_description: Speaker-attributed GD transcripts with per-speaker HR scoring
---

GD Analyzer (Streamlit)
=======================

Upload a group discussion recording; get a speaker-attributed transcript, per-speaker
HR scoring, and downloadable PDF reports.

**Pipeline:** ffmpeg normalise → pyannote 3.1 diarization → faster-whisper ASR
(word timestamps) → word-level speaker attribution → Gemini analysis → ReportLab PDFs.

Why word-level attribution
--------------------------

Each transcribed **word** is assigned to the diarization turn it overlaps most,
and consecutive same-speaker words are then merged back into utterances. The
previous implementation attributed whole ASR segments, which routinely spanned a
speaker change and handed the entire block to one person.
`
Setup
-----

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install -r requirements.txt
cp .env.example .env            # then fill in the two keys
streamlit run app.py
```

Requires `ffmpeg` on PATH.

### Keys

| Variable | Needed for | Where |
|---|---|---|
| `GEMINI_API_KEY` | HR analysis | [Google AI Studio](https://aistudio.google.com/app/apikey) |
| `HF_TOKEN` | Diarization | [HF tokens](https://huggingface.co/settings/tokens) |

`pyannote/speaker-diarization-3.1` is **gated**. Besides the token you must accept
the terms on **three** model pages, not the two usually documented -- pyannote.audio
4.x builds even the 3.1 pipeline with 4.x internals, so it also pulls PLDA weights
from the community-1 repo. A missing acceptance gives 401 (token) or 403 (terms):

- https://huggingface.co/pyannote/segmentation-3.0
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/speaker-diarization-community-1

Both keys can also be pasted into the app sidebar instead of `.env`.

### Whose keys? (`GD_BYOK`)

The app has two credential modes.

| Mode | When | Behaviour |
|---|---|---|
| **Local** | running on your machine | keys are read from `.env` and pre-filled into the sidebar |
| **Bring-your-own-key** | any hosted deployment | nothing is pre-filled; each visitor supplies their own keys |

Bring-your-own-key turns on automatically when `SPACE_ID` or `SPACE_HOST` is
present, which Hugging Face sets for you. Force it either way with `GD_BYOK=1`
or `GD_BYOK=0` — worth running `GD_BYOK=1` locally once to see what visitors get.

In that mode `app.py` **deletes** `GEMINI_API_KEY`, `HF_TOKEN` and friends from
the process environment at startup. That is not belt-and-braces theatre:
`core/diarize.py` and `core/analysis.py` both fall back to `os.getenv` when no
key is passed in, so merely leaving the sidebar blank would still let an
operator key be picked up silently. Removing the variables makes it impossible.
Tracebacks are also collapsed to a one-line message when hosted, since a raw
trace can carry request URLs and argument values.

Input modes
-----------

| Upload | Behaviour |
|---|---|
| **One file** | Treated as a group recording and diarized. Needs `HF_TOKEN`. |
| **Several files** | One recording per speaker; attribution comes from the file itself, no diarization needed. |

Supplying the exact speaker count noticeably improves diarization accuracy.

Layout
------

```
app.py              Streamlit UI (the only entry point)
ui.py               design tokens, CSS, and chart builders
core/
  audio.py          ffmpeg normalisation to mono/16k/PCM16
  diarize.py        pyannote 3.1 → [{speaker, start, end}]
  transcribe.py     faster-whisper → word-level timestamps
  attribute.py      words × turns → utterances (the accuracy-critical step)
  analysis.py       one batched Gemini request
  report.py         Platypus PDFs, returned as bytes
  pipeline.py       orchestration, framework-free
tests/
  test_render.py    headless render check of every results branch
  test_byok.py      credential isolation: operator keys never leak
.streamlit/
  config.toml       light + dark theme tokens and chart palettes
```

Design
------

Chart colours come from a validated categorical palette, and the **slot order is
the colour-vision-deficiency safety mechanism, not decoration** — both light and
dark clear adjacent-pair CVD dE >= 8 and normal-vision dE >= 15. Speakers are
coloured by identity, so filtering one out never repaints the others. Re-run a
palette validator before changing any hex in `ui.py` or `.streamlit/config.toml`,
and never add a 9th slot — fold the tail into "Other" instead.

Light and dark are both defined explicitly; dark is a selected set of steps for
the dark surface, not an automatic inversion. `ui.mode()` reads the active theme
so charts pick the matching set.

Run the checks with:

```bash
.venv/Scripts/python.exe tests/test_render.py   # every results branch renders
.venv/Scripts/python.exe tests/test_byok.py     # operator keys never leak
```

`core/` has no Streamlit import anywhere, so the pipeline is testable and reusable
outside the UI.

Performance
-----------

Measured on a 60 s recording, CPU-only (8-core laptop, models already cached):

| Stage | Time | Throughput |
|---|---|---|
| Diarization (pyannote) | 50.8 s | **1.2× realtime** ← bottleneck |
| ASR (`base.en`, int8) | 5.2 s | 11.4× realtime |
| Gemini analysis + PDFs | ~4 s | one request |
| **End to end** | **59.5 s** | ~1× realtime |

Diarization dominates by an order of magnitude; changing the Whisper model size
barely moves the total. Expect roughly 2–3× these times on a 2 vCPU Space, so a
5-minute discussion lands somewhere around 10–15 minutes there. Keep test
recordings short, and warn users before they upload an hour of audio.

First run additionally downloads ~250 MB of models and takes ~12 s to build the
pipeline. Models are cached via `@st.cache_resource`, so later runs in the same
session skip loading entirely.

Deployment (Hugging Face Spaces, free)
--------------------------------------

1. Create a Space → SDK **Streamlit**, hardware **CPU basic** (2 vCPU / 16 GB).
2. Push this repo.
3. **Do not add `GEMINI_API_KEY` or `HF_TOKEN` as Space secrets.** The Space runs
   in bring-your-own-key mode, so visitors supply their own. Setting them would
   spend your quota on strangers' traffic — and the app deletes them at startup
   anyway, so they would simply not work.
4. `packages.txt` installs ffmpeg; `requirements.txt` pins CPU-only torch.

`.env` is gitignored, so your local keys are not part of what gets pushed.
Verify with `git ls-files | grep env` before the first push — it should list
`.env.example` and nothing else.

Streamlit Community Cloud is **not** viable — its ~1 GB memory ceiling cannot hold
torch + whisper + pyannote.
