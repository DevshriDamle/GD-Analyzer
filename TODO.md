# GD Analyzer — status

## Done
- ✅ Migrated off React + FastAPI onto Streamlit (`streamlit-migration` branch).
- ✅ Word-level speaker attribution (pyannote 3.1 → faster-whisper → per-word overlap).
- ✅ Verified end to end on a 4-speaker GD: 972 words, 0 unattributed.
- ✅ Legacy `backend/` and `frontend/` removed (still on `main` and in git history).
- ✅ UI redesign: validated colour palette, themed light + dark, rebuilt charts.
- ✅ Bring-your-own-key mode — a hosted instance can never use the owner's keys.
- ✅ One-command launcher (`run.cmd` / `run.sh`) for clone-and-run use.

## Next
1. Rotate the HF token — it was pasted in plaintext chat.
2. Delete the old Gemini key in AI Studio — it is public in git history on `origin/main`.
3. Optional: hand-labeled clip for a measurable DER rather than a coherence argument.

## Decided against
- **Hugging Face Spaces.** Streamlit was deprecated as an SDK on 2025-04-30, and
  Gradio/Docker Spaces now need PRO ($9/mo). The free path is ZeroGPU, which is
  Gradio-only and would mean discarding the Streamlit UI.
- **Streamlit Community Cloud** — ~1 GB ceiling cannot hold torch + whisper + pyannote.
- Shipping as a local app instead: needs ~2-3 GB RAM and minutes of CPU per
  recording, which free tiers exclude, and users bring their own keys anyway.

## Deferred
- ECAPA speaker enrollment for real names (blind `Speaker 1..N` for now).
