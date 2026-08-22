# GD Analyzer — status

## Done
- ✅ Migrated off React + FastAPI onto Streamlit (`streamlit-migration` branch).
- ✅ Word-level speaker attribution (pyannote 3.1 → faster-whisper → per-word overlap).
- ✅ Verified end to end on a 4-speaker GD: 972 words, 0 unattributed.
- ✅ Legacy `backend/` and `frontend/` removed (still on `main` and in git history).
- ✅ Keys consolidated into the gitignored root `.env`.

## Next
1. Local end-to-end test of the Streamlit app before any deploy.
2. Deploy to Hugging Face Spaces (CPU basic); set `GEMINI_API_KEY` + `HF_TOKEN` as Space secrets.
3. Rotate the HF token — it was pasted in plaintext chat.
4. Delete the old Gemini key in AI Studio — it is public in git history on `origin/main`.

## Deferred
- ECAPA speaker enrollment for real names (blind `Speaker 1..N` for now).
- Hand-labeled clip for a measurable DER.
