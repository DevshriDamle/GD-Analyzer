"""Audio normalisation. Everything downstream assumes mono / 16 kHz / PCM16."""

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

TARGET_RATE = 16000


def is_normalised(path: str) -> bool:
    try:
        with wave.open(str(path), 'rb') as wf:
            return (wf.getnchannels() == 1
                    and wf.getsampwidth() == 2
                    and wf.getframerate() == TARGET_RATE)
    except Exception:
        return False


def ensure_mono16k_wav(src_path: str, out_dir: Optional[str] = None) -> str:
    """Convert arbitrary audio to mono 16 kHz PCM16 WAV via ffmpeg.

    Returns the path to a normalised WAV. If the source is already in the target
    format it is returned untouched. Raises ValueError when conversion is not
    possible.
    """
    src = Path(src_path)
    if is_normalised(src):
        return str(src)

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise ValueError(
            'ffmpeg not found on PATH and the audio is not mono 16 kHz 16-bit WAV. '
            'Install ffmpeg or upload an already-normalised WAV.'
        )

    dest_dir = Path(out_dir) if out_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / f'{src.stem}.mono16k.wav'

    cmd = [
        ffmpeg, '-y',
        '-i', str(src),
        '-ac', '1',
        '-ar', str(TARGET_RATE),
        '-acodec', 'pcm_s16le',
        '-f', 'wav',
        str(dst),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not dst.exists():
        detail = res.stderr.decode('utf-8', errors='ignore')[-400:]
        raise ValueError(f'ffmpeg failed to convert {src.name}: {detail}')
    return str(dst)


def duration_sec(path: str) -> float:
    with wave.open(str(path), 'rb') as wf:
        return wf.getnframes() / float(wf.getframerate())
