"""24/7 Voice Emotion Dataset Collector Server with optional permanent Hugging Face Dataset backup."""
from __future__ import annotations

import csv
import io
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydub import AudioSegment
from scipy.io import wavfile
from scipy.signal import resample_poly

app = FastAPI(title="IndicEmotion 24/7 Collector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "collected_data"
RAW_DIR = DATA_DIR / "collected_raw"
MANIFEST_CSV = DATA_DIR / "collected_manifest.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EMOTIONS = {"neutral", "happy", "sad", "angry", "fear", "disgust"}


def _sync_to_hf(local_wav: Path, rel_path: str) -> None:
    """Persist clip + manifest permanently to a private Hugging Face Dataset repo if configured."""
    token = os.getenv("HF_TOKEN")
    repo_id = os.getenv("HF_DATASET_REPO")
    if not token or not repo_id:
        return
    try:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(local_wav),
            path_in_repo=rel_path.replace("\\", "/"),
            repo_id=repo_id,
            repo_type="dataset",
        )
        if MANIFEST_CSV.exists():
            api.upload_file(
                path_or_fileobj=str(MANIFEST_CSV),
                path_in_repo="collected_manifest.csv",
                repo_id=repo_id,
                repo_type="dataset",
            )
    except Exception as exc:
        print(f"[HF Backup Warning] {exc}")


def _decode_to_16k_mono(raw_bytes: bytes, filename: str) -> np.ndarray:
    ext = Path(filename or "audio.wav").suffix.lower().lstrip(".") or "wav"
    seg = AudioSegment.from_file(io.BytesIO(raw_bytes), format=ext if ext != "opus" else "ogg")
    samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
    if seg.channels > 1:
        samples = samples.reshape((-1, seg.channels)).mean(axis=1)
    max_val = float(1 << (8 * seg.sample_width - 1))
    samples = samples / max_val
    sr = int(seg.frame_rate)
    if sr != 16000 and sr > 0:
        g = int(np.gcd(sr, 16000))
        samples = resample_poly(samples, 16000 // g, sr // g).astype(np.float32)
    return np.clip(samples, -1.0, 1.0)


@app.get("/")
async def index():
    return FileResponse(str(BASE_DIR / "collect.html"), media_type="text/html")


@app.get("/collect")
async def collect_alias():
    return FileResponse(str(BASE_DIR / "collect.html"), media_type="text/html")


@app.post("/api/dataset/submit")
async def submit_clip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    speaker_id: str = Form(...),
    language: str = Form("te"),
    emotion: str = Form("neutral"),
    transcript: str = Form(""),
):
    emo = emotion.strip().lower()
    if emo not in ALLOWED_EMOTIONS:
        raise HTTPException(status_code=400, detail=f"Invalid emotion: {emotion}")

    clean_spk = re.sub(r"[^a-zA-Z0-9_-]", "_", speaker_id.strip()) or "speaker"
    raw_bytes = await file.read()
    try:
        samples = _decode_to_16k_mono(raw_bytes, file.filename or "clip.wav")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Audio decode failed: {exc}")

    if len(samples) < 8000:
        raise HTTPException(status_code=400, detail="Recording too short (<0.5s). Please record 3-10 seconds.")

    fname = f"{clean_spk}_{language}_{emo}_{int(time.time() * 1000)}.wav"
    dest = RAW_DIR / clean_spk / emo / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (samples * 32767.0).astype(np.int16)
    wavfile.write(str(dest), 16000, pcm16)

    rel_str = str(dest.relative_to(DATA_DIR))
    write_hdr = not MANIFEST_CSV.exists()
    with MANIFEST_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "emotion", "speaker_id", "language", "transcript"])
        if write_hdr:
            writer.writeheader()
        writer.writerow({
            "audio_path": rel_str,
            "emotion": emo,
            "speaker_id": clean_spk,
            "language": language,
            "transcript": transcript,
        })

    background_tasks.add_task(_sync_to_hf, dest, rel_str)
    return {"status": "saved", "saved_path": str(dest.name), "emotion": emo, "speaker_id": clean_spk}


@app.get("/api/dataset/stats")
async def stats():
    clips = list(RAW_DIR.rglob("*.wav")) if RAW_DIR.exists() else []
    speakers = {c.parent.parent.name for c in clips if len(c.parts) >= 3}
    by_emotion = {}
    for c in clips:
        e = c.parent.name
        by_emotion[e] = by_emotion.get(e, 0) + 1
    return {
        "total_clips": len(clips),
        "unique_speakers": len(speakers),
        "by_emotion": by_emotion,
        "hf_backup_enabled": bool(os.getenv("HF_TOKEN") and os.getenv("HF_DATASET_REPO")),
    }


@app.get("/api/dataset/download_all")
async def download_all():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if MANIFEST_CSV.exists():
            zf.write(MANIFEST_CSV, "collected_manifest.csv")
        for wav in sorted(RAW_DIR.rglob("*.wav")):
            zf.write(wav, str(wav.relative_to(DATA_DIR)))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=collected_dataset.zip"},
    )
