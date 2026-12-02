from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.auth import require_api_key
from app.config import settings
from app.stt import get_model, gpu_count, is_model_loaded, transcribe_audio

ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()  # load the model at startup, not on the first request
    yield


app = FastAPI(
    title="Teralink Inference API",
    description="Local AI inference service for the Teralink home GPU server.",
    version="0.1.0",
    lifespan=lifespan,
)


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    duration_seconds: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "whisper_model": settings.whisper_model,
        "model_loaded": is_model_loaded(),
        "gpu_count": gpu_count(),
    }


@app.post(
    "/stt",
    response_model=TranscriptionResponse,
    dependencies=[Depends(require_api_key)],
)
def stt(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(status_code=422, detail="Unsupported audio format")

    data = file.file.read()
    if not data:
        raise HTTPException(status_code=422, detail="Empty audio file")
    if len(data) > settings.max_audio_mb * 1024 * 1024:
        raise HTTPException(
            status_code=422,
            detail=f"Audio file is larger than {settings.max_audio_mb} MB",
        )

    try:
        result = transcribe_audio(data)
    except Exception as exc:
        print(f"STT error: {exc!r}")
        raise HTTPException(status_code=500, detail="Transcription failed")

    return TranscriptionResponse(**result)