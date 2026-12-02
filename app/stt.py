import subprocess
from functools import lru_cache

import numpy as np

from app.config import settings

SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def get_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )


def is_model_loaded() -> bool:
    return get_model.cache_info().currsize > 0


def gpu_count() -> int:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


def decode_audio(data: bytes) -> np.ndarray:
    """Decode any audio format to 16 kHz mono float32 using ffmpeg."""
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def transcribe_audio(data: bytes) -> dict:
    audio = decode_audio(data)
    segments, info = get_model().transcribe(audio, vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments)
    return {
        "text": text,
        "language": info.language,
        "duration_seconds": round(info.duration, 2),
    }