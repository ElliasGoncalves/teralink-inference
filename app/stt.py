import io
from functools import lru_cache

from app.config import settings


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


def transcribe_audio(data: bytes) -> dict:
    segments, info = get_model().transcribe(io.BytesIO(data), vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments)
    return {
        "text": text,
        "language": info.language,
        "duration_seconds": round(info.duration, 2),
    }