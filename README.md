# Teralink Inference

Local AI inference service for the **Teralink** home GPU server.

This service runs AI models on a home GPU server built from a former mining rig, so the Teralink assistant does not depend on paid cloud providers for every request. It runs in Docker with NVIDIA GPU access.

## Features

- `POST /stt` — speech-to-text with faster-whisper (`large-v3-turbo`) on the GPU
- `GET /health` — service status, model status and visible GPU count
- API key authentication (`X-API-Key` header) on inference endpoints
- Audio decoding with ffmpeg (mp3, wav, m4a, webm, ogg, flac)
- Model loaded once at startup and cached on a Docker volume

Coming next: text-to-speech with Kokoro and a local LLM with Ollama.

## Hardware

| Item | Value |
|---|---|
| GPUs | 3x NVIDIA RTX 3070 (8 GB each), power-limited to 150 W |
| System RAM | 8 GB + 8 GB swap |
| Storage | 512 GB SSD |
| OS | Ubuntu Server 24.04 LTS |
| Driver | NVIDIA 580 (server, open kernel modules), CUDA 13 |

The speech-to-text service runs on GPU 0. Each service is pinned to its own GPU.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| API framework | FastAPI, Pydantic |
| Speech-to-text | faster-whisper (CTranslate2) |
| Audio decoding | ffmpeg |
| Runtime | Docker, NVIDIA Container Toolkit |
| Testing | pytest (model calls mocked) |
| CI | GitHub Actions |

## Running on the GPU server

Prerequisites: NVIDIA driver, Docker and the NVIDIA Container Toolkit.

```bash
git clone https://github.com/ElliasGoncalves/teralink-inference.git
cd teralink-inference
cp .env.example .env
sed -i "s/change-me/$(openssl rand -hex 32)/" .env
chmod 600 .env
sudo docker compose up -d --build
```

The first start downloads the Whisper model (about 1.6 GB) into the `hf-cache` volume.

### Example request

```bash
KEY=$(grep INFERENCE_API_KEY .env | cut -d= -f2)
curl -X POST http://localhost:8100/stt \
  -H "X-API-Key: $KEY" \
  -F "file=@audio.mp3"
```

Response:

```json
{"text": "Hello Elias, this is Teralink speaking.", "language": "en", "duration_seconds": 3.46}
```

## Local development

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements-dev.txt
pytest -v
```

The tests mock the model, so they run in under a second and do not need a GPU.

## Security

- Inference endpoints require an API key; requests without a valid key return HTTP 401.
- The API key lives only in `.env` on the server and is never committed.
- The service is not exposed directly to the internet; public access will go through a Cloudflare Tunnel.

## License

See [LICENSE](LICENSE).