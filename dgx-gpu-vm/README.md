# DGX Spark GPU VM — VoiceStudio Headless Backend & Model Engine (`dgx-gpu-vm`)

This folder is **100% self-contained** and runs the **VoiceStudio (`debpalash/voicestudio` v0.5.7) GPU Backend & Model Engine** on your **NVIDIA DGX Spark** VM (or any x86_64 NVIDIA CUDA server).

## Prerequisites on the DGX Spark VM

- Docker Engine + Docker Compose plugin
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (pre-installed on NVIDIA DGX OS)

## Quick Start

1. Copy `.env.example` to `.env` and set a random `OMNIVOICE_API_KEY`:
   ```bash
   cp .env.example .env
   # Generate and set OMNIVOICE_API_KEY in .env:
   sed -i "s/change-me-to-a-long-random-secret-key/$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')/" .env
   ```
2. Create the persistent host directories and start the container:
   ```bash
   mkdir -p omnivoice_data models
   docker compose up -d --build
   ```

> **Note for NVIDIA DGX Spark (`linux/arm64` / GB10 `sm_121`):**
> The `Dockerfile` automatically detects `TARGETARCH=arm64` and builds `cuda-arm64-base` (`ubuntu:24.04` + PyTorch 2.9.1 `cu130` wheels) for native Blackwell GB10 (`sm_121` / CUDA 13.0) acceleration. On `aarch64`, ASR auto-detects `pytorch-whisper` for GPU transcription (since NVIDIA does not publish `aarch64` cuDNN 8 wheels for CTranslate2).
>
> All Linux ARM64 + CUDA compatible TTS (`11`) and ASR (`8`) engine runtimes/venvs are pre-baked under `/opt/voicestudio-engines` without downloading model weights.

## Verify GPU, Telemetry & Test Engine (Zero Weight Downloads)

Run the bundled verification script inside the container to confirm native GB10 CUDA execution, live GPU telemetry, and **Test engine** (`GET /engines/{id}/health`) across all compatible TTS and ASR engines without downloading model weights:

```bash
docker exec voicestudio-dgx-backend python3 /app/scripts/verify_dgx_engines.py
```

You can also check `/health` directly:

```bash
curl http://localhost:3900/health
```

Expected response once startup completes:
```json
{
  "status": "ok",
  "device": "cuda (NVIDIA GB10)",
  "version": "0.5.7"
}
```
During initial boot/migration, you can also check startup progress at:
```bash
curl http://localhost:3900/startup/progress
```

## Where Data & Models Are Stored

- `./omnivoice_data` (mounted to `/app/omnivoice_data`): Stores the SQLite database, voice profiles, projects, settings, and generated audio files.
- `./models` (mounted to `/app/omnivoice_data/huggingface`): Stores all downloaded Hugging Face TTS, ASR, and dubbing models.
