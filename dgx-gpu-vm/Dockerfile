# ============================================================
# VoiceStudio Headless GPU Backend & Model Engine (NVIDIA DGX Spark)
# Based on official debpalash/voicestudio deploy/Dockerfile
# Runs ONLY the FastAPI Model & Inference Server (port 3900)
# Automatically selects:
#   - linux/arm64 (NVIDIA DGX Spark GB10 / GH200 / GB200) -> cuda-arm64-base (Ubuntu 24.04 + PyTorch 2.9.1 cu130)
#   - linux/amd64 (x86_64 NVIDIA CUDA GPUs)               -> cuda-amd64-base (pytorch:2.8.0-cuda12.8-cudnn9-runtime)
# ============================================================

ARG TARGETARCH=arm64
ARG BASE_IMAGE=cuda-${TARGETARCH}-base

# ==========================================
# amd64 NVIDIA CUDA base (x86_64 servers)
# ==========================================
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime AS cuda-amd64-base

# ==========================================
# arm64 NVIDIA CUDA base (NVIDIA DGX Spark / GB10, GH200, GB200)
# ==========================================
# NVIDIA GB10 (DGX Spark) is Blackwell compute capability sm_121 and runs on
# CUDA 13.0+. PyTorch's cu130 index ships official linux/aarch64 wheels with
# native sm_121 + cuDNN 9 support so TTS/STT kernels stay on GPU instead of
# falling back to CPU.
FROM ubuntu:24.04 AS cuda-arm64-base
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TORCH_FLOAT32_MATMUL_PRECISION=high
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    pkg-config \
    cmake \
    libopus-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.9.1+cu130 torchaudio==2.9.1 torchvision==0.24.1

# ==========================================
# Runtime Stage: Python & PyTorch Backend
# ==========================================
FROM ${BASE_IMAGE} AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV OMNIVOICE_DATA_DIR=/app/omnivoice_data
ENV HF_HOME=/app/omnivoice_data/huggingface
ENV PYTHONPATH=/app/backend
# Headless server deployment: relax the desktop-only loopback origin gate
# so the remote Web UI VM and Docker NAT can reach /system/* and /api/settings/*.
ENV OMNIVOICE_SERVER_MODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libsndfile1 \
    libportaudio2 \
    sox \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV UV_BREAK_SYSTEM_PACKAGES=1

RUN python3 -m pip install --no-cache-dir uv

# Rust toolchain (aarch64 only): `sphn` (pulled in by demucs) publishes no
# linux/aarch64 wheel, so it must compile from source via maturin on DGX Spark.
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:$PATH
RUN if [ "$(uname -m)" = "aarch64" ]; then \
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
            | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path \
        && rustc --version && cargo --version; \
    else \
        echo "Rust toolchain skipped (arch=$(uname -m) has prebuilt wheels)"; \
    fi

COPY pyproject.toml uv.lock README.md ./
COPY deploy/torch-constraints.txt ./deploy/torch-constraints.txt
COPY deploy/torch-constraints-arm64.txt ./deploy/torch-constraints-arm64.txt
COPY deploy/uv-overrides.txt ./deploy/uv-overrides.txt
COPY omnivoice/ ./omnivoice/

# The base layer's torch==2.9.1+cu130 already satisfies `torch==2.9.1`
# (PEP 440 ignores the local +cu130 tag), so uv keeps it. Do NOT add the
# PyTorch index here: with uv's first-index strategy it would shadow PyPI for
# shared packages (e.g. importlib-metadata) and break resolution.
RUN CONSTRAINTS_FILE="deploy/torch-constraints.txt"; \
    if [ "$(uname -m)" = "aarch64" ]; then CONSTRAINTS_FILE="deploy/torch-constraints-arm64.txt"; fi; \
    uv pip install --python "$(command -v python3)" --no-cache \
        --constraint "$CONSTRAINTS_FILE" \
        --override deploy/uv-overrides.txt .

# Pre-install Linux ARM64/CUDA-compatible optional ASR & TTS runtimes (zero model weights downloaded).
# All packages preserve the base PyTorch CUDA build via constraints / --no-deps.
RUN set -e; \
    CONSTRAINTS_FILE="deploy/torch-constraints.txt"; \
    if [ "$(uname -m)" = "aarch64" ]; then CONSTRAINTS_FILE="deploy/torch-constraints-arm64.txt"; fi; \
    uv pip install --python "$(command -v python3)" --no-cache \
        --constraint "$CONSTRAINTS_FILE" \
        --override deploy/uv-overrides.txt \
        moonshine-voice funasr "supertonic==1.3.1" "pocket-tts==2.1.0"; \
    uv pip install --python "$(command -v python3)" --no-cache --no-deps \
        "nemo-toolkit==2.2.1" "voxcpm>=2.0.3" \
        openai-whisper conformer hyperpyyaml wetextprocessing; \
    uv pip install --python "$(command -v python3)" --no-cache \
        --constraint "$CONSTRAINTS_FILE" \
        --override deploy/uv-overrides.txt \
        lhotse onnx fiddle datasets wrapt tensorboard g2p_en kaldi-python-io optuna cytoolz cloudpickle \
        ruamel.yaml wget text-unidecode editdistance jiwer inflect \
        sacrebleu sacremoses marshmallow sentencepiece sox braceexpand

# Pre-create source checkouts and --system-site-packages sidecar venvs outside /app/omnivoice_data
# so host bind mounts never shadow them and no multi-GB model weights are downloaded at build time.
RUN set -e; \
    mkdir -p /opt/voicestudio-engines/cosyvoice/CosyVoice \
             /opt/voicestudio-engines/dots-tts/dots.tts \
             /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS \
             /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano \
             /opt/voicestudio-engines/confucius4-tts/Confucius4-TTS \
             /opt/voicestudio-engines/indextts2/index-tts; \
    # 1. CosyVoice (in-process via .pth)
    curl -fsSL https://github.com/FunAudioLLM/CosyVoice/archive/refs/heads/main.tar.gz \
        | tar -xz --strip-components=1 -C /opt/voicestudio-engines/cosyvoice/CosyVoice; \
    SITE_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    printf "/opt/voicestudio-engines/cosyvoice/CosyVoice\n/opt/voicestudio-engines/cosyvoice/CosyVoice/third_party/Matcha-TTS\n" \
        > "${SITE_DIR}/cosyvoice_local.pth"; \
    # 2. dots-tts (isolated transformers==4.57.6, inherits system CUDA PyTorch)
    curl -fsSL https://github.com/rednote-hilab/dots.tts/archive/refs/heads/main.tar.gz \
        | tar -xz --strip-components=1 -C /opt/voicestudio-engines/dots-tts/dots.tts; \
    uv venv --python "$(command -v python3)" --system-site-packages /opt/voicestudio-engines/dots-tts/dots.tts/.venv; \
    uv pip install --python /opt/voicestudio-engines/dots-tts/dots.tts/.venv/bin/python --no-cache --no-deps \
        -e /opt/voicestudio-engines/dots-tts/dots.tts; \
    uv pip install --python /opt/voicestudio-engines/dots-tts/dots.tts/.venv/bin/python --no-cache --no-deps \
        "transformers==4.57.6"; \
    printf "dots_tts.runtime\n" > /opt/voicestudio-engines/dots-tts/dots.tts/.voicestudio_install_complete; \
    # 3. moss-tts-v15 (isolated transformers==5.0.0, inherits system CUDA PyTorch)
    curl -fsSL https://github.com/OpenMOSS/MOSS-TTS/archive/refs/heads/main.tar.gz \
        | tar -xz --strip-components=1 -C /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS; \
    uv venv --python "$(command -v python3)" --system-site-packages /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS/.venv; \
    uv pip install --python /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS/.venv/bin/python --no-cache --no-deps \
        -e /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS; \
    uv pip install --python /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS/.venv/bin/python --no-cache --no-deps \
        "transformers==5.0.0"; \
    printf "transformers\n" > /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS/.voicestudio_install_complete; \
    # 4. moss-tts-nano (pinned reviewed commit with moss_tts_nano_runtime; isolated transformers==4.57.1)
    curl -fsSL https://github.com/OpenMOSS/MOSS-TTS-Nano/archive/8b7bcc9341b3b4ef3a3a58ba1338a7d85ff133eb.tar.gz \
        | tar -xz --strip-components=1 -C /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano; \
    uv venv --python "$(command -v python3)" --system-site-packages /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano/.venv; \
    uv pip install --python /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano/.venv/bin/python --no-cache --no-deps \
        -e /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano; \
    uv pip install --python /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano/.venv/bin/python --no-cache --no-deps \
        "transformers==4.57.1"; \
    printf "moss_tts_nano_runtime\naudio-backend-v1\n" > /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano/.voicestudio_install_complete; \
    # 5. confucius4-tts (inherits system CUDA PyTorch)
    curl -fsSL https://github.com/netease-youdao/Confucius4-TTS/archive/refs/heads/main.tar.gz \
        | tar -xz --strip-components=1 -C /opt/voicestudio-engines/confucius4-tts/Confucius4-TTS; \
    uv venv --python "$(command -v python3)" --system-site-packages /opt/voicestudio-engines/confucius4-tts/Confucius4-TTS/.venv; \
    printf "confuciustts\n" > /opt/voicestudio-engines/confucius4-tts/Confucius4-TTS/.voicestudio_install_complete; \
    # 6. indextts2 (venv + .pth to avoid requires-python<3.12 metadata error; skips 6 GB weights)
    curl -fsSL https://github.com/index-tts/index-tts/archive/refs/heads/main.tar.gz \
        | tar -xz --strip-components=1 -C /opt/voicestudio-engines/indextts2/index-tts; \
    uv venv --python "$(command -v python3)" --system-site-packages /opt/voicestudio-engines/indextts2/index-tts/.venv; \
    INDEXTTS_SITE="$(/opt/voicestudio-engines/indextts2/index-tts/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    printf "/opt/voicestudio-engines/indextts2/index-tts\n" > "${INDEXTTS_SITE}/indextts_local.pth"; \
    printf "indextts.infer_v2_5\n" > /opt/voicestudio-engines/indextts2/index-tts/.voicestudio_install_complete

ENV OMNIVOICE_DOTS_TTS_DIR=/opt/voicestudio-engines/dots-tts/dots.tts \
    OMNIVOICE_MOSS_TTS_V15_DIR=/opt/voicestudio-engines/moss-tts-v15/MOSS-TTS \
    OMNIVOICE_MOSS_TTS_NANO_DIR=/opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano \
    OMNIVOICE_CONFUCIUS4_TTS_DIR=/opt/voicestudio-engines/confucius4-tts/Confucius4-TTS \
    OMNIVOICE_INDEXTTS_DIR=/opt/voicestudio-engines/indextts2/index-tts

# Compat patch: lightning>=2.6.6 removed the deprecated NeptuneLogger that nemo-toolkit
# still imports unconditionally in nemo/utils/exp_manager.py. Keep lightning>=2.6.6
# (security floor for pyannote-audio) and make NeptuneLogger optional for NeMo ASR.
RUN python3 -c "import importlib.util, pathlib; \
    spec = importlib.util.find_spec('nemo.utils.exp_manager'); \
    assert spec and spec.origin, 'nemo.utils.exp_manager not found'; \
    p = pathlib.Path(spec.origin); \
    src = p.read_text(encoding='utf-8'); \
    old = 'from lightning.pytorch.loggers import MLFlowLogger, NeptuneLogger, TensorBoardLogger, WandbLogger'; \
    new = 'from lightning.pytorch.loggers import MLFlowLogger, TensorBoardLogger, WandbLogger\ntry:\n    from lightning.pytorch.loggers import NeptuneLogger\nexcept ImportError:\n    NeptuneLogger = None'; \
    assert old in src, 'expected NeptuneLogger import not found'; \
    p.write_text(src.replace(old, new, 1), encoding='utf-8'); \
    print('Patched nemo.utils.exp_manager for lightning>=2.6.6')"

# Remaining lightweight NeMo ASR runtime imports (IPython/mediapy/resampy/pyloudnorm)
RUN CONSTRAINTS_FILE="deploy/torch-constraints.txt"; \
    if [ "$(uname -m)" = "aarch64" ]; then CONSTRAINTS_FILE="deploy/torch-constraints-arm64.txt"; fi; \
    uv pip install --python "$(command -v python3)" --no-cache \
        --constraint "$CONSTRAINTS_FILE" \
        --override deploy/uv-overrides.txt \
        ipython pyloudnorm resampy mediapy

# Pin matching tokenizers / huggingface-hub / lightweight sidecar deps inside the isolated
# transformers<5.10 sidecar venvs so --system-site-packages stays isolated from system transformers==5.26+.
RUN set -e; \
    uv pip install --python /opt/voicestudio-engines/dots-tts/dots.tts/.venv/bin/python --no-cache --no-deps \
        "tokenizers==0.22.2" "huggingface-hub==0.36.0" "kernels==0.9.0"; \
    uv pip install --python /opt/voicestudio-engines/dots-tts/dots.tts/.venv/bin/python --no-cache \
        loguru "langcodes[data]" lingua-language-detector wetext; \
    uv pip install --python /opt/voicestudio-engines/dots-tts/dots.tts/.venv/bin/python --no-cache --no-deps \
        torchdiffeq; \
    python3 -c "import pathlib; \
        p = pathlib.Path('/opt/voicestudio-engines/dots-tts/dots.tts/src/dots_tts/utils/text.py'); \
        src = p.read_text(encoding='utf-8'); \
        old = 'from tn.chinese.normalizer import Normalizer as ZhNormalizer\nfrom tn.english.normalizer import Normalizer as EnNormalizer'; \
        new = 'try:\n    from tn.chinese.normalizer import Normalizer as ZhNormalizer\n    from tn.english.normalizer import Normalizer as EnNormalizer\nexcept ImportError:\n    from wetext import Normalizer as _WetextNormalizer\n    ZhNormalizer = lambda: _WetextNormalizer(lang=\"zh\")\n    EnNormalizer = lambda: _WetextNormalizer(lang=\"en\")'; \
        assert old in src; \
        p.write_text(src.replace(old, new, 1), encoding='utf-8')"; \
    uv pip install --python /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano/.venv/bin/python --no-cache --no-deps \
        "tokenizers==0.22.2" "huggingface-hub==0.36.0" "kernels==0.9.0"; \
    uv pip install --python /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS/.venv/bin/python --no-cache --no-deps \
        "tokenizers==0.22.2" "huggingface-hub>=1.3.0,<2.0"; \
    uv pip install --python /opt/voicestudio-engines/indextts2/index-tts/.venv/bin/python --no-cache --no-deps \
        "transformers==4.52.1" "tokenizers==0.21.4" "huggingface-hub==0.36.0" "kernels==0.9.0" \
        cn2an munch json5 textstat ffmpeg-python descript-audiotools fugashi unidic-lite

# Guard: verify all pre-installed ASR/TTS packages and sidecar venvs import cleanly without downloading model weights
RUN python3 -c "import whisperx, faster_whisper, nemo.collections.asr, funasr, moonshine_voice, sherpa_onnx, supertonic, pocket_tts, voxcpm; \
    from cosyvoice.cli.cosyvoice import AutoModel; \
    print('ALL_IN_PROCESS_ENGINES_IMPORT_OK')" && \
    /opt/voicestudio-engines/dots-tts/dots.tts/.venv/bin/python -c "import dots_tts.runtime, transformers; print('DOTS_TTS_VENV_OK', transformers.__version__)" && \
    /opt/voicestudio-engines/moss-tts-v15/MOSS-TTS/.venv/bin/python -c "import transformers; print('MOSS_V15_VENV_OK', transformers.__version__)" && \
    /opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano/.venv/bin/python -c \
    "import sys; sys.path.insert(0, '/opt/voicestudio-engines/moss-tts-nano/MOSS-TTS-Nano'); import moss_tts_nano_runtime; print('MOSS_TTS_NANO_IMPORT_OK')" && \
    /opt/voicestudio-engines/indextts2/index-tts/.venv/bin/python -c "import indextts.infer_v2_5, transformers; print('INDEXTTS2_VENV_OK', transformers.__version__)"

# Guard: verify security overrides from deploy/uv-overrides.txt
RUN python3 -c "from importlib.metadata import version; from packaging.requirements import Requirement; \
    reqs = [Requirement(l.strip()) for l in open('deploy/uv-overrides.txt') if l.strip() and not l.lstrip().startswith('#')]; \
    bad = [f'{r.name} {version(r.name)} does not satisfy {r}' for r in reqs if not r.specifier.contains(version(r.name), prereleases=True)]; \
    assert not bad, bad; \
    print('uv overrides applied:', ', '.join(f'{r.name} {version(r.name)}' for r in reqs))"

# Guard: verify GPU PyTorch & torchvision C++ ops were not clobbered
ARG GPU_FLAVOR=cuda
RUN python3 -c "import os, torch, torchaudio, torchvision; \
    flavor = os.environ['GPU_FLAVOR']; \
    accel = torch.version.hip if flavor == 'rocm' else torch.version.cuda; \
    print(f'torch={torch.__version__} torchaudio={torchaudio.__version__} torchvision={torchvision.__version__} {flavor}={accel}'); \
    assert accel, f'base image {flavor} torch was clobbered (now {torch.__version__})'; \
    import platform; \
    assert platform.machine() != 'aarch64' or torch.__version__.endswith('+cu130'), f'aarch64 torch must stay the cu130 build for GB10 sm_121 (now {torch.__version__})'; \
    import torchvision.ops; torchvision.ops.nms; \
    print('torchvision C++ ops resolve against this torch')"

# cuDNN 8 side-load for CTranslate2 (WhisperX, faster-whisper) on x86_64 CUDA.
# Skipped on aarch64 (DGX Spark / GH200) where nvidia-cudnn-cu12==8.9.7.29 has no wheel.
RUN if [ "$GPU_FLAVOR" = "cuda" ] && [ "$(uname -m)" != "aarch64" ]; then \
        target="$(python3 -c "import sys; print(f'{sys.prefix}/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/cudnn8_compat')")" \
        && uv pip install --python "$(command -v python3)" --no-cache --no-deps \
            --target "$target" nvidia-cudnn-cu12==8.9.7.29 \
        && CUDNN8_TARGET="$target" python3 -c "import glob, os; t = os.environ['CUDNN8_TARGET']; found = [f for f in glob.glob(t + '/nvidia/cudnn/lib/*') if '.so.8' in f]; assert found, 'cuDNN 8 libraries missing from ' + t; print(f'cuDNN 8 compat: {len(found)} libraries in ' + t)"; \
    else \
        echo "cuDNN 8 compat skipped (GPU_FLAVOR=$GPU_FLAVOR, arch=$(uname -m))"; \
    fi

COPY backend/ ./backend/
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY alembic.ini ./

EXPOSE 3900

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD ["python3", "backend/docker_entrypoint.py", "--health-check"]

VOLUME ["/app/omnivoice_data"]

ENV OMNIVOICE_BIND_HOST=0.0.0.0
ARG BUILD_COMMIT=unknown
ENV OMNIVOICE_BUILD_COMMIT=${BUILD_COMMIT}
ENTRYPOINT ["python3", "backend/docker_entrypoint.py"]
