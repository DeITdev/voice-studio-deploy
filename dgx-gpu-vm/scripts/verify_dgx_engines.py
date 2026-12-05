#!/usr/bin/env python3
"""Zero-weight GPU & Test Engine verifier for VoiceStudio DGX Spark (ARM64/GB10).

Run inside the running container:
    docker exec voicestudio-dgx-backend python3 /app/scripts/verify_dgx_engines.py

What it checks (without downloading any model weights):
  1. PyTorch CUDA / GB10 (sm_121) native kernel execution smoke test.
  2. /health, /system/info, and /sysinfo GPU device & utilization reporting.
  3. One-time zero-weight runtime setup (accept supertonic3/pockettts licenses,
     configure openai-compat-asr if unset, switch aarch64 ASR from whisperx to
     pytorch-whisper if needed).
  4. Full "Test engine" sweep (GET /engines/{id}/health) across all Linux ARM64
     + CUDA compatible TTS (11) and ASR (8) engines.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import urllib.error
import urllib.request

EXPECTED_TTS_ENGINES = [
    "omnivoice",
    "omnivoice-subprocess",
    "kittentts",
    "supertonic3",
    "pockettts",
    "voxcpm2",
    "cosyvoice",
    "dots-tts",
    "moss-tts-v15",
    "moss-tts-nano",
    "confucius4-tts",
    "indextts2",
]

EXPECTED_ASR_ENGINES = [
    "pytorch-whisper",
    "whisperx",
    "faster-whisper",
    "faster-whisper-isolated",
    "sherpa-onnx-asr",
    "moonshine",
    "funasr",
    "nemo-parakeet",
    "openai-compat-asr",
]

LICENSE_GATED_TTS = ("supertonic3", "pockettts")


def _api_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    api_key: str = "",
    timeout: float = 60.0,
) -> tuple[int, dict | str]:
    url = f"{base_url.rstrip('/')}{path}"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def _check_cuda_smoke() -> bool:
    print("=== 1. PyTorch CUDA / GB10 Kernel Smoke Test ===")
    try:
        import torch
    except Exception as exc:
        print(f"[FAIL] Could not import torch: {exc}")
        return False

    cuda_ok = torch.cuda.is_available()
    print(f"arch={platform.machine()} torch={torch.__version__} cuda={torch.version.cuda} available={cuda_ok}")
    if not cuda_ok:
        print("[FAIL] torch.cuda.is_available() is False")
        return False

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
    print(f"device={name} capability=sm_{cap[0]}{cap[1]} build_archs={archs}")

    try:
        a = torch.randn((16, 16), device="cuda", dtype=torch.float32)
        b = torch.randn((16, 16), device="cuda", dtype=torch.float32)
        c = (a @ b).sum().item()
        torch.cuda.synchronize()
        print(f"[PASS] CUDA 16x16 matmul succeeded on {name} (sum={c:.3f})")
        return True
    except Exception as exc:
        print(f"[FAIL] CUDA kernel launch failed on {name}: {exc}")
        return False


def _check_backend_telemetry(base_url: str, api_key: str) -> bool:
    print("\n=== 2. Backend /health, /system/info & /sysinfo ===")
    ok = True

    code, health = _api_request(base_url, "/health", api_key=api_key)
    print(f"/health ({code}): {health}")
    if code != 200 or not isinstance(health, dict) or not str(health.get("device", "")).startswith("cuda"):
        print("[FAIL] /health did not report an active cuda device")
        ok = False

    code, sysinfo = _api_request(base_url, "/system/info", api_key=api_key)
    if code == 200 and isinstance(sysinfo, dict):
        print(
            f"/system/info: device={sysinfo.get('device')} gpu={sysinfo.get('gpu_name')} "
            f"vram_total_gb={sysinfo.get('vram_total_gb')} asr_model={sysinfo.get('asr_model')}"
        )
        if not str(sysinfo.get("device", "")).startswith("cuda"):
            print("[FAIL] /system/info device is not cuda")
            ok = False
    else:
        print(f"[FAIL] /system/info returned {code}: {sysinfo}")
        ok = False

    code, live = _api_request(base_url, "/sysinfo", api_key=api_key)
    if code == 200 and isinstance(live, dict):
        print(
            f"/sysinfo: gpu_name={live.get('gpu_name')} gpu_utilization={live.get('gpu_utilization')} "
            f"vram={live.get('vram')}/{live.get('total_vram')} GB gpu_active={live.get('gpu_active')}"
        )
        if live.get("gpu_utilization") is None:
            print("[WARN] /sysinfo gpu_utilization is None (check nvidia-smi visibility inside container)")
    else:
        print(f"[FAIL] /sysinfo returned {code}: {live}")
        ok = False

    return ok


def _configure_zero_weight_runtime(base_url: str, api_key: str) -> None:
    print("\n=== 3. Zero-Weight Runtime Setup (Licenses & ARM64 ASR Default) ===")
    for eid in LICENSE_GATED_TTS:
        code, body = _api_request(
            base_url,
            "/api/settings/license",
            method="POST",
            payload={"engine_id": eid, "accepted": True},
            api_key=api_key,
        )
        print(f"license accept {eid}: HTTP {code} {body}")

    # Accept model licences required for subprocess Test engine checks (no downloads triggered)
    m_code, m_body = _api_request(base_url, "/models", api_key=api_key)
    if m_code == 200 and isinstance(m_body, dict):
        for model in m_body.get("models", []):
            la = model.get("license_acceptance") or {}
            if la.get("required") and not la.get("accepted") and la.get("fingerprint"):
                a_code, _ = _api_request(
                    base_url,
                    "/models/licenses/accept",
                    method="POST",
                    payload={
                        "repo_id": model["repo_id"],
                        "fingerprint": la["fingerprint"],
                        "accepted": True,
                    },
                    api_key=api_key,
                )
                print(f"model licence accept {model['repo_id']}: HTTP {a_code}")

    code, asr_info = _api_request(base_url, "/engines/asr", api_key=api_key)
    if code == 200 and isinstance(asr_info, dict):
        backends = {b["id"]: b for b in asr_info.get("backends", []) if isinstance(b, dict)}
        openai_entry = backends.get("openai-compat-asr")
        if openai_entry and not openai_entry.get("available"):
            c2, b2 = _api_request(
                base_url,
                "/api/settings/asr-openai-compat",
                method="PUT",
                payload={"base_url": "http://127.0.0.1:3900/v1", "model": "whisper-1", "api_key": "local"},
                api_key=api_key,
            )
            print(f"configure openai-compat-asr: HTTP {c2} {b2}")

        if (
            platform.machine().lower() in ("aarch64", "arm64")
            and asr_info.get("active") in ("whisperx", "faster-whisper")
            and not asr_info.get("env_override")
        ):
            c3, b3 = _api_request(
                base_url,
                "/engines/select",
                method="POST",
                payload={"family": "asr", "backend_id": "pytorch-whisper"},
                api_key=api_key,
            )
            print(f"select aarch64 GPU ASR pytorch-whisper: HTTP {c3} {b3}")


def _test_engine_family(
    base_url: str,
    api_key: str,
    family: str,
    expected_ids: list[str],
    *,
    auto_accept_licences: bool = True,
) -> bool:
    print(f"\n=== 4. Test Engine Sweep ({family.upper()}) — No Weight Downloads ===")
    code, listing = _api_request(base_url, f"/engines/{family}", api_key=api_key)
    if code != 200 or not isinstance(listing, dict):
        print(f"[FAIL] GET /engines/{family} returned {code}: {listing}")
        return False

    print(f"active={listing.get('active')} active_model={listing.get('active_model')}")
    by_id = {b["id"]: b for b in listing.get("backends", []) if isinstance(b, dict)}
    all_ok = True

    for eid in expected_ids:
        entry = by_id.get(eid)
        avail = bool(entry.get("available")) if entry else False
        h_code, h_body = _api_request(
            base_url,
            f"/engines/{eid}/health",
            api_key=api_key,
            timeout=90.0,
        )
        if (
            auto_accept_licences
            and h_code == 403
            and isinstance(h_body, dict)
            and isinstance(h_body.get("detail"), dict)
            and h_body["detail"].get("code") == "model_licence_required"
        ):
            for model in h_body["detail"].get("models", []):
                if model.get("repo_id") and model.get("fingerprint"):
                    a_code, _ = _api_request(
                        base_url,
                        "/models/licenses/accept",
                        method="POST",
                        payload={
                            "repo_id": model["repo_id"],
                            "fingerprint": model["fingerprint"],
                            "accepted": True,
                        },
                        api_key=api_key,
                    )
                    print(f"accepted sidecar licence {model['repo_id']}: HTTP {a_code}")
            h_code, h_body = _api_request(
                base_url,
                f"/engines/{eid}/health",
                api_key=api_key,
                timeout=90.0,
            )
        health_ok = h_code == 200 and isinstance(h_body, dict) and bool(h_body.get("ok"))
        latency = f"{h_body.get('latency_ms', 0.0):.0f}ms" if isinstance(h_body, dict) and "latency_ms" in h_body else "-"
        msg = h_body.get("message", "") if isinstance(h_body, dict) else str(h_body)
        if not msg and isinstance(h_body, dict) and "detail" in h_body:
            msg = str(h_body["detail"])
        status = "PASS" if (avail and health_ok) else "FAIL"
        if status != "PASS":
            all_ok = False
        print(f"[{status}] {eid:22} avail={str(avail):5} health={str(health_ok):5} latency={latency:7} msg={msg}")

    excluded = [
        (eid, b.get("reason"))
        for eid, b in by_id.items()
        if eid not in expected_ids and not b.get("available")
    ]
    if excluded:
        print(f"Excluded / platform-specific ({len(excluded)}): {', '.join(eid for eid, _ in excluded)}")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify DGX Spark GB10 GPU & VoiceStudio engines (zero weight downloads)")
    parser.add_argument("--base-url", default=os.environ.get("VOICESTUDIO_URL", "http://127.0.0.1:3900"))
    parser.add_argument("--api-key", default=os.environ.get("OMNIVOICE_API_KEY", ""))
    parser.add_argument("--no-configure", action="store_true", help="Skip license acceptance / ASR selection setup")
    args = parser.parse_args()

    cuda_ok = _check_cuda_smoke()
    telemetry_ok = _check_backend_telemetry(args.base_url, args.api_key)
    if not args.no_configure:
        _configure_zero_weight_runtime(args.base_url, args.api_key)
    tts_ok = _test_engine_family(args.base_url, args.api_key, "tts", EXPECTED_TTS_ENGINES, auto_accept_licences=not args.no_configure)
    asr_ok = _test_engine_family(args.base_url, args.api_key, "asr", EXPECTED_ASR_ENGINES, auto_accept_licences=not args.no_configure)

    overall = cuda_ok and telemetry_ok and tts_ok and asr_ok
    print("\n=== Summary ===")
    print(f"CUDA GB10 smoke: {'PASS' if cuda_ok else 'FAIL'}")
    print(f"GPU telemetry:   {'PASS' if telemetry_ok else 'FAIL'}")
    print(f"TTS engines:     {'PASS' if tts_ok else 'FAIL'} ({len(EXPECTED_TTS_ENGINES)} checked)")
    print(f"ASR engines:     {'PASS' if asr_ok else 'FAIL'} ({len(EXPECTED_ASR_ENGINES)} checked)")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
