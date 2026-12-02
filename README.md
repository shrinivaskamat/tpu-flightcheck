# TorchTPU Flight-Check (`tpu-flightcheck`)

Pre-flight **static AST scanner**, **3-step runtime XLA recompile/fallback profiler**, and **GPU-vs-TPU numerical parity checker** for migrating PyTorch GPU training & Video/Image Diffusion workloads (Wan 2.2, LTX-2, FLUX) to Cloud TPU (`v6e` / `v7x`).

Builds upon GSD FDE's `tpuport` readiness rules (`//cloud/consulting/gsd/fde/tpuport/`) and extends them with VEED.io / GenMedia Diffusion & LoRA checks.

---

## Rules Implemented

### Imported Core `tpuport` Rules (`TPU-PORT-001` .. `006`)
- **`TPU-PORT-001`** (`ERROR`): Hardcoded CUDA device literals (`.cuda()`, `torch.device("cuda")`, `device="cuda"`).
- **`TPU-PORT-002`** (`ERROR`): `torch.cuda.*` API calls or imports.
- **`TPU-PORT-003`** (`ERROR`): Distributed `init_process_group(..., backend="nccl")`.
- **`TPU-PORT-004`** (`ERROR`): CUDA-only kernel packages (`triton`, `flash_attn`, `tilelang`, `fast_hadamard_transform`).
- **`TPU-PORT-005`** (`WARNING`): Host syncs (`.item()`, `.tolist()`, `.cpu()`) inside loops.
- **`TPU-PORT-006`** (`WARNING`): `torch.cat` inside loops (dynamic shape XLA recompiles).

### New Diffusion & LoRA Rules (`TPU-DIFF-007` .. `010`)
- **`TPU-DIFF-007`** (`ERROR`, `b/581281496`): `gradient_checkpointing` paired with `torch.compile` (causes silent `0.0` gradients in DiT LoRA training).
- **`TPU-DIFF-008`** (`WARNING`, `b/571181604`): `torch.view_as_complex` in 3D RoPE (Wan 2.2 / FLUX / LTX-2).
- **`TPU-DIFF-009`** (`WARNING`, `b/580592461`): `torch._scaled_mm` (`float4` matmul CPU fallback).
- **`TPU-DIFF-010`** (`WARNING`, `b/571181604`): Un-cloned sliced timestep/latent views inside denoising loops (`timesteps[i]` without `.clone()`).

---

## Quick Start

```bash
# Run unit tests
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py" -v

# Scan a PyTorch repository
PYTHONPATH=. python3 -m src.cli scan /path/to/repo --fail-on error
```

---

## Live Cloud TPU `v6e-1` Hardware Verification & Results

Verified on a Spot Trillium **`v6e-1`** TPU VM (`europe-west4-a`) inside `us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest`:

```bash
sudo docker run --rm --privileged --net=host \
  -e PYTHONPATH=/workspace/tpu-flightcheck \
  -v ~/tpu-flightcheck:/workspace/tpu-flightcheck \
  -v ~/torchtpu-video-kit:/workspace/torchtpu-video-kit \
  -w /workspace/tpu-flightcheck \
  us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest \
  python3 scripts/verify_flightcheck_on_tpu.py
```

Observed output on `v6e-1`:
```text
Setting libtpu version to: 0.0.50
PyTorch: 2.14.0+cpu | Accelerator available: True | Device count: 1
TorchTPU Flight-Check Scan: /workspace/torchtpu-video-kit/src
Files scanned: 5 | Errors: 0 | Warnings: 0
3-Step Warm Profile: ProfileReport(step_latencies_sec=[0.6052, 0.0006, 0.0003], recompile_ratio=0.0, cpu_fallback_count=0, passed=True)
GPU/CPU(fp32) vs TPU(bf16) Parity: ParityMetrics(cosine_similarity=0.999994, max_abs_diff=0.008129, psnr_db=64.82, passed=True)
ALL_FLIGHTCHECK_TPU_CHECKS_PASSED
```
