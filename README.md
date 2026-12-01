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
