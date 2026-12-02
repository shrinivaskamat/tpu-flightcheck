"""Live Cloud TPU v6e-1 verification for TorchTPU Flight-Check (scan + 3-step profile + parity)."""

from __future__ import annotations

import torch
import torch_tpu  # noqa: F401  # Registers `tpu` device and `tpu` torch.compile backend

from src.cli import main as cli_main
from src.profiler import compute_vector_parity, run_three_step_warm_profile


def main() -> None:
  print(
      f"PyTorch: {torch.__version__} | Accelerator available: "
      f"{torch.accelerator.is_available()} | Device count: {torch.accelerator.device_count()}"
  )

  # 1. Static AST scan on torchtpu-video-kit/src (must pass with 0 errors)
  rc = cli_main(["scan", "/workspace/torchtpu-video-kit/src", "--fail-on", "error"])
  assert rc == 0, f"Expected clean scan on torchtpu-video-kit, got {rc}"

  # 2. Live 3-step warm profile & CPU(fp32) vs TPU(bf16) numerical parity
  cpu_layer = torch.nn.Linear(64, 64, bias=False)
  tpu_device = torch.device("tpu:0")
  tpu_layer = torch.nn.Linear(64, 64, bias=False)
  tpu_layer.load_state_dict(cpu_layer.state_dict())
  tpu_layer = tpu_layer.to(device=tpu_device, dtype=torch.bfloat16)
  compiled_tpu = torch.compile(tpu_layer, backend="tpu")

  x_cpu = torch.randn(2, 16, 64, dtype=torch.float32)
  with torch.no_grad():
    y_cpu = torch.nn.functional.gelu(cpu_layer(x_cpu)).flatten().tolist()

  x_tpu = x_cpu.to(device=tpu_device, dtype=torch.bfloat16)
  last_tpu_out = None

  def tpu_step(_step: int) -> None:
    nonlocal last_tpu_out
    with torch.no_grad():
      out = torch.nn.functional.gelu(compiled_tpu(x_tpu))
    torch.accelerator.synchronize()
    last_tpu_out = out

  prof = run_three_step_warm_profile(tpu_step, cpu_fallback_count=0)
  print("3-Step Warm Profile:", prof)
  assert prof.passed, f"Profile failed: {prof}"

  y_tpu = last_tpu_out.to(dtype=torch.float32).cpu().flatten().tolist()
  parity = compute_vector_parity(y_cpu, y_tpu)
  print("GPU/CPU(fp32) vs TPU(bf16) Parity:", parity)
  assert parity.passed, f"Parity failed: {parity}"
  print("ALL_FLIGHTCHECK_TPU_CHECKS_PASSED")


if __name__ == "__main__":
  main()
