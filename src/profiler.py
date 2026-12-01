"""Runtime 3-step XLA recompile/fallback profiler & GPU-vs-TPU parity checker."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, List, Sequence


@dataclass(frozen=True)
class ParityMetrics:
  """Numerical parity between baseline (GPU fp32/bf16) and TPU (bf16) outputs."""

  cosine_similarity: float
  max_abs_diff: float
  psnr_db: float
  passed: bool


@dataclass(frozen=True)
class ProfileReport:
  """Summary of 3-step warm runtime check on TorchTPU."""

  step_latencies_sec: List[float]
  recompile_ratio: float
  cpu_fallback_count: int
  passed: bool


def compute_vector_parity(
    gpu_vals: Sequence[float],
    tpu_vals: Sequence[float],
    min_cosine: float = 0.995,
    min_psnr_db: float = 30.0,
) -> ParityMetrics:
  """Computes Cosine Similarity, Max Abs Diff, and PSNR (dB) between GPU and TPU tensors."""
  if len(gpu_vals) != len(tpu_vals) or not gpu_vals:
    raise ValueError("gpu_vals and tpu_vals must be non-empty sequences of equal length")

  dot = sum(a * b for a, b in zip(gpu_vals, tpu_vals))
  norm_a = math.sqrt(sum(a * a for a in gpu_vals))
  norm_b = math.sqrt(sum(b * b for b in tpu_vals))
  cos_sim = dot / max(1e-12, norm_a * norm_b)

  diffs = [abs(a - b) for a, b in zip(gpu_vals, tpu_vals)]
  max_abs = max(diffs)
  mse = sum(d * d for d in diffs) / len(diffs)
  peak = max(1e-6, max(abs(a) for a in gpu_vals))
  psnr = 100.0 if mse <= 1e-12 else 20.0 * math.log10(peak / math.sqrt(mse))

  passed = cos_sim >= min_cosine and psnr >= min_psnr_db
  return ParityMetrics(
      cosine_similarity=round(cos_sim, 6),
      max_abs_diff=round(max_abs, 6),
      psnr_db=round(psnr, 2),
      passed=passed,
  )


def run_three_step_warm_profile(
    step_fn: Callable[[int], None],
    cpu_fallback_count: int = 0,
) -> ProfileReport:
  """Runs 1 cold + 2 warm steps and flags runtime recompilations or CPU fallbacks."""
  latencies: List[float] = []
  for step in range(1, 4):
    t0 = time.monotonic()
    step_fn(step)
    latencies.append(round(time.monotonic() - t0, 4))

  # If step 3 is still >50% of step 1 cold compile time (and >0.2s), likely recompiling
  recompile_ratio = (
      latencies[2] / max(1e-6, latencies[0]) if latencies[0] > 0.2 else 0.0
  )
  passed = cpu_fallback_count == 0 and recompile_ratio < 0.5
  return ProfileReport(
      step_latencies_sec=latencies,
      recompile_ratio=round(recompile_ratio, 3),
      cpu_fallback_count=cpu_fallback_count,
      passed=passed,
  )
