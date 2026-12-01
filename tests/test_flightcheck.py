"""Unit and integration tests for TorchTPU Flight-Check (tpu-flightcheck)."""

from __future__ import annotations

import unittest

from src.cli import main as cli_main
from src.profiler import compute_vector_parity, run_three_step_warm_profile
from src.scanner import scan_source


class FlightCheckTest(unittest.TestCase):

  def test_imports_tpuport_core_rules(self) -> None:
    bad_code = """
import torch
import triton
import torch.distributed as dist

dist.init_process_group(backend="nccl")
x = torch.randn(4, 4).cuda()
torch.cuda.synchronize()
for i in range(5):
    val = x.item()
    x = torch.cat([x, x], dim=0)
"""
    findings = scan_source(bad_code, "bad_llm.py")
    ids = {f.rule_id for f in findings}
    self.assertTrue(
        {"TPU-PORT-001", "TPU-PORT-002", "TPU-PORT-003", "TPU-PORT-004", "TPU-PORT-005", "TPU-PORT-006"}.issubset(ids)
    )

  def test_detects_diffusion_and_lora_hazards(self) -> None:
    bad_diffusion = """
import torch

model.enable_gradient_checkpointing()
compiled = torch.compile(model, backend="tpu")
rope = torch.view_as_complex(x)
out = torch._scaled_mm(a, b)
for i in range(10):
    step_fn(timesteps[i])
"""
    findings = scan_source(bad_diffusion, "bad_wan22_lora.py")
    ids = {f.rule_id for f in findings}
    self.assertIn("TPU-DIFF-007", ids)  # b/581281496
    self.assertIn("TPU-DIFF-008", ids)  # view_as_complex
    self.assertIn("TPU-DIFF-009", ids)  # b/580592461
    self.assertIn("TPU-DIFF-010", ids)  # uncloned slice in loop

  def test_clean_diffusion_code_passes(self) -> None:
    clean_code = """
import torch

compiled_dit = torch.compile(dit, backend="tpu")
for i in range(10):
    t = timesteps[i].clone()
    compiled_dit(t)
"""
    findings = scan_source(clean_code, "clean_wan22.py")
    self.assertEqual(findings, [])

  def test_parity_and_three_step_profiler(self) -> None:
    parity_ok = compute_vector_parity([1.0, 2.0, 3.0], [1.001, 1.999, 3.002])
    self.assertTrue(parity_ok.passed)
    self.assertGreater(parity_ok.cosine_similarity, 0.999)

    parity_bad = compute_vector_parity([1.0, 2.0, 3.0], [-1.0, 0.0, 0.0])
    self.assertFalse(parity_bad.passed)

    prof = run_three_step_warm_profile(lambda _step: None, cpu_fallback_count=0)
    self.assertTrue(prof.passed)
    self.assertEqual(len(prof.step_latencies_sec), 3)

  def test_cli_scan_passes_on_torchtpu_video_kit(self) -> None:
    exit_code = cli_main([
        "scan",
        "/google/src/cloud/shrinivaskamat/stn/configs/users/shrinivaskamat/torchtpu-video-kit/src",
        "--fail-on",
        "error",
    ])
    self.assertEqual(exit_code, 0)


if __name__ == "__main__":
  unittest.main()
