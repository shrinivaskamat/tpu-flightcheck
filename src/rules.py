"""Rule catalog and findings data types (incorporating tpuport TPU-PORT-001..006 + Diffusion/LoRA rules)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import Dict, List


class Severity(str, Enum):
  ERROR = "ERROR"
  WARNING = "WARNING"


@dataclass(frozen=True)
class RuleSpec:
  rule_id: str
  name: str
  severity: Severity
  message: str
  suggested_fix: str
  buganizer_id: str = ""


@dataclass(frozen=True)
class Finding:
  rule_id: str
  name: str
  severity: Severity
  path: str
  line: int
  column: int
  message: str
  suggested_fix: str
  detail: str = ""
  buganizer_id: str = ""

  def to_dict(self) -> Dict[str, object]:
    return {
        "rule_id": self.rule_id,
        "name": self.name,
        "severity": self.severity.value,
        "path": self.path,
        "line": self.line,
        "column": self.column,
        "message": self.message,
        "detail": self.detail,
        "suggested_fix": self.suggested_fix,
        "buganizer_id": self.buganizer_id,
    }


RULES: Dict[str, RuleSpec] = {
    # --- Imported from //cloud/consulting/gsd/fde/tpuport/scan/rules.textproto ---
    "TPU-PORT-001": RuleSpec(
        rule_id="TPU-PORT-001",
        name="cuda-device",
        severity=Severity.ERROR,
        message="Hardcoded CUDA device literal ('cuda' / .cuda()).",
        suggested_fix="Use torch.device('tpu') or torch.accelerator.current_accelerator().",
    ),
    "TPU-PORT-002": RuleSpec(
        rule_id="TPU-PORT-002",
        name="cuda-api",
        severity=Severity.ERROR,
        message="torch.cuda.* API call or import.",
        suggested_fix="Replace with torch.accelerator.* (is_available, synchronize, device_count) or torch.amp.autocast('tpu', dtype=torch.bfloat16).",
    ),
    "TPU-PORT-003": RuleSpec(
        rule_id="TPU-PORT-003",
        name="nccl-backend",
        severity=Severity.ERROR,
        message="Distributed process group initialized with backend='nccl'.",
        suggested_fix="Use backend='tpu' (PJRT/XLA distributed runtime) instead of 'nccl'.",
    ),
    "TPU-PORT-004": RuleSpec(
        rule_id="TPU-PORT-004",
        name="cuda-only-package",
        severity=Severity.ERROR,
        message="CUDA-only kernel package imported (triton / flash_attn / tilelang / fast_hadamard_transform).",
        suggested_fix="Use torch.nn.functional.scaled_dot_product_attention (lowers to native FlashAttention on torch_tpu) or Pallas.",
    ),
    "TPU-PORT-005": RuleSpec(
        rule_id="TPU-PORT-005",
        name="host-sync-in-loop",
        severity=Severity.WARNING,
        message="Host synchronization (.item(), .tolist(), .cpu()) inside a loop.",
        suggested_fix="Accumulate tensors on TPU and call .item()/.cpu() once outside the loop.",
    ),
    "TPU-PORT-006": RuleSpec(
        rule_id="TPU-PORT-006",
        name="cat-in-loop",
        severity=Severity.WARNING,
        message="torch.cat inside a loop causes per-step XLA recompilations if shape grows.",
        suggested_fix="Pre-allocate a fixed-shape buffer or use static shape buckets.",
    ),
    # --- New VEED.io / GenMedia Diffusion & LoRA Flight-Check Rules ---
    "TPU-DIFF-007": RuleSpec(
        rule_id="TPU-DIFF-007",
        name="gradient-checkpointing-with-compile",
        severity=Severity.ERROR,
        message="gradient_checkpointing combined with torch.compile in the same training module.",
        suggested_fix="Compile forward-only: torch.compile(dit, backend='tpu') with gradient_checkpointing disabled, and run loss/.backward() in eager mode.",
        buganizer_id="b/581281496",
    ),
    "TPU-DIFF-008": RuleSpec(
        rule_id="TPU-DIFF-008",
        name="view-as-complex-3d-rope",
        severity=Severity.WARNING,
        message="torch.view_as_complex detected (common in 3D RoPE for Wan 2.2 / FLUX / LTX-2).",
        suggested_fix="Replace complex64 view_as_complex with real-valued even/odd cos/sin rotation (rotate_half_real_rope).",
        buganizer_id="b/571181604",
    ),
    "TPU-DIFF-009": RuleSpec(
        rule_id="TPU-DIFF-009",
        name="float4-scaled-mm",
        severity=Severity.WARNING,
        message="torch._scaled_mm detected (float4 quantized matmul falls back to CPU on TorchTPU).",
        suggested_fix="Use torch.bfloat16 or W8A8 int8 quantization supported natively on TPU v6e/v7x.",
        buganizer_id="b/580592461",
    ),
    "TPU-DIFF-010": RuleSpec(
        rule_id="TPU-DIFF-010",
        name="uncloned-slice-in-loop",
        severity=Severity.WARNING,
        message="Indexed/sliced tensor view in loop without .clone() can trigger XLA dynamic-view aliasing recompiles.",
        suggested_fix="Call .clone() on sliced timestep/latent views (e.g., timesteps[i].clone()) or use ZeroRecompileShapeBucketer.",
        buganizer_id="b/571181604",
    ),
}


@dataclass
class ScanReport:
  root: str
  files_scanned: int
  findings: List[Finding]

  @property
  def error_count(self) -> int:
    return sum(1 for f in self.findings if f.severity == Severity.ERROR)

  @property
  def warning_count(self) -> int:
    return sum(1 for f in self.findings if f.severity == Severity.WARNING)

  def to_json(self) -> str:
    return json.dumps(
        {
            "root": self.root,
            "files_scanned": self.files_scanned,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "findings": [f.to_dict() for f in self.findings],
        },
        indent=2,
    )

  def to_text(self) -> str:
    lines = [
        f"TorchTPU Flight-Check Scan: {self.root}",
        f"Files scanned: {self.files_scanned} | Errors: {self.error_count} | Warnings: {self.warning_count}",
    ]
    for f in self.findings:
      bug = f" [{f.buganizer_id}]" if f.buganizer_id else ""
      lines.append(
          f"  [{f.severity.value}] {f.rule_id} ({f.name}){bug} "
          f"{f.path}:{f.line}:{f.column} - {f.message} {f.detail}".strip()
      )
      lines.append(f"      Fix: {f.suggested_fix}")
    return "\n".join(lines)
