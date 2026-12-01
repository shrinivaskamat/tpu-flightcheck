"""AST scanner implementing tpuport readiness rules + VEED.io Diffusion/LoRA checks."""

from __future__ import annotations

import ast
import os
import pathlib
from typing import Dict, List, Optional, Sequence

from src.rules import Finding, RULES, ScanReport

_HOST_SYNC_METHODS = frozenset({"item", "tolist", "cpu"})
_CONCAT_FUNCTIONS = frozenset({"torch.cat", "torch.concat", "torch.concatenate"})
_CUDA_ONLY_PACKAGES = frozenset({
    "fast_hadamard_transform",
    "flash_attn",
    "tilelang",
    "triton",
})
_SKIPPED_DIRS = frozenset({
    ".eggs",
    ".git",
    ".mypy_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "site-packages",
    "venv",
})


def _is_cuda_string(node: ast.AST) -> bool:
  if isinstance(node, ast.JoinedStr) and node.values:
    node = node.values[0]
  return (
      isinstance(node, ast.Constant)
      and isinstance(node.value, str)
      and (node.value == "cuda" or node.value.startswith("cuda:"))
  )


def _is_string(node: ast.AST, value: str) -> bool:
  return (
      isinstance(node, ast.Constant)
      and isinstance(node.value, str)
      and node.value == value
  )


class FlightCheckVisitor(ast.NodeVisitor):
  """Walks one Python file's AST and collects TPU-PORT-* and TPU-DIFF-* findings."""

  def __init__(self, path: str) -> None:
    self._path = path
    self._findings: List[Finding] = []
    self._aliases: Dict[str, str] = {}
    self._loop_depth = 0
    self._compile_nodes: List[ast.Call] = []
    self._checkpointing_nodes: List[ast.AST] = []

  def _add(self, rule_id: str, node: ast.AST, detail: str = "") -> None:
    spec = RULES[rule_id]
    self._findings.append(
        Finding(
            rule_id=spec.rule_id,
            name=spec.name,
            severity=spec.severity,
            path=self._path,
            line=getattr(node, "lineno", 1),
            column=getattr(node, "col_offset", 0),
            message=spec.message,
            suggested_fix=spec.suggested_fix,
            detail=detail,
            buganizer_id=spec.buganizer_id,
        )
    )

  def _resolve(self, node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
      return self._aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
      base = self._resolve(node.value)
      return f"{base}.{node.attr}" if base is not None else None
    return None

  def finalize(self) -> List[Finding]:
    """Emits module-level cross-call findings (e.g. b/581281496) and returns all findings."""
    if self._compile_nodes and self._checkpointing_nodes:
      self._add(
          "TPU-DIFF-007",
          self._compile_nodes[0],
          detail=f"(torch.compile paired with gradient_checkpointing at line {getattr(self._checkpointing_nodes[0], 'lineno', '?')})",
      )
    return list(self._findings)

  def visit_Import(self, node: ast.Import) -> None:  # pylint: disable=invalid-name
    for alias in node.names:
      if alias.asname:
        self._aliases[alias.asname] = alias.name
      if alias.name == "torch.cuda" or alias.name.startswith("torch.cuda."):
        self._add("TPU-PORT-002", node, detail=f"(imports {alias.name})")
      pkg, *_ = alias.name.partition(".")
      if pkg in _CUDA_ONLY_PACKAGES:
        self._add("TPU-PORT-004", node, detail=f"({pkg})")

  def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # pylint: disable=invalid-name
    if node.module is None or node.level > 0:
      return
    for alias in node.names:
      self._aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
      if node.module == "torch.cuda" or node.module.startswith("torch.cuda."):
        self._add("TPU-PORT-002", node, detail=f"(from {node.module} import {alias.name})")
    pkg, *_ = node.module.partition(".")
    if pkg in _CUDA_ONLY_PACKAGES:
      self._add("TPU-PORT-004", node, detail=f"({pkg})")

  def visit_Attribute(self, node: ast.Attribute) -> None:  # pylint: disable=invalid-name
    if self._resolve(node.value) == "torch.cuda":
      self._add("TPU-PORT-002", node, detail=f"(torch.cuda.{node.attr})")
    self.generic_visit(node)

  def visit_Call(self, node: ast.Call) -> None:  # pylint: disable=invalid-name
    func_name = self._resolve(node.func) or ""
    method = node.func.attr if isinstance(node.func, ast.Attribute) else ""

    # TPU-PORT-001: CUDA device literals
    if method == "cuda":
      self._add("TPU-PORT-001", node, detail="(.cuda())")
    elif (func_name == "torch.device" or method == "to") and (
        node.args and _is_cuda_string(node.args[0])
    ):
      self._add("TPU-PORT-001", node, detail="(cuda device string)")
    for kw in node.keywords:
      if kw.arg == "device" and _is_cuda_string(kw.value):
        self._add("TPU-PORT-001", node, detail='(device="cuda")')

    # TPU-PORT-003: backend="nccl"
    if method == "init_process_group" or func_name.endswith("init_process_group"):
      if node.args and _is_string(node.args[0], "nccl"):
        self._add("TPU-PORT-003", node)
      for kw in node.keywords:
        if kw.arg == "backend" and _is_string(kw.value, "nccl"):
          self._add("TPU-PORT-003", node)

    # TPU-PORT-005 & -006: Loop host sync and cat
    if self._loop_depth > 0 and method in _HOST_SYNC_METHODS and not node.args:
      self._add("TPU-PORT-005", node, detail=f"(.{method}())")
    if self._loop_depth > 0 and func_name in _CONCAT_FUNCTIONS:
      self._add("TPU-PORT-006", node)

    # Track torch.compile and gradient_checkpointing for TPU-DIFF-007 (b/581281496)
    if func_name == "torch.compile":
      self._compile_nodes.append(node)
    if method in ("enable_gradient_checkpointing", "gradient_checkpointing_enable") or (
        func_name == "torch.utils.checkpoint.checkpoint"
    ):
      self._checkpointing_nodes.append(node)

    # TPU-DIFF-008: view_as_complex in 3D RoPE
    if func_name == "torch.view_as_complex" or method == "view_as_complex":
      self._add("TPU-DIFF-008", node, detail=f"({func_name or method})")

    # TPU-DIFF-009: torch._scaled_mm (float4 fallback b/580592461)
    if func_name == "torch._scaled_mm" or method == "_scaled_mm":
      self._add("TPU-DIFF-009", node, detail=f"({func_name or method})")

    # TPU-DIFF-010: Un-cloned timestep/latent slice passed directly to a call inside loop
    if self._loop_depth > 0 and method != "clone":
      for arg in node.args:
        if isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name):
          if arg.value.id in ("timesteps", "timestep", "t", "latents", "hidden_states"):
            self._add(
                "TPU-DIFF-010",
                arg,
                detail=f"({arg.value.id}[...] passed without .clone())",
            )

    self.generic_visit(node)

  def visit_For(self, node: ast.For) -> None:  # pylint: disable=invalid-name
    self.visit(node.iter)
    self._loop_depth += 1
    self.visit(node.target)
    for stmt in node.body:
      self.visit(stmt)
    self._loop_depth -= 1
    for stmt in node.orelse:
      self.visit(stmt)

  def visit_While(self, node: ast.While) -> None:  # pylint: disable=invalid-name
    self._loop_depth += 1
    self.visit(node.test)
    for stmt in node.body:
      self.visit(stmt)
    self._loop_depth -= 1
    for stmt in node.orelse:
      self.visit(stmt)

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # pylint: disable=invalid-name
    saved = self._loop_depth
    self._loop_depth = 0
    self.generic_visit(node)
    self._loop_depth = saved


def scan_source(source: str, path: str = "<memory>") -> List[Finding]:
  tree = ast.parse(source, filename=path)
  visitor = FlightCheckVisitor(path=path)
  visitor.visit(tree)
  return visitor.finalize()


def scan_repo(root_path: str | os.PathLike[str]) -> ScanReport:
  root = pathlib.Path(root_path)
  if not root.exists():
    raise NotADirectoryError(f"Path does not exist: {root}")

  py_files: List[pathlib.Path] = []
  if root.is_file():
    py_files.append(root)
  else:
    for dirpath, dirnames, filenames in os.walk(root):
      dirnames[:] = sorted(d for d in dirnames if d not in _SKIPPED_DIRS)
      for fname in sorted(filenames):
        if fname.endswith(".py"):
          py_files.append(pathlib.Path(dirpath) / fname)

  all_findings: List[Finding] = []
  for p in py_files:
    try:
      src = p.read_text(encoding="utf-8")
      all_findings.extend(scan_source(src, path=str(p)))
    except SyntaxError:
      continue

  return ScanReport(
      root=str(root),
      files_scanned=len(py_files),
      findings=all_findings,
  )
