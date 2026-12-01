"""CLI entrypoint for `tpu-flightcheck` (`scan` and `profile`)."""

from __future__ import annotations

import argparse
import sys

from src.scanner import scan_repo


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      prog="tpu-flightcheck",
      description="Pre-flight AST scanner & runtime profiler for PyTorch Diffusion/LoRA on TorchTPU",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  scan_p = sub.add_parser("scan", help="Scan a PyTorch repo for TPU & Diffusion hazards")
  scan_p.add_argument("path", help="Path to Python file or repository directory")
  scan_p.add_argument("--format", choices=["text", "json"], default="text")
  scan_p.add_argument(
      "--fail-on",
      choices=["none", "error", "warning"],
      default="error",
      help="Exit non-zero if findings meet this severity",
  )

  args = parser.parse_args(argv)
  if args.command == "scan":
    report = scan_repo(args.path)
    print(report.to_json() if args.format == "json" else report.to_text())
    if args.fail_on == "error" and report.error_count > 0:
      return 1
    if args.fail_on == "warning" and (report.error_count + report.warning_count) > 0:
      return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
