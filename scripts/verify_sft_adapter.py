#!/usr/bin/env python3
"""Validate a portable CaP-X PEFT final model package without starting training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from capx.sft.model_package import validate_model_package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-model-dir", type=Path, required=True)
    parser.add_argument("--base-model-path", required=True)
    args = parser.parse_args()

    report = validate_model_package(
        final_model_dir=args.final_model_dir.expanduser().resolve(),
        base_model_path=args.base_model_path,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["checks"]["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
