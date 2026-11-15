#!/usr/bin/env python3
"""Export accepted CaP-X LIBERO SFT records to a portable multimodal JSONL set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from capx.sft.libero_dataset import ExportOptions, export_libero_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-root", type=Path, default=Path("outputs/sft_collections/libero_v0"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sft_datasets/libero_v0"))
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = export_libero_sft(
        ExportOptions(
            collection_root=args.collection_root,
            output_dir=args.output_dir,
            validation_ratio=args.validation_ratio,
            split_seed=args.split_seed,
            overwrite=args.overwrite,
        )
    )
    print(json.dumps(manifest["counts"], indent=2, ensure_ascii=False))
    print(f"Wrote dataset manifest to {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
