"""Portable PEFT model-package helpers for CaP-X SFT.

The final model package is intentionally independent from a simulator and from
any future RL implementation.  It contains the original PEFT adapter, the
actual Processor artifacts produced by ``save_pretrained()``, and a manifest
that binds them to the base-model and data/protocol used during training.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path
from typing import Any


MODEL_PACKAGE_VERSION = "1.0"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one file without loading it all at once."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hashes(directory: Path) -> dict[str, str]:
    """Hash the concrete files emitted by ``save_pretrained()``.

    Transformers models do not all store a chat template in a standalone
    ``chat_template.json``.  Keeping the complete file list makes the package
    portable without assuming a particular Processor file layout.
    """

    if not directory.is_dir():
        raise FileNotFoundError(f"Expected directory does not exist: {directory}")
    return {
        str(path.relative_to(directory)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def hash_file_mapping(mapping: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(mapping, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _chat_template_value(processor: Any) -> tuple[Any | None, str | None]:
    """Read the template from the loaded Processor rather than a filename."""

    for owner_name, owner in (("processor", processor), ("tokenizer", getattr(processor, "tokenizer", None))):
        value = getattr(owner, "chat_template", None)
        if value is not None:
            return value, owner_name
    return None, None


def _git_provenance(repo_dir: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", "-C", str(repo_dir), *args],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip() or None

    status = run("status", "--porcelain")
    return {
        "training_code_commit": run("rev-parse", "HEAD"),
        "training_code_dirty": bool(status) if status is not None else None,
    }


def _installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("torch", "transformers", "peft"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _normalise_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalise_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalise_json(item) for item in value]
    if hasattr(value, "value"):
        return _normalise_json(value.value)
    if isinstance(value, Path):
        return str(value)
    try:
        json.dumps(value)
    except TypeError:
        return str(value)
    return value


def save_final_model_package(
    *,
    model: Any,
    processor: Any,
    final_model_dir: Path,
    base_model_path: str,
    dataset_dir: Path,
    training_config: dict[str, Any],
    repo_dir: Path,
    max_context_tokens: int,
    max_images_per_prompt: int = 4,
) -> dict[str, Any]:
    """Save a PEFT final model package and its reproducibility manifest.

    ``final_model_dir`` is deliberately distinct from Trainer checkpoints:
    it is sufficient for inference or initializing a later training stage, but
    intentionally excludes optimizer/scheduler state.
    """

    final_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_model_dir, safe_serialization=True)

    processor_dir = final_model_dir / "processor"
    processor.save_pretrained(processor_dir)
    processor_files = file_hashes(processor_dir)
    processor_hash = hash_file_mapping(processor_files)

    template, template_source = _chat_template_value(processor)
    chat_template_hash = _json_hash(template) if template is not None else None

    base_dir = Path(base_model_path).expanduser().resolve()
    base_config_path = base_dir / "config.json"
    if not base_config_path.is_file():
        raise FileNotFoundError(
            f"Base model config is required for a portable package: {base_config_path}"
        )
    base_config = _read_json(base_config_path)
    dataset_manifest = dataset_dir / "manifest.json"

    peft_config = getattr(model, "peft_config", {}).get("default")
    if peft_config is None:
        raise ValueError("Expected a PEFT model with a default adapter")
    lora_config = _normalise_json(peft_config.to_dict())

    manifest: dict[str, Any] = {
        "model_package_version": MODEL_PACKAGE_VERSION,
        "base_model_source": str(base_dir),
        # Local model directories commonly have no immutable Hub revision.  A
        # null revision is explicit; config hash remains the verification key.
        "base_model_revision": base_config.get("_commit_hash"),
        "base_model_config_hash": sha256_file(base_config_path),
        "base_model_model_type": base_config.get("model_type"),
        "base_model_architectures": base_config.get("architectures"),
        "processor_hash": processor_hash,
        "processor_files": processor_files,
        "chat_template_hash": chat_template_hash,
        "chat_template_source": template_source,
        "dataset_manifest_hash": sha256_file(dataset_manifest) if dataset_manifest.is_file() else None,
        "dataset_schema_version": (
            _read_json(dataset_manifest).get("schema_version") if dataset_manifest.is_file() else None
        ),
        "training_config_hash": _json_hash(_normalise_json(training_config)),
        "training_config": _normalise_json(training_config),
        "lora_config": lora_config,
        "multimodal_protocol": {
            "chat_template": "processor.apply_chat_template",
            "max_context_tokens": max_context_tokens,
            "max_images_per_prompt": max_images_per_prompt,
            "image_order": "request-message order",
        },
        "library_versions": _installed_versions(),
        **_git_provenance(repo_dir),
    }
    (final_model_dir / "model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def validate_model_package(
    *,
    final_model_dir: Path,
    base_model_path: str,
) -> dict[str, Any]:
    """Validate package provenance without loading the multi-billion-parameter model."""

    manifest_path = final_model_dir / "model_manifest.json"
    adapter_config_path = final_model_dir / "adapter_config.json"
    processor_dir = final_model_dir / "processor"
    manifest = _read_json(manifest_path)
    adapter_config = _read_json(adapter_config_path)
    base_config_path = Path(base_model_path).expanduser().resolve() / "config.json"

    checks = {
        "adapter_weights_present": (final_model_dir / "adapter_model.safetensors").is_file(),
        "base_model_config_hash_matches": (
            base_config_path.is_file()
            and manifest.get("base_model_config_hash") == sha256_file(base_config_path)
        ),
        "processor_hash_matches": (
            processor_dir.is_dir()
            and manifest.get("processor_hash") == hash_file_mapping(file_hashes(processor_dir))
        ),
        "adapter_base_model_declared": adapter_config.get("base_model_name_or_path"),
        "adapter_rank": adapter_config.get("r"),
        "adapter_alpha": adapter_config.get("lora_alpha"),
    }
    checks["valid"] = all(
        bool(checks[name])
        for name in ("adapter_weights_present", "base_model_config_hash_matches", "processor_hash_matches")
    )
    return {
        "final_model_dir": str(final_model_dir.resolve()),
        "base_model_path": str(Path(base_model_path).expanduser().resolve()),
        "model_package_version": manifest.get("model_package_version"),
        "checks": checks,
    }
