"""Export validated CaP-X LIBERO trajectories to portable multimodal JSONL.

The collector's ``all_responses.json`` is the source of truth for a model
request.  In particular, a feedback request already contains its prior code,
environment feedback, and all images in their original order.  Reconstructing
it from individual artifacts would be both lossy and prone to double-inserting
history, so this module never does that.
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class DatasetIntegrityError(RuntimeError):
    """Raised when a collector artifact cannot reproduce the original request."""


@dataclass(frozen=True)
class ExportOptions:
    collection_root: Path
    output_dir: Path
    validation_ratio: float = 0.1
    split_seed: int = 17
    overwrite: bool = False


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _text_only_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return roles and text in a request, deliberately excluding image bytes.

    Different seeds commonly share the same natural-language/API prompt while
    having different camera frames.  This fingerprint is used for split
    isolation so that repeated prompt text cannot appear in both splits.
    """

    text_messages: list[dict[str, Any]] = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            text_messages.append({"role": message["role"], "content": content})
        else:
            text_messages.append(
                {
                    "role": message["role"],
                    "content": [
                        {"type": "text", "text": part["text"]}
                        for part in content
                        if part["type"] == "text"
                    ],
                }
            )
    return text_messages


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetIntegrityError(f"Cannot read JSON {path}: {exc}") from exc


def _messages_for_record(trial_dir: Path, record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the exact request messages saved by the collector.

    ``all_responses.json`` is written at the end of a normal trajectory.  A
    few older/single-turn runs only have ``responses_initial.json``; that is a
    safe fallback for initial-generation examples only.
    """

    all_responses_path = trial_dir / "all_responses.json"
    if all_responses_path.is_file():
        responses = _read_json(all_responses_path)
    else:
        responses_path = trial_dir / "turn_00" / "responses_initial.json"
        if not responses_path.is_file():
            raise DatasetIntegrityError(
                f"No all_responses.json or initial response artifact for {trial_dir}"
            )
        responses = _read_json(responses_path)

    if not isinstance(responses, list):
        raise DatasetIntegrityError(f"Response artifact is not a list: {trial_dir}")

    input_kind = record.get("turn", {}).get("input_kind")
    if input_kind == "initial":
        for response in responses:
            prompt = response.get("initial_prompt") if isinstance(response, dict) else None
            if isinstance(prompt, list):
                return prompt
        raise DatasetIntegrityError(f"Initial prompt absent from {trial_dir}")

    if input_kind == "feedback":
        generation = record.get("turn", {}).get("generation")
        if not isinstance(generation, int) or generation < 1:
            raise DatasetIntegrityError(f"Invalid feedback generation in {trial_dir}")
        feedback_prompts = [
            response.get("multi_turn_prompt")
            for response in responses
            if isinstance(response, dict) and isinstance(response.get("multi_turn_prompt"), list)
        ]
        if generation > len(feedback_prompts):
            raise DatasetIntegrityError(
                f"Feedback generation {generation} has no saved prompt in {trial_dir}"
            )
        return feedback_prompts[generation - 1]

    raise DatasetIntegrityError(f"Unknown input_kind {input_kind!r} in {trial_dir}")


def _validate_saved_text(
    trial_dir: Path, record: dict[str, Any], messages: list[dict[str, Any]]
) -> str:
    """Check the stored readable prompt contains every original text fragment."""

    relative = record.get("turn", {}).get("prompt_path")
    if not isinstance(relative, str):
        raise DatasetIntegrityError(f"Missing prompt_path in {trial_dir}")
    fragments: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            fragments.append(content)
        elif isinstance(content, list):
            fragments.extend(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
    candidates = [trial_dir / relative]
    # Older collection runs recorded a feedback prompt path one turn earlier
    # than the directory containing it.  The serialized all_responses request
    # remains authoritative; use this fallback only to audit the human-readable
    # prompt copy, never to rebuild model context.
    candidates.extend(sorted(trial_dir.glob("turn_*/feedback_prompt.txt")))
    candidates.extend(sorted(trial_dir.glob("turn_*/model_prompt_initial.txt")))
    seen: set[Path] = set()
    for prompt_path in candidates:
        if prompt_path in seen or not prompt_path.is_file():
            continue
        seen.add(prompt_path)
        saved = prompt_path.read_text(errors="replace")
        absent = [fragment for fragment in fragments if fragment.strip() and fragment not in saved]
        if not absent:
            return str(prompt_path.relative_to(trial_dir))
    raise DatasetIntegrityError(
        f"No saved prompt contains all original text fragments for {trial_dir}; "
        f"declared path was {relative}"
    )


def _materialize_messages(
    messages: list[dict[str, Any]], image_dir: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    """Replace OpenAI data URLs with content-addressed local PNGs."""

    exported: list[dict[str, Any]] = []
    image_hashes: list[str] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"}:
            raise DatasetIntegrityError(f"Unsupported message role {role!r}")
        if isinstance(content, str):
            exported.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise DatasetIntegrityError(f"Unsupported content type for role {role!r}")
        parts: list[dict[str, str]] = []
        for part in content:
            if not isinstance(part, dict):
                raise DatasetIntegrityError("Non-object content part")
            if part.get("type") == "text":
                parts.append({"type": "text", "text": str(part.get("text", ""))})
                continue
            if part.get("type") != "image_url":
                raise DatasetIntegrityError(f"Unsupported multimodal part type {part.get('type')!r}")
            image_url = part.get("image_url", {})
            url = image_url.get("url") if isinstance(image_url, dict) else None
            if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
                raise DatasetIntegrityError("Expected an embedded data:image URL")
            try:
                image_bytes = base64.b64decode(url.split(",", 1)[1], validate=True)
            except ValueError as exc:
                raise DatasetIntegrityError("Invalid base64 image in saved prompt") from exc
            image_hash = _sha256_bytes(image_bytes)
            destination = image_dir / f"{image_hash}.png"
            if not destination.exists():
                destination.write_bytes(image_bytes)
            image_hashes.append(image_hash)
            parts.append(
                {
                    "type": "image",
                    "path": str(Path("images") / destination.name),
                    "sha256": image_hash,
                }
            )
        exported.append({"role": role, "content": parts})
    return exported, image_hashes


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _split_components(rows: list[dict[str, Any]], ratio: float, seed: int) -> dict[str, str]:
    """Assign connected state/prompt groups to a split, preventing leakage."""

    if not 0.0 <= ratio < 1.0:
        raise ValueError("validation_ratio must be in [0, 1)")
    union_find = _UnionFind()
    for row in rows:
        union_find.union(f"state:{row['initial_state_key']}", f"prompt:{row['prompt_sha256']}")
    components: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        component = union_find.find(f"state:{row['initial_state_key']}")
        components[component].append(row)
    keys = sorted(components)
    validation_count = round(len(keys) * ratio)
    if ratio > 0 and len(keys) > 1:
        validation_count = max(1, min(len(keys) - 1, validation_count))
    ranked = sorted(
        keys,
        key=lambda key: _sha256_bytes(f"{seed}:{key}".encode()),
    )
    validation = set(ranked[:validation_count])
    return {key: ("validation" if key in validation else "train") for key in keys}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def export_libero_sft(options: ExportOptions) -> dict[str, Any]:
    """Export only accepted collector samples and return an audit manifest."""

    root = options.collection_root.expanduser().resolve()
    output_dir = options.output_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Collection root does not exist: {root}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not options.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output_dir}; use --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir()

    rows: list[dict[str, Any]] = []
    skipped = Counter()
    for record_path in sorted(root.rglob("sft_record.json")):
        record = _read_json(record_path)
        if not isinstance(record, dict):
            raise DatasetIntegrityError(f"Record is not an object: {record_path}")
        if record.get("accepted_for_sft") is not True:
            skipped["not_accepted"] += 1
            continue
        trial_dir = record_path.parent.parent
        messages = _messages_for_record(trial_dir, record)
        saved_prompt_path = _validate_saved_text(trial_dir, record, messages)
        messages, image_hashes = _materialize_messages(messages, image_dir)
        code_relative = record.get("target", {}).get("code_path")
        if not isinstance(code_relative, str):
            raise DatasetIntegrityError(f"Missing target code path in {record_path}")
        code_path = trial_dir / code_relative
        if not code_path.is_file():
            raise DatasetIntegrityError(f"Missing executed code {code_path}")
        answer = code_path.read_text()
        if not answer.strip():
            raise DatasetIntegrityError(f"Empty executed code {code_path}")
        task = record.get("task")
        if not isinstance(task, dict):
            raise DatasetIntegrityError(f"Missing task metadata in {record_path}")
        suite, task_id, seed = record.get("suite"), record.get("task_id"), record.get("seed")
        if not isinstance(suite, str) or not isinstance(task_id, int) or not isinstance(seed, int):
            raise DatasetIntegrityError(f"Invalid suite/task_id/seed in {record_path}")
        image_count = len(image_hashes)
        if image_count == 0 or image_count > 4:
            raise DatasetIntegrityError(
                f"Expected 1--4 input images (vLLM protocol limit), got {image_count} in {record_path}"
            )
        context_fingerprint = _sha256_json(messages)
        prompt_fingerprint = _sha256_json(_text_only_messages(messages))
        trajectory_id = str(trial_dir.relative_to(root))
        rows.append(
            {
                "schema_version": "capx_libero_sft_v1",
                "sample_key": _sha256_bytes(str(record_path.relative_to(root)).encode()),
                "sample_id": record.get("sample_id"),
                "trajectory_id": trajectory_id,
                "record_path": str(record_path.relative_to(root)),
                "source_collection_root": str(root),
                "teacher": record.get("teacher"),
                "teacher_model": record.get("teacher_model"),
                "task": task,
                "suite": suite,
                "task_id": task_id,
                "seed": seed,
                "trial_index": record.get("trial_index"),
                "turn_index": record.get("turn_index"),
                "generation": record.get("turn", {}).get("generation"),
                "sample_type": record.get("sample_type"),
                "initial_state_key": f"{suite}/task_{task_id:02d}/seed_{seed:04d}",
                "messages": messages,
                "answer": answer,
                "answer_sha256": _sha256_bytes(answer.encode()),
                "prompt_sha256": prompt_fingerprint,
                "context_sha256": context_fingerprint,
                "input_image_sha256": image_hashes,
                "input_image_count": image_count,
                "context_source": "all_responses.json",
                "audited_prompt_path": saved_prompt_path,
            }
        )
    if not rows:
        raise DatasetIntegrityError("No accepted_for_sft=true samples found")

    assignments = _split_components(rows, options.validation_ratio, options.split_seed)
    # Recompute roots with the same graph so every row can retain its split-group ID.
    union_find = _UnionFind()
    for row in rows:
        union_find.union(f"state:{row['initial_state_key']}", f"prompt:{row['prompt_sha256']}")
    for row in rows:
        component = union_find.find(f"state:{row['initial_state_key']}")
        row["split_group"] = component
        row["split"] = assignments[component]

    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "validation.jsonl", validation_rows)

    split_groups = defaultdict(set)
    prompts = defaultdict(set)
    states = defaultdict(set)
    for row in rows:
        split_groups[row["split_group"]].add(row["split"])
        prompts[row["prompt_sha256"]].add(row["split"])
        states[row["initial_state_key"]].add(row["split"])
    leakage = {
        "split_group_cross_split": sum(len(value) > 1 for value in split_groups.values()),
        "prompt_cross_split": sum(len(value) > 1 for value in prompts.values()),
        "initial_state_cross_split": sum(len(value) > 1 for value in states.values()),
    }
    if any(leakage.values()):
        raise DatasetIntegrityError(f"Split leakage detected: {leakage}")
    manifest = {
        "schema_version": "capx_libero_sft_manifest_v1",
        "options": {**asdict(options), "collection_root": str(root), "output_dir": str(output_dir)},
        "counts": {
            "accepted_samples": len(rows),
            "train_samples": len(train_rows),
            "validation_samples": len(validation_rows),
            "unique_trajectories": len({row["trajectory_id"] for row in rows}),
            "unique_initial_states": len(states),
            "unique_split_groups": len(split_groups),
            "unique_prompt_texts": len(prompts),
            "unique_multimodal_contexts": len({row["context_sha256"] for row in rows}),
            "unique_answers": len({row["answer_sha256"] for row in rows}),
            "unique_images": len({image for row in rows for image in row["input_image_sha256"]}),
        },
        "by_teacher": dict(sorted(Counter(row["teacher_model"] for row in rows).items())),
        "by_sample_type": dict(sorted(Counter(row["sample_type"] for row in rows).items())),
        "by_image_count": dict(sorted(Counter(row["input_image_count"] for row in rows).items())),
        "skipped": dict(skipped),
        "leakage": leakage,
        "files": {"train": "train.jsonl", "validation": "validation.jsonl", "images": "images/"},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest
