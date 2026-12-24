"""Shared MMAE sample lookup for standalone single-sample inference tools."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any
import uuid

from evaluation.mmae import DEFAULT_METADATA, load_metadata


DEFAULT_DATASET_DIR = DEFAULT_METADATA.parent


def write_json(path: Path, value: Any) -> None:
    """Atomically write a UTF-8 JSON result without importing audio dependencies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class MMAESample:
    sample_id: str
    instruction: str
    modality: str
    complexity: str
    audio_paths: tuple[Path, ...]
    raw: dict[str, Any]

    def audio(self, index: int) -> Path:
        if not 1 <= index <= len(self.audio_paths):
            raise ValueError(
                f"MMAE id {self.sample_id} has {len(self.audio_paths)} audio input(s); "
                f"--audio-index/--reference-audio-index must be between 1 and {len(self.audio_paths)}"
            )
        return self.audio_paths[index - 1]


def load_sample(dataset_dir: Path, sample_id: str) -> MMAESample:
    """Load one exact metadata row and resolve all of its input audio paths."""
    root = dataset_dir.expanduser().resolve()
    metadata = root / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"MMAE metadata does not exist: {metadata}")
    _, items = load_metadata(metadata)
    item = next((value for value in items if value["raw"]["id"] == sample_id), None)
    if item is None:
        raise ValueError(f"MMAE id is absent from metadata: {sample_id}")

    paths = []
    for value in item["audio_files"]:
        path = Path(value)
        resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"MMAE input audio is missing: {resolved}")
        paths.append(resolved)
    if not paths:
        raise ValueError(f"MMAE id {sample_id} has no audio inputs")

    raw = item["raw"]
    return MMAESample(
        sample_id=sample_id,
        instruction=raw.get("instruction", "").strip(),
        modality=raw.get("modality", "").strip(),
        complexity=raw.get("complexity", "").strip(),
        audio_paths=tuple(paths),
        raw=dict(raw),
    )
