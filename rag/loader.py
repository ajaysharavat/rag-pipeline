from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    record_label: str
    text: str
    content_hash: str
    metadata: dict[str, str]


def _safe_name(name: str) -> bool:
    return bool(name) and Path(name).name == name and "\x00" not in name


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_markdown(text: str, max_chars: int = 1200) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    chars = 0
    in_fence = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        heading = not in_fence and re.match(r"^#{1,6}\s+", stripped)
        if heading and current:
            chunk = "\n".join(current).strip()
            if chunk:
                chunks.append(chunk)
            current = []
            chars = 0
        if chars + len(line) + 1 > max_chars and current:
            chunk = "\n".join(current).strip()
            if chunk:
                chunks.append(chunk)
            current = []
            chars = 0
        current.append(line)
        chars += len(line) + 1

    if current:
        chunk = "\n".join(current).strip()
        if chunk:
            chunks.append(chunk)
    return chunks or ([] if not text.strip() else [text.strip()])


def _json_items(value: object, prefix: str = "") -> list[str]:
    if isinstance(value, list):
        items: list[str] = []
        for index, item in enumerate(value):
            label = f"{prefix}[{index}]"
            if isinstance(item, (dict, list)):
                items.extend(_json_items(item, label))
            else:
                items.append(f"{label}: {item}")
        return items
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, (dict, list)):
                items.extend(_json_items(item, label))
            else:
                items.append(f"{label}: {item}")
        return items
    return [f"{prefix}: {value}" if prefix else str(value)]


def load_documents(
    root: str | Path,
    *,
    include_pdf: bool = False,
) -> list[DocumentChunk]:
    root_path = Path(root)
    if not root_path.exists():
        return []

    chunks: list[DocumentChunk] = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or not _safe_name(path.name):
            continue
        suffix = path.suffix.lower()
        if suffix not in {".json", ".md", ".pdf"}:
            continue
        if suffix == ".pdf" and not include_pdf:
            continue

        relative = path.relative_to(root_path).as_posix()
        parts: list[str] = []
        if suffix == ".json":
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid JSON in {relative}: {exc}") from exc
            parts = _json_items(value)
        elif suffix == ".md":
            text = path.read_text(encoding="utf-8")
            parts = _split_markdown(text)
        else:
            try:
                import pypdf
            except ImportError as exc:
                raise RuntimeError("PDF support requires pypdf") from exc
            reader = pypdf.PdfReader(str(path))
            parts = [page.extract_text() or "" for page in reader.pages]

        for index, part in enumerate(parts):
            text = part.strip()
            if not text:
                continue
            chunks.append(
                DocumentChunk(
                    source=relative,
                    record_label=f"{relative}#{index + 1}",
                    text=text,
                    content_hash=_hash_text(text),
                    metadata={"source": relative, "record": str(index + 1)},
                )
            )
    return chunks
