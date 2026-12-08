import re
from typing import Any, Dict, Iterable, List

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)

def _by_headings(text: str) -> List[Dict[str, str]]:
    # split into sections; keep title for downstream rerank
    parts = []
    last = 0
    current = {"section": "Document", "text": ""}
    for m in _HEADING.finditer(text):
        # flush previous
        current["text"] += text[last:m.start()]
        if current["text"].strip():
            parts.append({"section": current["section"], "text": current["text"].strip()})
        # start new
        current = {"section": m.group(2).strip(), "text": ""}
        last = m.end()
    current["text"] += text[last:]
    if current["text"].strip():
        parts.append({"section": current["section"], "text": current["text"].strip()})
    return parts

def chunk_segments(
    segments: Iterable[dict[str, Any]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[dict[str, Any]]:
    """Chunk extracted segments while preserving page/section metadata."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    output: List[dict[str, Any]] = []
    seen: set[tuple[str, object, object]] = set()
    for segment in segments:
        words = str(segment.get("text", "")).split()
        start = 0
        while start < len(words):
            end = min(len(words), start + chunk_size)
            text = " ".join(words[start:end]).strip()
            key = (text, segment.get("page"), segment.get("section"))
            if text and key not in seen:
                seen.add(key)
                output.append(
                    {
                        **{k: v for k, v in segment.items() if k != "text"},
                        "text": text,
                        "chunk_index": len(output),
                    }
                )
            if end == len(words):
                break
            start = end - overlap
    return output


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> Iterable[dict]:
    """
    Markdown-aware chunker.
    Yields dicts: {"text": ..., "section": ...}
    """
    return chunk_segments(_by_headings(text), chunk_size=chunk_size, overlap=overlap)
