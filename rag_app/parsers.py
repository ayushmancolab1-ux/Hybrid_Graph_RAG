from __future__ import annotations

import re
from pathlib import Path

import docx2txt
from pypdf import PdfReader

from rag_app.logging_utils import get_logger

logger = get_logger("rag_app.parsers")


def read_document(path: Path) -> str:
    ext = path.suffix.lower()
    logger.info("Reading document via fallback parser: path=%s ext=%s", path.name, ext)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext in {".docx", ".doc"}:
        return docx2txt.process(str(path))
    if ext in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    text = _read_with_docling(path)
    if text.strip():
        return text
    return path.read_text(encoding="utf-8", errors="ignore")


def read_document_docling_first(path: Path) -> str:
    logger.info("Attempting Docling parse: path=%s", path.name)
    text = _read_with_docling(path)
    if text.strip():
        logger.info("Docling parse succeeded: path=%s chars=%s", path.name, len(text))
        return text
    logger.warning("Docling parse unavailable/failed, using fallback parser: path=%s", path.name)
    return read_document(path)


def split_into_sections(text: str) -> list[tuple[str, str, str | None]]:
    lines = text.splitlines()
    sections: list[tuple[str, str, str | None]] = []

    current_title = "Document Overview"
    parent_title: str | None = None
    buffer: list[str] = []

    for line in lines:
        match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if match:
            if buffer:
                sections.append((current_title, "\n".join(buffer).strip(), parent_title))
                buffer = []

            level = len(match.group(1))
            title = match.group(2).strip() or current_title
            if level <= 2:
                parent_title = None
            else:
                parent_title = current_title
            current_title = title
            continue

        buffer.append(line)

    if buffer:
        sections.append((current_title, "\n".join(buffer).strip(), parent_title))

    # If no headings were detected, derive pseudo sections from paragraphs.
    if len(sections) == 1 and sections[0][0] == "Document Overview":
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        sections = []
        for idx, para in enumerate(paras, start=1):
            sections.append((f"Paragraph {idx}", para, None))

    return [(s, c, p) for s, c, p in sections if c]


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - chunk_overlap)
    return chunks


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    logger.info("PDF extracted: path=%s pages=%s", path.name, len(pages))
    return "\n".join(pages)


def _read_with_docling(path: Path) -> str:
    try:
        from docling.document_converter import DocumentConverter
    except Exception:
        return ""

    try:
        converter = DocumentConverter()
        result = converter.convert(str(path))
    except Exception:
        return ""

    # Docling API can vary across versions. Try likely methods safely.
    doc = getattr(result, "document", None)
    if doc is not None:
        for attr in ("export_to_markdown", "to_markdown"):
            fn = getattr(doc, attr, None)
            if callable(fn):
                try:
                    return str(fn())
                except Exception:
                    pass

    for attr in ("markdown", "text"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value.strip():
            return value

    return ""
