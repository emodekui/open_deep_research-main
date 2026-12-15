"""Safe extraction and chunking for uploaded research documents."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path
from typing import Any

import pymupdf


MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000
MAX_PDF_PAGES = 500
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 180
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx"}


class DocumentError(ValueError):
    """Raised when an uploaded document cannot be safely indexed."""


def safe_filename(filename: str) -> str:
    normalized = filename.replace("\\", "/")
    return Path(normalized).name or "uploaded-document"


def _split_text(text: str) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n\n", start + CHUNK_SIZE // 2, end), text.rfind("。", start + CHUNK_SIZE // 2, end))
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def _pdf_pages(content: bytes) -> list[tuple[int | None, str]]:
    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if document.page_count > MAX_PDF_PAGES:
                raise DocumentError(f"PDF 页数超过限制（{MAX_PDF_PAGES} 页）。")
            pages = [(index + 1, page.get_text("text")) for index, page in enumerate(document)]
    except DocumentError:
        raise
    except Exception as error:
        raise DocumentError("PDF 无法读取，请确认文件未加密且格式完整。") from error
    return pages


def _docx_text(content: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            try:
                document_info = archive.getinfo("word/document.xml")
            except KeyError as error:
                raise DocumentError("DOCX 文件缺少正文内容。") from error
            if document_info.file_size > MAX_EXTRACTED_CHARS * 4:
                raise DocumentError("DOCX 正文超过提取大小限制。")
            root = ElementTree.fromstring(archive.read(document_info))
    except DocumentError:
        raise
    except (zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise DocumentError("DOCX 文件格式不完整。") from error
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(f"{namespace}p"):
        value = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
        if value.strip():
            paragraphs.append(value)
    return "\n\n".join(paragraphs)


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def extract_document(filename: str, content: bytes) -> dict[str, Any]:
    display_name = safe_filename(filename)
    suffix = Path(display_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise DocumentError("支持的格式为 PDF、DOCX、TXT 和 Markdown。")
    if not content:
        raise DocumentError("文件内容为空。")
    if len(content) > MAX_FILE_BYTES:
        raise DocumentError("单个文件大小不能超过 20 MB。")

    if suffix == ".pdf":
        pages = _pdf_pages(content)
        media_type = "application/pdf"
    elif suffix == ".docx":
        pages = [(None, _docx_text(content))]
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        pages = [(None, _decode_text(content))]
        media_type = "text/markdown" if suffix in {".md", ".markdown"} else "text/plain"

    chunks: list[dict[str, Any]] = []
    extracted_chars = 0
    for page_number, text in pages:
        extracted_chars += len(text)
        if extracted_chars > MAX_EXTRACTED_CHARS:
            raise DocumentError("提取文本超过 2,000,000 字符限制。")
        chunks.extend(
            {"page_number": page_number, "content": chunk}
            for chunk in _split_text(text)
        )
    if not chunks:
        raise DocumentError("文件中没有可检索的文本；扫描版 PDF 暂不支持 OCR。")
    return {
        "filename": display_name,
        "media_type": media_type,
        "size_bytes": len(content),
        "chunks": chunks,
    }
