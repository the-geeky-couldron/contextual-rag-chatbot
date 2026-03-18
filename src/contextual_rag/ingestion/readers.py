from __future__ import annotations

import importlib
import io
import re
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from urllib.parse import urlparse

from contextual_rag.domain.models import DocumentContent
from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import normalize_whitespace, sha1_text

pytesseract = importlib.import_module("pytesseract")
docx_module = importlib.import_module("docx")
WordDocument = docx_module.Document
pil_image_module = importlib.import_module("PIL.Image")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}


class BaseDocumentReader(ABC):
    def __init__(self) -> None:
        self._logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def supports(self, path: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def read(self, path: Path) -> DocumentContent:
        raise NotImplementedError

    def _ocr_image_bytes(self, image_bytes: bytes, source: str) -> str:
        self._logger.info("Running OCR for %s", source)
        with pil_image_module.open(io.BytesIO(image_bytes)) as image:
            return normalize_whitespace(pytesseract.image_to_string(image))

    def _ocr_image_path(self, path: Path) -> str:
        self._logger.info("Running OCR for image file %s", path)
        with pil_image_module.open(path) as image:
            return normalize_whitespace(pytesseract.image_to_string(image))


class MarkdownReader(BaseDocumentReader):
    IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".md"

    def read(self, path: Path) -> DocumentContent:
        self._logger.info("Reading markdown document %s", path)
        raw_text = path.read_text(encoding="utf-8")
        markdown_text = self._strip_markdown_syntax(raw_text)
        image_text = self._extract_markdown_image_text(raw_text, path.parent)
        return DocumentContent(
            sha1_text(str(path.resolve())),
            str(path.resolve()),
            path.stem,
            normalize_whitespace(markdown_text),
            image_text,
        )

    def _extract_markdown_image_text(self, markdown: str, base_dir: Path) -> str:
        collected: list[str] = []
        for match in self.IMAGE_PATTERN.finditer(markdown):
            target = match.group(1).strip()
            parsed = urlparse(target)
            if parsed.scheme in {"http", "https"}:
                self._logger.info("Skipping remote markdown image %s", target)
                continue
            image_path = (base_dir / target).resolve()
            if image_path.exists() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                ocr_text = self._ocr_image_path(image_path)
                if ocr_text:
                    collected.append(ocr_text)
        return normalize_whitespace(" ".join(collected))

    def _strip_markdown_syntax(self, markdown: str) -> str:
        text = re.sub(self.IMAGE_PATTERN, " ", markdown)
        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
        text = re.sub(r"`{1,3}([^`]*)`{1,3}", r"\1", text)
        text = re.sub(r"^[>#\-*+]+", " ", text, flags=re.MULTILINE)
        text = text.replace("|", " ")
        return text


class DocxReader(BaseDocumentReader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".docx"

    def read(self, path: Path) -> DocumentContent:
        self._logger.info("Reading docx document %s", path)
        document = WordDocument(path)
        paragraph_text = [
            paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
        ]
        table_text: list[str] = []
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        table_text.append(cell.text)
        image_text = self._extract_docx_image_text(path)
        combined_text = normalize_whitespace(" ".join(paragraph_text + table_text))
        return DocumentContent(
            sha1_text(str(path.resolve())),
            str(path.resolve()),
            path.stem,
            combined_text,
            image_text,
        )

    def _extract_docx_image_text(self, path: Path) -> str:
        collected: list[str] = []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.startswith("word/media/"):
                    continue
                image_bytes = archive.read(name)
                ocr_text = self._ocr_image_bytes(image_bytes, f"{path.name}:{name}")
                if ocr_text:
                    collected.append(ocr_text)
        return normalize_whitespace(" ".join(collected))


class ImageReader(BaseDocumentReader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in IMAGE_SUFFIXES

    def read(self, path: Path) -> DocumentContent:
        self._logger.info("Reading standalone image document %s", path)
        ocr_text = self._ocr_image_path(path)
        return DocumentContent(
            sha1_text(str(path.resolve())),
            str(path.resolve()),
            path.stem,
            ocr_text,
            ocr_text,
        )


class DocumentReaderRegistry:
    def __init__(self) -> None:
        self._readers: list[BaseDocumentReader] = [MarkdownReader(), DocxReader(), ImageReader()]
        self._logger = get_logger(self.__class__.__name__)

    def supports(self, path: Path) -> bool:
        return any(reader.supports(path) for reader in self._readers)

    def read(self, path: Path) -> DocumentContent:
        for reader in self._readers:
            if reader.supports(path):
                self._logger.info("Selected reader %s for %s", reader.__class__.__name__, path)
                return reader.read(path)
        raise ValueError(f"Unsupported file type: {path}")
