"""fs_tools.py - Milestone 1 file system utilities for listing and reading company documents."""
from pathlib import Path
import re
from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".txt", ".docx", ".pdf"}


def list_company_documents(root_dir: str | Path) -> list[Path]:
    """Recursively discover all supported documents sorted deterministically by path."""
    base = Path(root_dir)
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Document directory not found: {base}")
    return sorted(
        p for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def read_text_file(path: str | Path) -> str:
    """Read UTF-8 Markdown or plain text files."""
    return Path(path).read_text(encoding="utf-8")


def read_docx_file(path: str | Path) -> str:
    """Extract DOCX paragraphs and tables in document order as structured Markdown."""
    doc = Document(str(path))
    blocks: list[str] = []
    for block in doc.iter_inner_content():
        if block.__class__.__name__ == "Paragraph":
            text = block.text.strip()
            if not text:
                continue
            style_name = block.style.name if block.style is not None else ""
            heading_match = re.match(r"Heading (\d)", style_name)
            if style_name == "Title":
                blocks.append(f"# {text}")
            elif heading_match:
                level = int(heading_match.group(1)) + 1
                blocks.append(f"{'#' * level} {text}")
            else:
                blocks.append(text)
        else:
            # Preserve entire table as a single Markdown block
            rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in block.rows]
            if not rows:
                continue
            header = "| " + " | ".join(rows[0]) + " |"
            sep = "|" + "|".join([" --- "] * len(rows[0])) + "|"
            body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
            blocks.append("\n".join([header, sep, *body]))
    return "\n\n".join(blocks)


def read_pdf_file(path: str | Path) -> str:
    """Extract PDF text and reconstruct Markdown heading markers for numbered sections."""
    reader = PdfReader(str(path))
    raw_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    lines_out: list[str] = []
    seen_title = False
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            lines_out.append("")
            continue
        sec_match = re.match(r"^(\d+(?:\.\d+)*)\.\s+([A-Z][^.]{2,70})$", line)
        if not seen_title:
            lines_out.append(f"# {line}")
            seen_title = True
        elif sec_match:
            depth = sec_match.group(1).count(".") + 2
            lines_out.append(f"\n{'#' * depth} {sec_match.group(2)}")
        else:
            lines_out.append(line)
    return "\n".join(lines_out)


def load_document_content(path: str | Path) -> str:
    """Dispatch document loading based on file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".md", ".txt"}:
        return read_text_file(p)
    if ext == ".docx":
        return read_docx_file(p)
    if ext == ".pdf":
        return read_pdf_file(p)
    raise ValueError(f"Unsupported file extension: {ext}")
