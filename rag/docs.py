"""Load the sample documents from data/docs."""

from pathlib import Path

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


def body_text(text):
    """Document text without the sample-data header line and the title line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith("Sample document"):
        lines = lines[1:]
    if lines and "." not in lines[0] and len(lines[0]) < 60:
        lines = lines[1:]
    return " ".join(lines)


def load_docs(docs_dir=None):
    """Load every .txt file in the docs dir, sorted by filename.

    Returns a list of dicts with keys "id", "title", and "text". The title
    is the first heading line after the sample-data header.
    """
    docs_dir = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
    docs = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = lines[1] if len(lines) > 1 else path.stem
        docs.append({"id": path.stem, "title": title, "text": text})
    return docs
