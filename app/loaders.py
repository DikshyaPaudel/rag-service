"""Turn a file into chunks of the same shape: section, page, content."""
import re
from collections import Counter
from pathlib import Path

HEADING = re.compile(r"^#{1,6}\s+(.*)")
# A Markdown table, together with its "Table N ..." caption if it has one
TABLE = re.compile(
    r"(?:^[ \t*_]*Table[ \t]+\d+[^\n]*\n\s*)?(?:^\|[^\n]*(?:\n|$))+", re.MULTILINE
)
SKIP = ("references", "bibliography")


def split(text, size=800, overlap=100):
    """Split long text, preferring paragraph, line or sentence ends."""
    pieces = []
    while len(text) > size:
        cut = size
        for mark in ("\n\n", "\n", ". ", " "):
            found = text.rfind(mark, size // 2, size)
            if found != -1:
                cut = found + len(mark)
                break
        pieces.append(text[:cut].strip())
        text = text[cut - overlap:]
    pieces.append(text.strip())
    return [p for p in pieces if p]


def split_table(table, size=2000):
    """Keep a table whole. A very large one is split by rows, repeating the header."""
    lines = [l for l in table.splitlines() if l.strip()]
    first_row = next(i for i, l in enumerate(lines) if l.startswith("|"))
    head, rows = lines[:first_row + 2], lines[first_row + 2:]
    pieces, current = [], []
    for row in rows:
        if current and len("\n".join(head + current + [row])) > size:
            pieces.append("\n".join(head + current))
            current = []
        current.append(row)
    pieces.append("\n".join(head + current))
    return pieces


def by_headings(pages):
    """pages: list of (page_number, markdown). Sections can continue across pages."""
    title, lines, start = "Front matter", [], None

    def flush():
        if title.lower() in SKIP:
            return
        body = "\n".join(lines)
        for match in TABLE.finditer(body):
            table = match.group().strip()
            caption = table.splitlines()[0].strip("*_ ")
            name = title if caption.startswith("|") else caption
            for piece in split_table(table):
                yield {"section": name, "page": start, "content": f"{name}\n{piece}"}
        for piece in split(TABLE.sub("\n", body).strip()):
            yield {"section": title, "page": start, "content": f"{title}\n{piece}"}

    for number, text in pages:
        if not lines:
            start = number
        for line in text.splitlines():
            match = HEADING.match(line)
            if match:
                yield from flush()
                title, lines, start = match.group(1).strip("* "), [], number
            else:
                lines.append(line)
    yield from flush()


def remove_repeated_lines(pages):
    """Drop running headers, footers and page numbers that repeat across pages."""
    def key(line):
        return re.sub(r"\d+", "#", line.strip())

    seen = Counter()
    for _, text in pages:
        seen.update({key(l) for l in text.splitlines() if l.strip()})

    def keep(line):
        if line.startswith(("|", "#")) or not line.strip():
            return True
        return seen[key(line)] < 3

    return [(n, "\n".join(l for l in text.splitlines() if keep(l))) for n, text in pages]


def load_text(path):
    return list(by_headings([(None, path.read_text(encoding="utf-8"))]))


def load_pdf(path):
    import pymupdf4llm

    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    pages = [(n, p["text"]) for n, p in enumerate(pages, 1)]
    return list(by_headings(remove_repeated_lines(pages)))


LOADERS = {".md": load_text, ".txt": load_text, ".pdf": load_pdf}


def load(path):
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return loader(path)