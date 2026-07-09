"""
Document loader — reads PDF, HTML, and Markdown files and extracts raw text.
Each loader function returns a single string of clean text per document.
"""

import os
from pypdf import PdfReader
from bs4 import BeautifulSoup
import markdown as md_lib


def load_pdf(filepath: str) -> str:
    """Extract text from a PDF, page by page, and join into one string."""
    reader = PdfReader(filepath)
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def load_html(filepath: str) -> str:
    """Extract visible text from an HTML file, stripping tags."""
    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    # get_text with a separator keeps paragraphs from running together
    return soup.get_text(separator="\n", strip=True)


def load_markdown(filepath: str) -> str:
    """Convert Markdown to HTML, then strip tags to get clean plain text."""
    with open(filepath, "r", encoding="utf-8") as f:
        raw_md = f.read()
    html = md_lib.markdown(raw_md)
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator="\n", strip=True)


def load_document(filepath: str) -> str:
    """
    Dispatch to the correct loader based on file extension.
    Raises a clear error for unsupported types instead of failing silently.
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        return load_pdf(filepath)
    elif ext in (".html", ".htm"):
        return load_html(filepath)
    elif ext == ".md":
        return load_markdown(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext} (file: {filepath})")


def load_corpus(corpus_dir: str) -> list[dict]:
    """
    Load every supported document in a directory.
    Returns a list of dicts: {"filename": ..., "filepath": ..., "text": ...}
    This structure is what our chunker will consume next.
    """
    documents = []
    supported_extensions = {".pdf", ".html", ".htm", ".md"}

    for filename in sorted(os.listdir(corpus_dir)):
        filepath = os.path.join(corpus_dir, filename)
        ext = os.path.splitext(filename)[1].lower()

        if ext not in supported_extensions:
            continue  

        try:
            text = load_document(filepath)
            if text.strip():  # skip empty extractions
                documents.append({
                    "filename": filename,
                    "filepath": filepath,
                    "text": text,
                })
                print(f"Loaded: {filename} ({len(text)} characters)")
            else:
                print(f"WARNING: {filename} extracted to empty text, skipping.")
        except Exception as e:
            print(f"ERROR loading {filename}: {e}")

    return documents


if __name__ == "__main__":
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(project_root)
    import config

    docs = load_corpus(config.CORPUS_DIR)
    print(f"\nTotal documents loaded: {len(docs)}")
    for doc in docs:
        preview = doc["text"][:150].replace("\n", " ")
        print(f"\n--- {doc['filename']} ---\n{preview}...")