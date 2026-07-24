import pdfplumber


def extract_full_text(pdf_path: str) -> str:
    """Extract all text from every page of the PDF, joined together."""
    with pdfplumber.open(pdf_path) as pdf:
        full_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    return full_text


def chunk_text(text: str, target_size: int = 700, overlap: int = 100) -> list[str]:
    """
    Split text into chunks based on line breaks, grouping lines up to target_size,
    with overlap between chunks so boundary-spanning ideas aren't lost.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    chunks = []
    current_chunk = ""

    for line in lines:
        if len(current_chunk) + len(line) <= target_size:
            current_chunk += (" " if current_chunk else "") + line
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = line

    if current_chunk:
        chunks.append(current_chunk)

    overlapped_chunks = [chunks[0]] if chunks else []
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1][-overlap:]
        overlapped_chunks.append(prev_tail + " " + chunks[i])

    return overlapped_chunks


if __name__ == "__main__":
    text = extract_full_text("court_document.pdf")
    chunks = chunk_text(text)
    print(f"Total chunks: {len(chunks)}")
    print(f"\n--- Chunk 0 ---\n{chunks[0]}")
    print(f"\n--- Chunk 1 ---\n{chunks[1]}")
    print(f"\n--- Chunk 2 ---\n{chunks[2]}")