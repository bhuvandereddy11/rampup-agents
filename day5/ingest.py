from chunker import extract_full_text, chunk_text
from embedder import get_embedding
from db import insert_chunk

text = extract_full_text("court_document.pdf")
chunks = chunk_text(text)

print(f"Ingesting {len(chunks)} chunks...")

for i, chunk in enumerate(chunks):
    embedding = get_embedding(chunk)
    insert_chunk(content=chunk, chunk_index=i, embedding=embedding)
    print(f"Inserted chunk {i + 1}/{len(chunks)}")

print("Done!")