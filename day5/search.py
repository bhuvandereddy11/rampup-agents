from rank_bm25 import BM25Okapi
from db import get_all_chunks, vector_search
from embedder import get_embedding


def bm25_search(query: str, top_k: int = 5) -> list[tuple[int, str]]:
    """Keyword search using BM25 over all chunks."""
    all_chunks = get_all_chunks()
    ids = [row[0] for row in all_chunks]
    texts = [row[1] for row in all_chunks]

    tokenized_corpus = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(zip(ids, texts, scores), key=lambda x: x[2], reverse=True)
    return [(chunk_id, text) for chunk_id, text, score in ranked[:top_k]]


def rrf(dense_results: list[tuple[int, str]], keyword_results: list[tuple[int, str]], k: int = 60) -> list[tuple[int, str, float]]:
    """
    Reciprocal Rank Fusion: combine two ranked lists into one fused ranking.
    Uses rank position (not raw scores) so BM25 and vector search can be fairly combined.
    """
    scores = {}
    content_map = {}

    for rank, (chunk_id, content) in enumerate(dense_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
        content_map[chunk_id] = content

    for rank, (chunk_id, content) in enumerate(keyword_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
        content_map[chunk_id] = content

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(chunk_id, content_map[chunk_id], score) for chunk_id, score in fused]


def hybrid_search(query: str, top_k: int = 5) -> list[tuple[int, str, float]]:
    """Run dense (vector) + keyword (BM25) search, then fuse with RRF."""
    query_embedding = get_embedding(query)
    dense_raw = vector_search(query_embedding, top_k=top_k)
    dense_results = [(row[0], row[1]) for row in dense_raw]

    keyword_results = bm25_search(query, top_k=top_k)

    fused = rrf(dense_results, keyword_results)
    return fused[:top_k]


if __name__ == "__main__":
    query = "separate but equal doctrine"

    print("=== BM25 only ===")
    for chunk_id, text in bm25_search(query, top_k=3):
        print(f"[id={chunk_id}] {text[:120]}...")

    print("\n=== Hybrid (RRF fused) ===")
    for chunk_id, text, score in hybrid_search(query, top_k=3):
        print(f"[id={chunk_id}] score={score:.5f} {text[:120]}...")