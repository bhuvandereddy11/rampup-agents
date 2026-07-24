import psycopg2

DB_CONFIG = {
    "host": "day5-rag-db.cghgoska8mwi.us-east-1.rds.amazonaws.com",
    "port": 5432,
    "dbname": "postgres",
    "user": "ragadmin",
    "password": "PraBhu16$&",
}


def get_connection():
    """Open a fresh connection to the Postgres database."""
    return psycopg2.connect(**DB_CONFIG)


def insert_chunk(content: str, chunk_index: int, embedding: list[float]) -> None:
    """Insert one chunk and its embedding into document_chunks."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO document_chunks (content, chunk_index, embedding) VALUES (%s, %s, %s)",
        (content, chunk_index, embedding),
    )
    conn.commit()
    cur.close()
    conn.close()


def get_all_chunks() -> list[tuple[int, str]]:
    """Fetch all chunks as (id, content) pairs — used later for keyword/BM25 search."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, content FROM document_chunks ORDER BY chunk_index")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def vector_search(query_embedding: list[float], top_k: int = 5) -> list[tuple[int, str, float]]:
    """Find the top_k chunks most similar to the query embedding, using pgvector's cosine distance."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, content, embedding <=> %s::vector AS distance "
        "FROM document_chunks ORDER BY distance LIMIT %s",
        (query_embedding, top_k),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows