"""Index all transcript chunks into Qdrant."""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from .chunk import Chunk, chunk_all_transcripts
from .config import (
    COLLECTION_NAME,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
)
from .parse_transcripts import parse_all_transcripts


def create_collection(client: QdrantClient) -> None:
    """Create or recreate the transcripts collection."""
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        print(f"Deleting existing collection '{COLLECTION_NAME}'...")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )
    print(f"Created collection '{COLLECTION_NAME}' ({EMBEDDING_DIM}d, cosine)")


def embed_chunks(model: SentenceTransformer, chunks: list[Chunk]) -> list[list[float]]:
    """Embed all chunks using E5 model (requires 'passage: ' prefix)."""
    texts = [f"passage: {chunk.text}" for chunk in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=16)
    return embeddings.tolist()


def upsert_chunks(
    client: QdrantClient,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    """Upsert all chunks with their embeddings into Qdrant."""
    points = []
    for chunk, embedding in zip(chunks, embeddings):
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "meeting_id": chunk.meeting_id,
                "date": chunk.date,
                "meeting_type": chunk.meeting_type,
                "speakers": chunk.speakers,
                "timestamp_range": chunk.timestamp_range,
                "text": chunk.text,
                "source_file": chunk.source_file,
            },
        )
        points.append(point)

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        print(f"  Upserted {min(i + batch_size, len(points))}/{len(points)} points")


def main() -> None:
    print("=== Transcript Search Indexer ===\n")

    # Parse
    print("Parsing transcripts...")
    transcripts = parse_all_transcripts()
    total_turns = sum(len(t.turns) for t in transcripts)
    print(f"  Found {len(transcripts)} transcripts with {total_turns} turns\n")

    # Chunk
    print("Chunking...")
    chunks = chunk_all_transcripts(transcripts)
    print(f"  Created {len(chunks)} chunks\n")

    if not chunks:
        print("No chunks to index. Exiting.")
        return

    # Load model
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Embed
    embeddings = embed_chunks(model, chunks)
    print(f"  Generated {len(embeddings)} embeddings\n")

    # Store
    print("Connecting to Qdrant...")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    create_collection(client)
    upsert_chunks(client, chunks, embeddings)

    # Verify
    info = client.get_collection(COLLECTION_NAME)
    print(f"\nDone! Collection '{COLLECTION_NAME}' has {info.points_count} points.")


if __name__ == "__main__":
    main()
