"""CLI for searching transcript chunks via Qdrant."""

import argparse

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from sentence_transformers import SentenceTransformer

from .config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
)


def build_filter(
    speaker: str | None = None,
    meeting_type: str | None = None,
    source_file: str | None = None,
) -> Filter | None:
    """Build Qdrant filter from search parameters."""
    conditions = []

    if speaker:
        conditions.append(
            FieldCondition(key="speakers", match=MatchAny(any=[speaker]))
        )
    if meeting_type:
        conditions.append(
            FieldCondition(key="meeting_type", match=MatchValue(value=meeting_type))
        )
    if source_file:
        conditions.append(
            FieldCondition(key="source_file", match=MatchValue(value=source_file))
        )

    return Filter(must=conditions) if conditions else None


def search(
    query: str,
    top_k: int = 5,
    speaker: str | None = None,
    meeting_type: str | None = None,
    source_file: str | None = None,
) -> list[dict]:
    """Search transcripts and return results."""
    model = SentenceTransformer(EMBEDDING_MODEL)
    # E5 models require 'query: ' prefix for queries
    query_embedding = model.encode(f"query: {query}").tolist()

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    query_filter = build_filter(speaker, meeting_type, source_file)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        query_filter=query_filter,
        limit=top_k,
    )

    output = []
    for point in results.points:
        output.append({
            "score": point.score,
            **point.payload,
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Search meeting transcripts")
    parser.add_argument("query", help="Search query (any language)")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of results")
    parser.add_argument("--speaker", "-s", help="Filter by speaker name")
    parser.add_argument("--type", "-t", dest="meeting_type", help="Filter by meeting type (huddle/1on1/weekly/retro/oshub/meeting)")
    parser.add_argument("--file", "-f", dest="source_file", help="Filter by source filename")
    args = parser.parse_args()

    results = search(
        query=args.query,
        top_k=args.top_k,
        speaker=args.speaker,
        meeting_type=args.meeting_type,
        source_file=args.source_file,
    )

    if not results:
        print("No results found.")
        return

    for i, r in enumerate(results, 1):
        print(f"\n{'='*60}")
        print(f"Result {i} (score: {r['score']:.4f})")
        print(f"Meeting: {r['meeting_id']} | Type: {r['meeting_type']}")
        print(f"Date: {r['date']} | Speakers: {', '.join(r['speakers'])}")
        print(f"Timestamps: {r['timestamp_range']} | File: {r['source_file']}")
        print(f"{'─'*60}")
        print(r["text"])


if __name__ == "__main__":
    main()
