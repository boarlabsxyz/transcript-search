"""Speaker-turn-aware chunking with overlap."""

from dataclasses import dataclass

from .config import MAX_CHUNK_TOKENS, OVERLAP_TURNS, TOKEN_ESTIMATE_DIVISOR
from .parse_transcripts import Transcript, Turn


@dataclass
class Chunk:
    meeting_id: str
    date: str
    meeting_type: str
    speakers: list[str]
    timestamp_range: str
    text: str
    source_file: str


def estimate_tokens(text: str) -> int:
    return len(text) // TOKEN_ESTIMATE_DIVISOR


def format_turn(turn: Turn) -> str:
    return f"{turn.speaker} {turn.timestamp}\n{turn.text}"


def chunk_transcript(transcript: Transcript) -> list[Chunk]:
    """Split a transcript into chunks by speaker turns with overlap."""
    if not transcript.turns:
        return []

    chunks: list[Chunk] = []
    turns = transcript.turns
    meeting_id = transcript.filename.removesuffix(".md")
    start_idx = 0

    while start_idx < len(turns):
        # Build chunk from start_idx, adding turns until we hit token limit
        chunk_turns: list[Turn] = []
        chunk_text_parts: list[str] = []
        total_tokens = 0

        for i in range(start_idx, len(turns)):
            turn = turns[i]
            formatted = format_turn(turn)
            turn_tokens = estimate_tokens(formatted)

            # Always include at least one turn per chunk
            if chunk_turns and total_tokens + turn_tokens > MAX_CHUNK_TOKENS:
                break

            chunk_turns.append(turn)
            chunk_text_parts.append(formatted)
            total_tokens += turn_tokens

        if not chunk_turns:
            break

        speakers = list(dict.fromkeys(t.speaker for t in chunk_turns))
        timestamp_range = f"{chunk_turns[0].timestamp} - {chunk_turns[-1].timestamp}"

        chunks.append(Chunk(
            meeting_id=meeting_id,
            date=transcript.date,
            meeting_type=transcript.meeting_type,
            speakers=speakers,
            timestamp_range=timestamp_range,
            text="\n".join(chunk_text_parts),
            source_file=transcript.filename,
        ))

        # Advance: move forward by (turns used - overlap), minimum 1
        advance = max(1, len(chunk_turns) - OVERLAP_TURNS)
        start_idx += advance

    return chunks


def chunk_all_transcripts(transcripts: list[Transcript]) -> list[Chunk]:
    """Chunk all transcripts."""
    all_chunks: list[Chunk] = []
    for transcript in transcripts:
        all_chunks.extend(chunk_transcript(transcript))
    return all_chunks


if __name__ == "__main__":
    from parse_transcripts import parse_all_transcripts

    transcripts = parse_all_transcripts()
    chunks = chunk_all_transcripts(transcripts)
    print(f"Created {len(chunks)} chunks from {len(transcripts)} transcripts")
    if chunks:
        avg_len = sum(estimate_tokens(c.text) for c in chunks) / len(chunks)
        print(f"Average chunk size: ~{avg_len:.0f} tokens")
        print(f"\nSample chunk (first):")
        print(f"  Meeting: {chunks[0].meeting_id}")
        print(f"  Speakers: {chunks[0].speakers}")
        print(f"  Timestamps: {chunks[0].timestamp_range}")
        print(f"  Text preview: {chunks[0].text[:200]}...")
