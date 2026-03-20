"""MCP server exposing transcript search to Claude Code."""

from mcp.server.fastmcp import FastMCP

from .search_cli import search

mcp = FastMCP("transcript-search")


@mcp.tool()
def search_transcripts(
    query: str,
    top_k: int = 5,
    speaker: str | None = None,
    meeting_type: str | None = None,
    source_file: str | None = None,
) -> str:
    """Search meeting transcripts using semantic search.

    Supports multilingual queries (Ukrainian, Russian, English).

    Args:
        query: Search query in any language.
        top_k: Number of results to return (default 5).
        speaker: Filter by speaker name (e.g. "Dima Batt", "Nick Gluzdov").
        meeting_type: Filter by type: huddle, 1on1, weekly, retro, oshub, meeting.
        source_file: Filter by source filename.

    Returns:
        Formatted search results with context.
    """
    results = search(
        query=query,
        top_k=top_k,
        speaker=speaker,
        meeting_type=meeting_type,
        source_file=source_file,
    )

    if not results:
        return "No results found."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"## Result {i} (score: {r['score']:.4f})\n"
            f"**Meeting:** {r['meeting_id']} | **Type:** {r['meeting_type']}\n"
            f"**Date:** {r['date']} | **Speakers:** {', '.join(r['speakers'])}\n"
            f"**Timestamps:** {r['timestamp_range']}\n\n"
            f"{r['text']}\n"
        )

    return "\n---\n".join(parts)


if __name__ == "__main__":
    mcp.run()
