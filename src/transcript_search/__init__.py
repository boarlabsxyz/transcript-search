"""MCP server for semantic search over meeting transcripts."""

from .mcp_server import mcp


def main():
    """Main entry point for the package."""
    mcp.run()


__all__ = ["main", "mcp"]
