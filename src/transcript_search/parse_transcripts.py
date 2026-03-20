"""Parse markdown transcripts into structured speaker turns."""

import re
from dataclasses import dataclass
from pathlib import Path

from .config import TRANSCRIPTS_DIR

# Matches: "Speaker Name HH:MM:SS"
TURN_PATTERN = re.compile(r"^(.+?)\s+(\d{2}:\d{2}:\d{2})\s*$")
# Matches: "Date: Feb 17, 2026, 01:02 PM UTC"
DATE_PATTERN = re.compile(r"^Date:\s*(.+)$")
# Matches: "Topic: [EBOS] Daily Huddle"
TOPIC_PATTERN = re.compile(r"^Topic:\s*(.+)$")


@dataclass
class Turn:
    speaker: str
    timestamp: str
    text: str


@dataclass
class Transcript:
    filename: str
    topic: str
    date: str
    meeting_type: str
    turns: list[Turn]


def classify_meeting_type(filename: str, topic: str) -> str:
    """Classify meeting type from filename and topic."""
    name = filename.lower()
    topic_lower = topic.lower()

    if "huddle" in name or "huddle" in topic_lower:
        return "huddle"
    if "1on1" in name or "1:1" in topic_lower:
        return "1on1"
    if "weekly" in name or "weekly" in topic_lower:
        return "weekly"
    if "retro" in name:
        return "retro"
    if "oshub" in name or "os hub" in topic_lower:
        return "oshub"
    return "meeting"


def parse_transcript(filepath: Path) -> Transcript:
    """Parse a single transcript file into structured data."""
    text = filepath.read_text(encoding="utf-8")
    lines = text.split("\n")

    topic = ""
    date = ""
    turns: list[Turn] = []
    current_speaker = None
    current_timestamp = None
    current_lines: list[str] = []

    for line in lines:
        # Check for topic
        m = TOPIC_PATTERN.match(line)
        if m:
            topic = m.group(1).strip()
            continue

        # Check for date
        m = DATE_PATTERN.match(line)
        if m:
            date = m.group(1).strip()
            continue

        # Skip "Transcription" header
        if line.strip() == "Transcription":
            continue

        # Check for speaker turn header
        m = TURN_PATTERN.match(line)
        if m:
            # Save previous turn
            if current_speaker is not None:
                turn_text = "\n".join(current_lines).strip()
                if turn_text:
                    turns.append(Turn(
                        speaker=current_speaker,
                        timestamp=current_timestamp,
                        text=turn_text,
                    ))
            current_speaker = m.group(1).strip()
            current_timestamp = m.group(2)
            current_lines = []
            continue

        # Content line
        if current_speaker is not None:
            current_lines.append(line)

    # Don't forget the last turn
    if current_speaker is not None:
        turn_text = "\n".join(current_lines).strip()
        if turn_text:
            turns.append(Turn(
                speaker=current_speaker,
                timestamp=current_timestamp,
                text=turn_text,
            ))

    meeting_type = classify_meeting_type(filepath.name, topic)

    return Transcript(
        filename=filepath.name,
        topic=topic,
        date=date,
        meeting_type=meeting_type,
        turns=turns,
    )


def parse_all_transcripts(directory: Path | None = None) -> list[Transcript]:
    """Parse all transcript files in the directory."""
    d = directory or TRANSCRIPTS_DIR
    transcripts = []
    for filepath in sorted(d.glob("*.md")):
        transcript = parse_transcript(filepath)
        if transcript.turns:
            transcripts.append(transcript)
    return transcripts


if __name__ == "__main__":
    transcripts = parse_all_transcripts()
    total_turns = sum(len(t.turns) for t in transcripts)
    print(f"Parsed {len(transcripts)} transcripts with {total_turns} total turns")
    for t in transcripts[:3]:
        print(f"  {t.filename}: {t.meeting_type}, {len(t.turns)} turns, date={t.date}")
