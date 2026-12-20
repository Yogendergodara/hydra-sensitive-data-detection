"""
Data schemas for training: CSV and JSON formats.
Each sample: text + list of spans (start, end, label).
"""

from dataclasses import dataclass, field
from typing import List, Optional

# Expected CSV columns
CSV_TEXT_COLUMN = "text"
CSV_SPANS_COLUMN = "spans"  # JSON string: [{"start":0,"end":5,"label":"EMAIL"}, ...]

# Fallback column names for text (try in order when loading from JSON/CSV with flexible schemas)
TEXT_COLUMN_FALLBACKS = ("text", "source_text", "document", "content")

# Expected JSON format: list of { "text": "...", "spans": [ {"start": int, "end": int, "label": str}, ... ] }
JSON_TEXT_KEY = "text"
JSON_SPANS_KEY = "spans"
SPAN_START_KEY = "start"
SPAN_END_KEY = "end"
SPAN_LABEL_KEY = "label"


@dataclass
class Span:
    start: int
    end: int
    label: str

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "label": self.label}


@dataclass
class TrainingSample:
    text: str
    spans: List[Span] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            JSON_TEXT_KEY: self.text,
            JSON_SPANS_KEY: [s.to_dict() for s in self.spans],
        }
