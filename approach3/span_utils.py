"""
Span enumeration from text for XGBoost parallel training (negative sampling) and inference.
Uses word-split so we don't depend on Hydra tokenizer in this package.
"""

from typing import List, Tuple


def words_and_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Split text into words and return (word, start_char, end_char) for each."""
    out = []
    start = 0
    for i, c in enumerate(text + " "):
        if c.isspace() or i == len(text):
            if start < i:
                out.append((text[start:i], start, i))
            start = i + 1
    return out


def enumerate_spans(
    text: str,
    max_span_width: int = 10,
    min_span_chars: int = 1,
) -> List[Tuple[int, int, str]]:
    """
    Enumerate contiguous word spans up to max_span_width words.
    Returns list of (start_char, end_char, span_text).
    """
    words = words_and_offsets(text)
    if not words:
        return []
    result = []
    for i in range(len(words)):
        end_char = words[i][2]
        span_words = [words[i][0]]
        result.append((words[i][1], end_char, " ".join(span_words)))
        for j in range(i + 1, min(i + max_span_width, len(words))):
            span_words.append(words[j][0])
            start_char = words[i][1]
            end_char = words[j][2]
            if end_char - start_char >= min_span_chars:
                result.append((start_char, end_char, " ".join(span_words)))
    return result


def spans_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    """True if [s1,e1) overlaps [s2,e2)."""
    return not (e1 <= s2 or e2 <= s1)
