"""Prefix lookup for next-letter prediction and word suggestions."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

WORDS_PATH = Path(__file__).resolve().parent / "data" / "words.txt"


class WordModel:
    def __init__(self, words: Optional[Iterable[str]] = None):
        source = WORDS_PATH.read_text(encoding="utf-8").split() if words is None else words
        ordered = list(dict.fromkeys(word.lower() for word in source))
        # earlier words get higher weight
        self.weights: Dict[str, float] = {word: 1.0 / (rank + 10) for rank, word in enumerate(ordered)}
        self._next: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._words: Dict[str, List[str]] = defaultdict(list)
        for word, weight in self.weights.items():
            for i in range(len(word)):
                self._next[word[:i]][word[i].upper()] += weight
                self._words[word[:i]].append(word)
            self._next[word]["SPACE"] += weight

    @staticmethod
    def prefix(text: str) -> str:
        return text.replace("\n", " ").rpartition(" ")[2].lower()

    def next_letter(self, text: str) -> Dict[str, float]:
        options = self._next.get(self.prefix(text), {})
        total = sum(options.values())
        return {key: value / total for key, value in options.items()} if total else {}

    def confident_letter(self, text: str, threshold: float = 0.6) -> Optional[Tuple[str, float]]:
        options = self.next_letter(text)
        if not options or not self.prefix(text):
            return None
        key = max(options, key=options.get)
        return (key, options[key]) if options[key] >= threshold else None

    def suggest(self, text: str, count: int = 3) -> List[str]:
        return [word.upper() for word in self._words.get(self.prefix(text), [])[:count]]
