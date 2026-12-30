"""BM25 keyword search.

Compared with plain TF-IDF, BM25 limits the reward for repeating a word (k1) and adjusts
for document length (b). It is strong on exact strings such as "KF-21" or "E04".
"""

import math
import re
from collections import Counter, defaultdict

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from how i if in is it its me my of on or
    so that the there this to was what when where which who will with you your""".split()  # noqa: SIM905
)
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN.findall(text.lower()):
        if token in STOPWORDS:
            continue
        # "kt-210" stays whole for exact matches; its parts still match "kt 210".
        if "-" in token:
            tokens.append(token)
            tokens.extend(part for part in token.split("-") if part not in STOPWORDS)
        else:
            tokens.append(_singular(token))
    return tokens


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


class BM25:
    def __init__(self, texts: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        for doc_id, text in texts.items():
            tokens = tokenize(text)
            self.lengths[doc_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.postings[term][doc_id] = count
        self.average_length = sum(self.lengths.values()) / max(len(self.lengths), 1)

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        total = len(self.lengths)
        for term in set(tokenize(query)):
            matches = self.postings.get(term)
            if not matches:
                continue
            idf = math.log(1 + (total - len(matches) + 0.5) / (len(matches) + 0.5))
            for doc_id, count in matches.items():
                length = self.lengths[doc_id] / self.average_length
                norm = count + self.k1 * (1 - self.b + self.b * length)
                scores[doc_id] += idf * count * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
