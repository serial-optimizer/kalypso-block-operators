"""Standard-library BM25 scoring for block-level tuple ordering."""

import math
import re
from collections import Counter


_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return _TOKEN_PATTERN.findall(str(text).lower())


class BM25Index:
    """A small in-memory Okapi BM25 index.

    Scores documents against a query using:
        IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

    No labels or relevance annotations are used.
    """

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if k1 <= 0:
            raise ValueError("k1 must be > 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")

        self.k1 = float(k1)
        self.b = float(b)
        self.documents = [str(doc or "") for doc in documents]
        self.tokenized_documents = [
            tokenize(document) for document in self.documents
        ]
        self.term_frequencies = [
            Counter(tokens) for tokens in self.tokenized_documents
        ]
        self.document_lengths = [
            len(tokens) for tokens in self.tokenized_documents
        ]

        self.num_documents = len(self.documents)
        self.total_document_length = sum(self.document_lengths)
        self.avg_document_length = (
            self.total_document_length / self.num_documents
            if self.num_documents
            else 0.0
        )

        document_frequencies = Counter()
        for tokens in self.tokenized_documents:
            document_frequencies.update(set(tokens))

        self.document_frequencies = document_frequencies
        self.idf = {
            term: math.log(
                1.0
                + (self.num_documents - frequency + 0.5)
                / (frequency + 0.5)
            )
            for term, frequency in document_frequencies.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Return one BM25 score per indexed document, in input order."""
        query_terms = set(tokenize(query))

        if not query_terms or not self.num_documents:
            return [0.0] * self.num_documents

        scores = []

        for frequencies, document_length in zip(
            self.term_frequencies,
            self.document_lengths,
        ):
            score = 0.0

            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue

                if self.avg_document_length > 0:
                    length_normalization = (
                        1.0
                        - self.b
                        + self.b * document_length / self.avg_document_length
                    )
                else:
                    length_normalization = 1.0

                denominator = (
                    term_frequency
                    + self.k1 * length_normalization
                )

                score += self.idf[term] * (
                    term_frequency * (self.k1 + 1.0) / denominator
                )

            scores.append(score)

        return scores

    def score(self, query: str, document_index: int) -> float:
        """Score one document by its index in the original corpus."""
        if not 0 <= document_index < self.num_documents:
            raise IndexError(
                f"document_index {document_index} out of range "
                f"for {self.num_documents} documents"
            )

        return self.score_all(query)[document_index]
