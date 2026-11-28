"""Symmetric lexical-edit contrast features for paired preference texts.

Development prototype only. This module is importable and does not touch the
released runtime. It maps an ``(n, 2)`` object array of comparable texts to a
bounded CSR ``float32`` matrix whose rows are odd under swapping the pair:
``phi(b, a) == -phi(a, b)``.

Construction
------------
For a pair ``(a, b)`` two *directional* changed spans are extracted.  The span
for ``a`` comes from aligning ``a`` against ``b`` and keeping the tokens of
``a`` that fall outside equal blocks; the span for ``b`` comes from the
independent reverse alignment.  Each side therefore uses its own alignment,
so no fixed left/right tie-break is imposed: swapping the pair swaps the two
spans and negates every feature.  Tokens are kept with multiplicity, so a
repeated word still produces a signed count rather than cancelling silently.
The changed spans are vectorised with a vocabulary fitted on training pairs
only: word unigrams/bigrams and character 3-5 grams.  The signed sparse block
is ``(left - right) / sqrt(2)`` and is clipped to ``[-1, 1]``.

A handful of fixed, label-free features cover signed length and style offsets
plus a multiset-residual edit mass.  All use ``(x - y) / (x + y + 1)`` or a
density difference, so they are bounded and exactly odd under a swap.  Empty
texts, empty changed spans and identical pairs all map to well-defined zeros.

Known trade-off: for genuinely unrelated texts almost everything is a changed
span, so the sparse block can encode topic rather than a cue edit.  The fixed
edit-mass feature and row normalisation make that failure visible and
length-stable, but they do not remove it.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from executor_c.modalities import PairwiseTextFeatures
from executor_c.model_registry import MAX_EDIT_ROWS

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
DEFAULT_MAX_WORD_FEATURES = 2_048
DEFAULT_MAX_CHAR_FEATURES = 4_096
DEFAULT_MAX_TOKENS = 128
DEFAULT_MAX_CHARS = 2_000
FIXED_FEATURE_NAMES = (
    "signed_word_count_ratio",
    "signed_char_count_ratio",
    "signed_mean_word_length_ratio",
    "signed_uppercase_density",
    "signed_punctuation_density",
    "signed_multiset_edit_mass",
)
SPARSE_SCALE = float(1.0 / np.sqrt(2.0))


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _tokens(text: str, limit: int) -> list[str]:
    return TOKEN_RE.findall(text.lower())[:limit]


def _changed_tokens(source: list[str], target: list[str]) -> list[str]:
    """Tokens of ``source`` outside equal blocks when aligned to ``target``."""
    if not source:
        return []
    if not target:
        return list(source)
    matcher = difflib.SequenceMatcher(a=source, b=target, autojunk=False)
    changed: list[str] = []
    for tag, start, stop, _other_start, _other_stop in matcher.get_opcodes():
        if tag != "equal":
            changed.extend(source[start:stop])
    return changed


def _ratio(left: float, right: float) -> float:
    return float((left - right) / (left + right + 1.0))


def _mean_length(tokens: list[str]) -> float:
    return float(sum(map(len, tokens)) / len(tokens)) if tokens else 0.0


def _fixed_features(
    left_text: str,
    right_text: str,
    left_tokens: list[str],
    right_tokens: list[str],
) -> list[float]:
    left_counts = Counter(left_tokens)
    right_counts = Counter(right_tokens)
    left_only = float(sum((left_counts - right_counts).values()))
    right_only = float(sum((right_counts - left_counts).values()))

    def density(text: str, predicate: Any) -> float:
        return float(sum(predicate(char) for char in text) / (len(text) + 1.0))

    return [
        _ratio(len(left_tokens), len(right_tokens)),
        _ratio(len(left_text), len(right_text)),
        _ratio(_mean_length(left_tokens), _mean_length(right_tokens)),
        density(left_text, str.isupper) - density(right_text, str.isupper),
        density(left_text, lambda char: char in PUNCTUATION)
        - density(right_text, lambda char: char in PUNCTUATION),
        _ratio(left_only, right_only),
    ]


class EditContrastFeatures(TransformerMixin, BaseEstimator):
    """Map two texts per row to signed lexical-edit contrast features.

    Parameters
    ----------
    max_word_features, max_char_features:
        Hard vocabulary caps for the changed-span word and character blocks.
        ``0`` disables the corresponding block.
    max_tokens:
        Per-side token cap applied before alignment.
    max_chars:
        Per-side raw character cap applied before tokenisation.
    """

    def __init__(
        self,
        max_word_features: int = DEFAULT_MAX_WORD_FEATURES,
        max_char_features: int = DEFAULT_MAX_CHAR_FEATURES,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.max_tokens = max_tokens
        self.max_chars = max_chars

    @staticmethod
    def _validate(X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError(
                "EditContrastFeatures expects X with shape (n_samples, 2), "
                "one text pair per row"
            )
        return values

    def _validate_parameters(self) -> None:
        for name in ("max_word_features", "max_char_features"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("max_tokens", "max_chars"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def _side_texts(self, left: Any, right: Any) -> tuple[str, str]:
        left_text = _as_text(left)[: self.max_chars]
        right_text = _as_text(right)[: self.max_chars]
        return left_text, right_text

    def _changed_spans(self, left: Any, right: Any) -> tuple[str, str]:
        left_text, right_text = self._side_texts(left, right)
        left_tokens = _tokens(left_text, self.max_tokens)
        right_tokens = _tokens(right_text, self.max_tokens)
        left_changed = _changed_tokens(left_tokens, right_tokens)
        right_changed = _changed_tokens(right_tokens, left_tokens)
        return " ".join(left_changed), " ".join(right_changed)

    @staticmethod
    def _fit_vectorizer(kind: str, documents: list[str], max_features: int):
        if max_features == 0:
            return None
        from sklearn.feature_extraction.text import TfidfVectorizer

        options: dict[str, Any] = {
            "max_features": max_features,
            "lowercase": False,
            "dtype": np.float32,
        }
        if kind == "word":
            options.update(
                analyzer="word", token_pattern=r"(?u)\S+", ngram_range=(1, 2)
            )
        else:
            options.update(analyzer="char_wb", ngram_range=(3, 5))
        try:
            return TfidfVectorizer(**options).fit(documents)
        except ValueError as error:
            if "empty vocabulary" not in str(error).lower():
                raise
            return None

    def fit(self, X: Any, y: Any = None) -> "EditContrastFeatures":
        # ``y`` is intentionally ignored: the representation is label-free.
        values = self._validate(X)
        self._validate_parameters()

        left_documents: list[str] = []
        right_documents: list[str] = []
        for left, right in values:
            left_span, right_span = self._changed_spans(left, right)
            left_documents.append(left_span)
            right_documents.append(right_span)
        documents = left_documents + right_documents

        self.word_vectorizer_ = self._fit_vectorizer(
            "word", documents, int(self.max_word_features)
        )
        self.char_vectorizer_ = self._fit_vectorizer(
            "char", documents, int(self.max_char_features)
        )
        self.n_features_out_ = len(FIXED_FEATURE_NAMES) + sum(
            len(model.vocabulary_)
            for model in (self.word_vectorizer_, self.char_vectorizer_)
            if model is not None
        )
        return self

    def transform(self, X: Any) -> Any:
        from scipy.sparse import csr_matrix, hstack
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, ["word_vectorizer_", "char_vectorizer_"])
        values = self._validate(X)
        n_rows = len(values)

        dense = np.empty((n_rows, len(FIXED_FEATURE_NAMES)), dtype=np.float32)
        left_documents: list[str] = []
        right_documents: list[str] = []
        for index, (left, right) in enumerate(values):
            left_text, right_text = self._side_texts(left, right)
            left_tokens = _tokens(left_text, self.max_tokens)
            right_tokens = _tokens(right_text, self.max_tokens)
            dense[index] = _fixed_features(
                left_text, right_text, left_tokens, right_tokens
            )
            left_span, right_span = self._changed_spans(left, right)
            left_documents.append(left_span)
            right_documents.append(right_span)
        np.clip(dense, -1.0, 1.0, out=dense)

        blocks = [csr_matrix(dense, dtype=np.float32)]
        for model in (self.word_vectorizer_, self.char_vectorizer_):
            if model is None:
                continue
            difference = (
                model.transform(left_documents) - model.transform(right_documents)
            ).tocsr()
            difference.data = np.clip(
                difference.data.astype(np.float32) * SPARSE_SCALE, -1.0, 1.0
            )
            difference.eliminate_zeros()
            blocks.append(difference.astype(np.float32))

        return hstack(blocks, format="csr").astype(np.float32)


__all__ = ["EditContrastFeatures", "FIXED_FEATURE_NAMES"]


class PairwiseEditFeatures(PairwiseTextFeatures):
    """Joint signed full-text, semantic and lexical-edit features."""

    def __init__(self, vectorizer):
        super().__init__(vectorizer, semantic_weight=1.0)

    def fit(self, X, y=None):
        if len(X) > MAX_EDIT_ROWS:
            raise ValueError("the edit model supports at most 20,000 training pairs")
        super().fit(X, y)
        self.edits_ = EditContrastFeatures().fit(self._validate(X)[:, :2])
        return self

    def transform(self, X):
        from scipy.sparse import hstack

        return hstack(
            (super().transform(X), 0.55 * self.edits_.transform(self._validate(X)[:, :2])),
            format="csr",
        )
