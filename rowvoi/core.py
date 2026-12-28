"""Core types and data structures for rowvoi.

This module defines the fundamental building blocks used throughout the rowvoi package:
- CandidateState: Represents current uncertainty over which row is "the one"
- FeatureSuggestion: A recommendation for which column to query next
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Type aliases
RowIndex = Hashable
ColName = Hashable


def _category(value: Any) -> Any:
    """Treat all scalar missing markers as one indistinguishable category."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _cell(df: pd.DataFrame, row: RowIndex, col: ColName) -> Any:
    """Read the original scalar before a mixed row can coerce IDs to floats."""
    return _category(df[col].iat[row])


@dataclass
class CandidateState:
    """Represents the current uncertainty over which row is "the one".

    Attributes:
        candidate_rows: List of row indices under consideration
        posterior: Probabilities over candidate_rows, shape (n_candidates,)
            Use uniform if deterministic / no model
        observed_cols: Set of columns that have been queried
        observed_values: Mapping col -> observed value (may be empty in planning mode)
    """

    candidate_rows: Sequence[RowIndex]
    posterior: np.ndarray
    observed_cols: set[ColName]
    observed_values: Mapping[ColName, Any]

    def __post_init__(self):
        """Validate state consistency."""
        if len(self.candidate_rows) != len(self.posterior):
            raise ValueError(
                f"Length mismatch: {len(self.candidate_rows)} candidates "
                f"but posterior has shape {self.posterior.shape}"
            )
        # Allow empty states (sum=0) or properly normalized states (sum=1)
        if len(self.posterior) > 0 and not np.allclose(self.posterior.sum(), 1.0):
            raise ValueError(f"Posterior must sum to 1, got {self.posterior.sum()}")

    @property
    def entropy(self) -> float:
        """Shannon entropy H(posterior) in bits."""
        # Avoid log(0) by filtering out zero probabilities
        nonzero = self.posterior[self.posterior > 0]
        if len(nonzero) == 0:
            return 0.0
        return -np.sum(nonzero * np.log2(nonzero))

    @property
    def max_posterior(self) -> float:
        """max_r p(r | E)."""
        return np.max(self.posterior) if len(self.posterior) > 0 else 0.0

    @property
    def residual_uncertainty(self) -> float:
        """1 - max_posterior."""
        return 1.0 - self.max_posterior

    @property
    def is_unique(self) -> bool:
        """True if there is a single candidate with posterior ~1."""
        return len(self.candidate_rows) == 1 or (
            len(self.candidate_rows) > 1 and self.max_posterior > 0.99999
        )

    @property
    def unique_row(self) -> RowIndex | None:
        """Return the most probable row if unique, else None."""
        if self.is_unique and len(self.candidate_rows) > 0:
            return self.candidate_rows[int(np.argmax(self.posterior))]
        return None

    @classmethod
    def uniform(
        cls,
        candidate_rows: Sequence[RowIndex],
        observed_cols: set[ColName] | None = None,
        observed_values: Mapping[ColName, Any] | None = None,
    ) -> "CandidateState":
        """Create a state with uniform posterior over candidates.

        Args:
            candidate_rows: The candidate row indices
            observed_cols: Already observed columns
            observed_values: Values of observed columns

        Returns:
            State with uniform posterior distribution
        """
        n = len(candidate_rows)
        posterior = np.ones(n) / n if n > 0 else np.array([])
        return cls(
            candidate_rows=candidate_rows,
            posterior=posterior,
            observed_cols=observed_cols or set(),
            observed_values=observed_values or {},
        )

    def filter_candidates(
        self, df: pd.DataFrame, col: ColName, value: Any
    ) -> "CandidateState":
        """Filter candidates to those matching the observed value.

        Args:
            df: The data frame containing candidate rows
            col: The column that was observed
            value: The observed value

        Returns:
            New state with filtered candidates and renormalized posterior
        """
        # Find which candidates match the observed value
        matching_mask = []
        new_candidates = []
        new_posterior_values = []

        for i, row_idx in enumerate(self.candidate_rows):
            if _cell(df, row_idx, col) == _category(value):
                matching_mask.append(True)
                new_candidates.append(row_idx)
                new_posterior_values.append(self.posterior[i])
            else:
                matching_mask.append(False)

        # Renormalize posterior
        if new_posterior_values:
            new_posterior = np.array(new_posterior_values)
            new_posterior /= new_posterior.sum()
        else:
            new_posterior = np.array([])

        # Update observed columns and values
        new_observed_cols = self.observed_cols | {col}
        new_observed_values = dict(self.observed_values)
        new_observed_values[col] = value

        return CandidateState(
            candidate_rows=new_candidates,
            posterior=new_posterior,
            observed_cols=new_observed_cols,
            observed_values=new_observed_values,
        )

    def reweight(
        self,
        likelihoods: Sequence[float] | np.ndarray,
        *,
        observed_col: ColName | None = None,
        observed_value: Any = None,
    ) -> "CandidateState":
        """Apply soft evidence: multiply the posterior by a likelihood vector.

        The soft counterpart to :meth:`filter_candidates`. Where that method
        drops every candidate whose value differs, this one only reweights, so
        a candidate is never eliminated on evidence that is merely improbable.
        Use it when evidence is graded rather than exact -- retrieval scores,
        model-predicted answers, noisy observations.

        Candidates are all retained (including zero-likelihood ones, whose
        posterior becomes 0), so positional alignment with `likelihoods` holds
        across successive updates.

        Args:
            likelihoods: P(evidence | candidate) for each candidate, in
                candidate_rows order. Need not be normalized, but must be
                non-negative
                Need not be normalized, but must be non-negative
            observed_col: Column or question this evidence came from,
                recorded in observed_cols
            observed_value: The observed value, recorded in observed_values

        Returns:
            New state with the renormalized posterior

        Raises:
            ValueError: If `likelihoods` has the wrong length, contains a
                negative value, or
                drives the total posterior mass to zero (evidence impossible under
                every candidate -- the candidate set is wrong, not merely narrowed)
        """
        weights = np.asarray(likelihoods, dtype=float)

        if weights.shape != (len(self.candidate_rows),):
            raise ValueError(
                f"Expected {len(self.candidate_rows)} likelihoods, "
                f"got shape {weights.shape}"
            )
        if np.any(weights < 0):
            raise ValueError("Likelihoods must be non-negative")

        updated = self.posterior * weights
        total = updated.sum()
        if total <= 0:
            raise ValueError(
                "Evidence has zero likelihood under every candidate; "
                "the posterior cannot be renormalized"
            )

        new_observed_cols = set(self.observed_cols)
        new_observed_values = dict(self.observed_values)
        if observed_col is not None:
            new_observed_cols.add(observed_col)
            new_observed_values[observed_col] = observed_value

        return CandidateState(
            candidate_rows=list(self.candidate_rows),
            posterior=updated / total,
            observed_cols=new_observed_cols,
            observed_values=new_observed_values,
        )


@dataclass
class FeatureSuggestion:
    """A recommendation of which column to query next.

    Attributes:
        col: The column name suggested to query next
        score: Raw score used to rank columns (e.g., MI, coverage gain)
        expected_voi: Expected value of information in bits
        marginal_cost: Cost of querying this column
        debug: Additional debugging information
        score_is_per_cost: Whether the policy already divided the score by cost
    """

    col: ColName | None
    score: float
    expected_voi: float | None = None
    marginal_cost: float | None = None
    debug: dict[str, Any] | None = None
    score_is_per_cost: bool = False

    @property
    def cost_adjusted_score(self) -> float:
        """Score divided by cost (if cost is available)."""
        if self.score_is_per_cost or self.marginal_cost is None:
            return self.score
        if self.marginal_cost == 0:
            return float("inf") if self.score > 0 else 0.0
        if self.marginal_cost > 0:
            return self.score / self.marginal_cost
        return self.score
