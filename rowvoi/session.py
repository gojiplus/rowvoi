"""Interactive disambiguation sessions.

This module provides tools for running interactive disambiguation sessions
where columns are queried sequentially based on a policy until stopping
criteria are met.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .core import CandidateState, ColName, FeatureSuggestion, RowIndex, _cell
from .keys import KeyProblem, pairwise_coverage
from .policies import Policy


@dataclass
class StopRules:
    """Conditions for stopping a disambiguation session.

    Attributes:
        max_steps: Maximum number of columns to query
        cost_budget: Maximum total cost to spend
        epsilon_posterior: Stop when residual_uncertainty <= epsilon
        epsilon_pairs: Stop when unresolved pair fraction <= epsilon
        target_unique: Stop when state.is_unique is True
    """

    max_steps: int | None = None
    cost_budget: float | None = None
    epsilon_posterior: float | None = None
    epsilon_pairs: float | None = None
    target_unique: bool = True

    def should_stop(
        self,
        state: CandidateState,
        steps: int,
        total_cost: float,
        df: pd.DataFrame | None = None,
        initial_rows: Sequence[RowIndex] | None = None,
    ) -> tuple[bool, str]:
        """Check if any stopping condition is met.

        Args:
            state: Current state
            steps: Number of steps taken so far
            total_cost: Total cost incurred so far
            df: Data frame (needed for epsilon_pairs check)
            initial_rows: Population for measuring pair coverage before filtering.

        Returns:
            (should_stop, reason) where reason explains why stopping
        """
        # Check max steps
        if self.max_steps is not None and steps >= self.max_steps:
            return True, f"Reached max steps ({self.max_steps})"

        # Check cost budget
        if self.cost_budget is not None and total_cost >= self.cost_budget:
            return True, f"Reached cost budget ({self.cost_budget})"

        # Check uniqueness
        if self.target_unique and state.is_unique:
            return True, "Found unique row"

        # Check posterior epsilon
        if (
            self.epsilon_posterior is not None
            and state.residual_uncertainty <= self.epsilon_posterior
        ):
            return True, f"Residual uncertainty <= {self.epsilon_posterior}"

        # Check pairwise coverage epsilon
        if self.epsilon_pairs is not None and df is not None:
            observed = list(state.observed_cols)
            rows = state.candidate_rows if initial_rows is None else initial_rows
            problem = KeyProblem(df, rows, columns=observed)
            if problem.is_key(observed, epsilon_pairs=self.epsilon_pairs):
                return True, f"Pair coverage >= {1.0 - self.epsilon_pairs}"

        return False, ""


@dataclass
class SessionStep:
    """Record of a single step in a disambiguation session.

    Attributes:
        col: Column that was queried
        observed_value: Value observed for the true row
        suggestion: The suggestion that led to this query
        cost: Cost of this query
        cumulative_cost: Total cost up to this point
        entropy_before: Entropy before observing this column
        entropy_after: Entropy after observing this column
        pair_coverage_after: Pairwise coverage after this step
    """

    col: ColName
    observed_value: Any
    suggestion: FeatureSuggestion
    cost: float
    cumulative_cost: float
    entropy_before: float
    entropy_after: float
    pair_coverage_after: float | None = None


class DisambiguationSession:
    """Interactive disambiguation session manager.

    Maintains CandidateState, queries a Policy for the next column,
    and updates with observations.

    Args:
        df: The data table
        candidate_rows: Initial candidate row indices
        prior: Prior probabilities over candidates
        policy: Policy for selecting next column
        feature_costs: Cost of querying each column
    """

    def __init__(
        self,
        df: pd.DataFrame,
        candidate_rows: Sequence[RowIndex],
        *,
        prior: Mapping[RowIndex, float] | None = None,
        policy: Policy,
        feature_costs: Mapping[ColName, float] | None = None,
    ) -> None:
        self.df = df
        self.policy = policy
        self.feature_costs = feature_costs or {}
        self._history: list[SessionStep] = []
        self._cumulative_cost = 0.0

        # Initialize state
        if prior:
            import numpy as np

            posterior = np.array(
                [prior.get(r, 0.0) for r in candidate_rows], dtype=float
            )
            posterior /= posterior.sum()
            self._state = CandidateState(
                candidate_rows=list(candidate_rows),
                posterior=posterior,
                observed_cols=set(),
                observed_values={},
            )
        else:
            self._state = CandidateState.uniform(candidate_rows)
        self._initial_state = self._state

    @property
    def state(self) -> CandidateState:
        """Current disambiguation state."""
        return self._state

    @property
    def history(self) -> list[SessionStep]:
        """History of all steps taken."""
        return self._history

    @property
    def cumulative_cost(self) -> float:
        """Total cost incurred so far."""
        return self._cumulative_cost

    @property
    def steps_taken(self) -> int:
        """Number of steps taken so far."""
        return len(self._history)

    def next_question(
        self,
        candidate_cols: Sequence[ColName] | None = None,
    ) -> FeatureSuggestion:
        """Ask the policy for the next best column.

        Does NOT update state yet - just returns the suggestion.

        Args:
            candidate_cols: Columns to consider

        Returns:
            Recommendation for next column
        """
        return self.policy.suggest(self.df, self._state, candidate_cols)

    def observe(self, col: ColName, value: Any) -> SessionStep:
        """Incorporate an observation into the state.

        Args:
            col: Column that was queried
            value: Observed value

        Returns:
            Record of this step
        """
        # Get the suggestion that led to this column (if available)
        # In real use, this would be stored from next_question()
        suggestion = FeatureSuggestion(col=col, score=0.0)

        # Record state before update
        entropy_before = self._state.entropy

        # Update state
        new_state = self._state.filter_candidates(self.df, col, value)

        # Compute metrics
        entropy_after = new_state.entropy
        cost = self.feature_costs.get(col, 1.0)
        self._cumulative_cost += cost

        # The survivors agree on every observed column by construction.
        # Measure progress on the original population at every step.
        pair_coverage = pairwise_coverage(
            self.df, self._initial_state.candidate_rows, list(new_state.observed_cols)
        )

        # Create step record
        step = SessionStep(
            col=col,
            observed_value=value,
            suggestion=suggestion,
            cost=cost,
            cumulative_cost=self._cumulative_cost,
            entropy_before=entropy_before,
            entropy_after=entropy_after,
            pair_coverage_after=pair_coverage,
        )

        # Update internal state
        self._state = new_state
        self._history.append(step)

        return step

    def run(
        self,
        stop: StopRules,
        *,
        candidate_cols: Sequence[ColName] | None = None,
        true_row: RowIndex | None = None,
    ) -> list[SessionStep]:
        """Run an entire session until a stop rule triggers.

        Args:
            stop: Stopping criteria
            candidate_cols: Columns to consider
            true_row: The true row index (for simulation).
                If None, picks the highest posterior candidate.

        Returns:
            Full sequence of steps taken
        """
        # Determine true row for simulation
        if true_row is None:
            # Use highest posterior candidate
            import numpy as np

            true_row = self._state.candidate_rows[int(np.argmax(self._state.posterior))]

        # Run session
        while True:
            # Check stopping conditions
            should_stop, _reason = stop.should_stop(
                self._state,
                self.steps_taken,
                self._cumulative_cost,
                self.df,
                self._initial_state.candidate_rows,
            )
            if should_stop:
                break

            # Get next suggestion
            suggestion = self.next_question(candidate_cols)
            if suggestion.col is None or suggestion.col in self._state.observed_cols:
                # No more columns to query
                break

            # Look up true value
            true_value = _cell(self.df, true_row, suggestion.col)

            # Observe and update
            self.observe(suggestion.col, true_value)

        return self._history

    def reset(self, candidate_rows: Sequence[RowIndex] | None = None) -> None:
        """Reset the session to initial state.

        Args:
            candidate_rows: New candidate rows. If None, reset to original candidates.
        """
        if candidate_rows is not None:
            self._initial_state = CandidateState.uniform(candidate_rows)
        self._state = self._initial_state
        self._history = []
        self._cumulative_cost = 0.0
