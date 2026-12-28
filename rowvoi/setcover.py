"""Weighted set cover: the solver engine shared by keys and RAG context selection.

Nothing here knows what an element *means*. :class:`~rowvoi.keys.KeyProblem` builds
a universe of row pairs on top of it; :mod:`rowvoi.rag.context` builds a universe of
claims. The seven strategies and the greedy path planner are common to both.
"""

import itertools
import logging
import math
import os
import random
import shutil
import time
from bisect import bisect_right
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal

# Type aliases
Element = Hashable
SetName = Hashable

Strategy = Literal["greedy", "exact", "ilp", "sa", "ga", "lp", "hybrid"]

logger = logging.getLogger(__name__)


def _required_count(total: int, epsilon: float) -> int:
    """Find the smallest acceptable covered count at the given tolerance."""
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1")
    if not total or epsilon == 0:
        return total
    # Compare the unresolved fraction directly. With one unresolved out
    # of three, 2/3 < 1 - 1/3 in floating point, yet the tolerance is met.
    first_too_many = bisect_right(range(total + 1), epsilon, key=lambda n: n / total)
    return total - (first_too_many - 1)


class SolverUnavailableError(RuntimeError):
    """No linear programming solver is usable.

    Raised rather than quietly substituting an approximate strategy: greedy is
    an approximation and ILP is exact, so returning one where the caller
    asked for the other is a silent correctness change.
    """


def _find_solver(pulp: ModuleType, *, time_limit: float | None = None) -> Any | None:
    """Return the first available pulp solver, or None if there is none.

    Args:
        pulp: The imported ``pulp`` module.
        time_limit: Seconds to allow the solver, passed through when set.

    Returns:
        A configured solver instance, or None when none is usable.
    """
    kwargs: dict[str, Any] = {"msg": False}
    if time_limit:
        kwargs["timeLimit"] = time_limit

    paths: list[str | None] = [None]
    for directory in os.get_exec_path():
        candidate = shutil.which("cbc", path=directory)
        if candidate and candidate not in paths:
            paths.append(candidate)
    for path in paths:
        try:
            solver = pulp.COIN_CMD(path=path, **kwargs)
            if solver.available() and _solver_runs(pulp, solver):
                return solver
        except Exception:
            logger.debug("CBC could not be initialized", exc_info=True)

    return None


def _solver_runs(pulp: ModuleType, solver: Any) -> bool:
    """Check the solver can actually solve, not merely that a binary exists.

    ``available()`` only looks for the executable. The CBC that ``pulp[cbc]``
    installs is architecture-specific, and a mismatched build is found and then
    killed by the OS, so the check has to be a solve rather than a lookup.

    Args:
        pulp: The imported ``pulp`` module.
        solver: A constructed solver instance.

    Returns:
        True when a one-variable problem solves cleanly.
    """
    try:
        probe = pulp.LpProblem("solver_probe", pulp.LpMinimize)
        probe += probe.add_variable("x", lowBound=0)
        stats = probe.solve(solver)
        return stats.status == pulp.LpSolveStatus.Optimal
    except Exception:
        logger.debug("solver %s could not solve a probe", solver, exc_info=True)
        return False


@dataclass
class CoverStep:
    """A single step in a cover path showing incremental progress.

    Attributes:
        name: The set added in this step
        newly_covered: Number of elements newly covered by this set
        cumulative_covered: Total elements covered up to and including this step
        total_elements: Size of the universe
        marginal_cost: Cost of adding this specific set
        cumulative_cost: Total cost up to and including this step
        newly_covered_weight: Weighted coverage gain (for weighted objectives)
        cumulative_covered_weight: Total weighted coverage so far
    """

    name: SetName
    newly_covered: int
    cumulative_covered: int
    total_elements: int
    marginal_cost: float
    cumulative_cost: float
    newly_covered_weight: float | None = None
    cumulative_covered_weight: float | None = None

    @property
    def coverage(self) -> float:
        """Fraction of the universe covered so far."""
        if self.total_elements == 0:
            return 1.0
        return self.cumulative_covered / self.total_elements


@dataclass
class CoverPath:
    """Ordered sequence of sets and their contribution to coverage/cost.

    Attributes:
        steps: Ordered list of steps showing incremental progress
        total_elements: Target universe size even when no step is possible
    """

    steps: list[CoverStep]
    total_elements: int = 0

    def names(self) -> list[SetName]:
        """Return the ordered list of set names in the path."""
        return [step.name for step in self.steps]

    def prefix_for_budget(self, budget: float) -> list[SetName]:
        """Return the longest prefix of sets whose cumulative_cost <= budget.

        Args:
            budget: Maximum allowed cumulative cost

        Returns:
            Sets that fit within the budget
        """
        result = []
        for step in self.steps:
            if step.cumulative_cost <= budget:
                result.append(step.name)
            else:
                break
        return result

    def prefix_for_epsilon(self, epsilon: float) -> list[SetName]:
        """Return the shortest prefix that leaves <= epsilon fraction uncovered.

        Args:
            epsilon: Maximum allowed fraction of uncovered elements

        Returns:
            Minimum sets needed to achieve (1-epsilon) coverage

        Raises:
            ValueError: If no prefix attains the requested coverage.
        """
        total = self.steps[0].total_elements if self.steps else self.total_elements
        target = _required_count(total, epsilon)
        if target == 0:
            return []
        for i, step in enumerate(self.steps):
            if step.cumulative_covered >= target:
                return self.names()[: i + 1]
        raise ValueError("Path cannot cover the requested number of elements")

    def coverage_curve(self) -> list[tuple[float, float]]:
        """Return the coverage curve as (cumulative_cost, coverage_fraction) points."""
        return [(step.cumulative_cost, step.coverage) for step in self.steps]


class SetCoverProblem:
    """Weighted set cover over an arbitrary universe.

    Args:
        sets: Maps each selectable set to the elements it covers
        universe: Elements that must be covered. If None, the union of all sets is used.
            Pass it explicitly when some elements are covered by no set (they then
            count against coverage rather than being silently ignored).
        costs: Cost of selecting each set. Missing entries default to 1.0

    Raises:
        ValueError: If any cost is negative or nonfinite.
    """

    def __init__(
        self,
        sets: Mapping[Any, Iterable[Any]],
        *,
        universe: Iterable[Any] | None = None,
        costs: Mapping[Any, float] | None = None,
    ) -> None:
        self.sets: dict[SetName, set[Element]] = {
            name: set(elements) for name, elements in sets.items()
        }
        self.names: list[SetName] = list(self.sets)
        if universe is None:
            self.universe: set[Element] = (
                set().union(*self.sets.values()) if self.sets else set()
            )
        else:
            self.universe = set(universe)
        self.costs = dict(costs or {})
        if any(not math.isfinite(c) or c < 0 for c in self.costs.values()):
            raise ValueError("Costs must be finite and nonnegative")

    def cost(self, name: SetName) -> float:
        """Cost of selecting one set (1.0 when unspecified)."""
        return self.costs.get(name, 1.0)

    def total_cost(self, names: Iterable[SetName]) -> float:
        """Total cost of a selection."""
        return sum(self.cost(name) for name in names)

    def covered(self, names: Iterable[SetName]) -> set[Element]:
        """Elements of the universe covered by a selection."""
        result: set[Element] = set()
        for name in names:
            if name in self.sets:
                result |= self.sets[name]
        return result & self.universe

    def coverage(self, names: Iterable[SetName]) -> float:
        """Fraction of the universe covered by a selection."""
        if not self.universe:
            return 1.0
        return len(self.covered(names)) / len(self.universe)

    def is_cover(self, names: Iterable[SetName], *, epsilon: float = 0.0) -> bool:
        """Whether a selection covers all but at most `epsilon` of the universe."""
        return len(self.covered(names)) >= _required_count(len(self.universe), epsilon)

    def solve(
        self,
        strategy: Strategy = "greedy",
        *,
        epsilon: float = 0.0,
        time_limit: float | None = None,
    ) -> list[SetName]:
        """Find a minimum-cost selection covering (1-epsilon) of the universe.

        An unproven optimum raises ``TimeoutError`` for exhaustive search or
        ``SolverUnavailableError`` for ILP.

        Args:
            strategy: Algorithm to use:
                - "greedy": greedy cost/gain ratio
                - "exact": brute force enumeration (only for small problems)
                - "ilp": Integer Linear Programming (requires pulp)
                - "sa": Simulated Annealing metaheuristic
                - "ga": Genetic Algorithm metaheuristic
                - "lp": Alias for greedy coverage
                - "hybrid": Combined SA+GA approach
            epsilon: Allow this fraction of the universe to remain uncovered
            time_limit: Maximum time in seconds

        Returns:
            Minimal (or near-minimal) selection

        Raises:
            ValueError: If the strategy, tolerance or coverage target is invalid.
        """
        target = _required_count(len(self.universe), epsilon)
        if target == 0:
            return []
        if len(self.covered(self.names)) < target:
            raise ValueError("No selection can meet the requested coverage")
        if strategy == "greedy":
            return self._greedy(epsilon)
        if strategy == "exact":
            return self._exact(epsilon, time_limit)
        if strategy == "ilp":
            return self._ilp(epsilon, time_limit)
        if strategy == "sa":
            return self._simulated_annealing(epsilon, time_limit)
        if strategy == "ga":
            return self._genetic_algorithm(epsilon, time_limit)
        if strategy == "lp":
            return self._lp_relaxation(epsilon, time_limit)
        if strategy == "hybrid":
            return self._hybrid_sa_ga(epsilon, time_limit)
        raise ValueError(f"Unknown strategy: {strategy}")

    def _greedy(self, epsilon: float) -> list[SetName]:
        """Greedy set cover algorithm."""
        if not self.universe:
            return []

        selected: list[SetName] = []
        uncovered = self.universe.copy()
        target_covered = _required_count(len(self.universe), epsilon)

        while len(self.universe) - len(uncovered) < target_covered:
            best_name = None
            best_cost_ratio = float("inf")

            for name in self.names:
                if name in selected:
                    continue
                gain = len(uncovered & self.sets[name])
                if gain > 0:
                    cost_ratio = self.cost(name) / gain
                    if cost_ratio < best_cost_ratio:
                        best_name = name
                        best_cost_ratio = cost_ratio

            if best_name is None:
                break

            selected.append(best_name)
            uncovered -= self.sets[best_name]

        return selected

    def _exact(self, epsilon: float, time_limit: float | None) -> list[SetName]:
        """Exact solution via brute force enumeration, minimizing *cost*.

        Subsets are enumerated by increasing size, but a solution of the
        smallest size is not necessarily the cheapest one -- with non-uniform
        costs, two cheap sets can beat one expensive set that covers
        everything. So we keep searching until no larger subset could possibly
        undercut the incumbent: any subset of size k costs at least
        ``k * min_cost``, which gives an admissible cutoff. Under uniform costs
        that cutoff fires immediately after the first feasible size, so this is
        no slower than stopping at the smallest cover.
        """
        if not self.universe:
            return []

        target_covered = _required_count(len(self.universe), epsilon)
        best = None
        best_cost = float("inf")
        start_time = time.monotonic()

        min_cost = min((self.cost(name) for name in self.names), default=0.0)

        for size in range(1, len(self.names) + 1):
            # No subset this large or larger can beat the incumbent
            if best is not None and min_cost > 0 and size * min_cost >= best_cost:
                break

            for subset in itertools.combinations(self.names, size):
                if (
                    time_limit is not None
                    and time.monotonic() - start_time >= time_limit
                ):
                    raise TimeoutError("Exact cover search did not prove optimality")
                covered: set[Element] = set()
                cost = 0.0
                for name in subset:
                    covered |= self.sets[name]
                    cost += self.cost(name)

                if len(covered & self.universe) >= target_covered and cost < best_cost:
                    best = list(subset)
                    best_cost = cost

        if best is None:
            raise ValueError("No selection can meet the requested coverage")
        return best

    def _ilp(self, epsilon: float, time_limit: float | None) -> list[SetName]:
        """Integer Linear Programming solution.

        Args:
            epsilon: Fraction of the universe permitted to remain uncovered.
            time_limit: Maximum seconds to allow the solver.

        Returns:
            A minimum-cost selection.

        Raises:
            SolverUnavailableError: If pulp is not installed, or no LP solver
                is usable. Deliberately not downgraded to greedy: ILP is exact
                and greedy is an approximation, so silently swapping them would
                make `optimality_gap` in the evaluation results meaningless.
        """
        try:
            import pulp
        except ImportError as exc:
            raise SolverUnavailableError(
                "The 'ilp' strategy needs pulp, which is not installed. "
                'Install it with: pip install "rowvoi[optimization]"'
            ) from exc

        if not self.universe:
            return []

        solver = _find_solver(pulp, time_limit=time_limit)
        if solver is None:
            raise SolverUnavailableError(
                "pulp is installed but no LP solver is available. Install CBC "
                'with: pip install "pulp[cbc]"'
            )

        prob = pulp.LpProblem("SetCover", pulp.LpMinimize)

        # Decision variables: x[name] = 1 if that set is selected. Index-based
        # variable names keep pulp happy with arbitrary hashable set names.
        x = {
            name: prob.add_variable(f"x_{i}", cat="Binary")
            for i, name in enumerate(self.names)
        }

        # Objective: minimize total cost
        prob += pulp.lpSum(x[name] * self.cost(name) for name in self.names)

        elements = sorted(self.universe, key=repr)
        covering = {
            element: [name for name in self.names if element in self.sets[name]]
            for element in elements
        }

        if epsilon == 0:
            # Exact coverage constraints
            for element in elements:
                if covering[element]:
                    prob += pulp.lpSum(x[name] for name in covering[element]) >= 1
        else:
            # Relaxed: count covered elements
            target = _required_count(len(self.universe), epsilon)
            y = {
                element: prob.add_variable(f"y_{i}", cat="Binary")
                for i, element in enumerate(elements)
            }
            for element in elements:
                if covering[element]:
                    prob += y[element] <= pulp.lpSum(
                        x[name] for name in covering[element]
                    )
                else:
                    prob += y[element] == 0
            prob += pulp.lpSum(y[element] for element in elements) >= target

        stats = prob.solve(solver)

        if stats.status == pulp.LpSolveStatus.Optimal:
            # An unset variable reads back as None rather than 0.0.
            chosen = [name for name in self.names if (x[name].value() or 0.0) > 0.5]
            if self.is_cover(chosen, epsilon=epsilon):
                return chosen
        raise SolverUnavailableError("ILP did not certify a feasible optimum")

    def _simulated_annealing(
        self, epsilon: float, time_limit: float | None
    ) -> list[SetName]:
        """Use Simulated Annealing metaheuristic."""
        if not self.universe:
            return []

        # Start with greedy solution
        current = set(self._greedy(epsilon))
        current_cost = self.total_cost(current)
        best = current.copy()
        best_cost = current_cost

        target_covered = _required_count(len(self.universe), epsilon)
        temperature = 10.0
        cooling_rate = 0.95
        start_time = time.time()

        while temperature > 0.01:
            if time_limit and time.time() - start_time > time_limit:
                break

            # Generate neighbor
            neighbor = current.copy()
            if random.random() < 0.5 and len(neighbor) > 1:
                neighbor.remove(random.choice(list(neighbor)))
            else:
                candidates = [n for n in self.names if n not in neighbor]
                if candidates:
                    neighbor.add(random.choice(candidates))

            # Check if neighbor is valid
            if len(self.covered(neighbor)) >= target_covered:
                neighbor_cost = self.total_cost(neighbor)
                delta = neighbor_cost - current_cost

                if delta < 0 or random.random() < math.exp(-delta / temperature):
                    current = neighbor
                    current_cost = neighbor_cost

                    if current_cost < best_cost:
                        best = current.copy()
                        best_cost = current_cost

            temperature *= cooling_rate

        return list(best)

    def _genetic_algorithm(
        self, epsilon: float, time_limit: float | None
    ) -> list[SetName]:
        """Genetic Algorithm metaheuristic."""
        if not self.universe:
            return []

        target_covered = _required_count(len(self.universe), epsilon)
        population_size = 50
        generations = 100
        mutation_rate = 0.1
        start_time = time.time()

        # Initialize population with the greedy solution plus random valid ones
        population = [set(self._greedy(epsilon))]

        while len(population) < population_size:
            if time_limit and time.time() - start_time > time_limit:
                break

            individual: set[SetName] = set()
            uncovered = self.universe.copy()

            while len(self.universe) - len(uncovered) < target_covered:
                candidates = [n for n in self.names if n not in individual]
                if not candidates:
                    break
                name = random.choice(candidates)
                individual.add(name)
                uncovered -= self.sets[name]

            if len(self.universe) - len(uncovered) >= target_covered:
                population.append(individual)

        best = min(population, key=self.total_cost)

        for _ in range(generations):
            if len(population) < 3 or (
                time_limit and time.time() - start_time > time_limit
            ):
                break

            # Selection and crossover
            new_population = [best]  # Elitism

            while len(new_population) < population_size:
                # Tournament selection
                parent1 = min(random.sample(population, 3), key=self.total_cost)
                parent2 = min(random.sample(population, 3), key=self.total_cost)

                # Crossover
                child = {n for n in parent1 | parent2 if random.random() < 0.5}

                # Mutation
                if random.random() < mutation_rate:
                    if random.random() < 0.5 and len(child) > 1:
                        child.remove(random.choice(list(child)))
                    else:
                        candidates = [n for n in self.names if n not in child]
                        if candidates:
                            child.add(random.choice(candidates))

                # If every set is required, random crossover can take
                # exponentially many attempts to produce a feasible child.
                if len(self.covered(child)) < target_covered:
                    child = parent1
                new_population.append(child)

            population = new_population
            current_best = min(population, key=self.total_cost)
            if self.total_cost(current_best) < self.total_cost(best):
                best = current_best

        return list(best)

    def _lp_relaxation(
        self,
        epsilon: float,
        # Every strategy method shares the (epsilon, time_limit) signature so
        # solve() can dispatch uniformly; greedy has no time budget to spend.
        time_limit: float | None,  # noqa: ARG002
    ) -> list[SetName]:
        """Alias for greedy coverage."""
        # For simplicity, fall back to greedy
        # A full implementation would use scipy.optimize.linprog or similar
        return self._greedy(epsilon)

    def _hybrid_sa_ga(self, epsilon: float, time_limit: float | None) -> list[SetName]:
        """Hybrid SA+GA approach: run both, keep the cheaper."""
        half_time = time_limit / 2 if time_limit else None
        sa_result = set(self._simulated_annealing(epsilon, half_time))
        ga_result = set(self._genetic_algorithm(epsilon, half_time))

        if self.total_cost(sa_result) <= self.total_cost(ga_result):
            return list(sa_result)
        return list(ga_result)

    def element_weights(
        self, weighting: Literal["uniform", "idf"] = "uniform"
    ) -> dict[Element, float]:
        """Per-element weights used by the path planner.

        "idf" gives elements covered by fewer sets a higher weight, so scarce
        coverage is prioritized. Elements covered by no set get weight 1.0.
        """
        if weighting != "idf":
            return dict.fromkeys(self.universe, 1.0)

        weights = {}
        for element in self.universe:
            n_covering = sum(1 for name in self.names if element in self.sets[name])
            weights[element] = 1.0 / n_covering if n_covering else 1.0
        return weights

    def plan_path(
        self,
        *,
        objective: Literal["coverage", "entropy"] = "coverage",
        weighting: Literal["uniform", "idf"] = "uniform",
    ) -> CoverPath:
        """Build a greedy ordering of sets, tracking coverage and cost per step.

        Unlike :meth:`solve`, which returns an unordered selection, this returns
        the order in which to acquire sets — so callers can cut the sequence at
        a budget or a coverage target.

        Args:
            objective: - "coverage": gain = weighted newly covered elements
                - "entropy": gain = reduction in log2(1 + uncovered count)
            weighting: - "uniform": all elements weighted equally
                - "idf": elements covered by fewer sets weighted higher

        Returns:
            Ordered sequence with coverage information
        """
        if not self.universe:
            return CoverPath(steps=[])

        weights = self.element_weights(weighting)

        selected: list[SetName] = []
        uncovered = self.universe.copy()
        steps: list[CoverStep] = []
        cumulative_cost = 0.0
        cumulative_covered = 0

        while uncovered and len(selected) < len(self.names):
            best_name = None
            best_score = -float("inf")

            for name in self.names:
                if name in selected:
                    continue

                newly_covered = uncovered & self.sets[name]
                if not newly_covered:
                    continue

                cost = self.cost(name)

                if objective == "coverage":
                    weighted_gain = sum(weights[e] for e in newly_covered)
                    score = weighted_gain / cost if cost else math.inf
                else:  # entropy
                    # A count-based proxy, independent of any posterior on rows.
                    gain = math.log2(1 + len(uncovered)) - math.log2(
                        1 + len(uncovered) - len(newly_covered)
                    )
                    score = gain / cost if cost else math.inf

                if score > best_score:
                    best_name = name
                    best_score = score

            if best_name is None:
                break

            newly_covered = uncovered & self.sets[best_name]
            selected.append(best_name)
            uncovered -= newly_covered
            cost = self.cost(best_name)
            cumulative_cost += cost
            cumulative_covered += len(newly_covered)

            steps.append(
                CoverStep(
                    name=best_name,
                    newly_covered=len(newly_covered),
                    cumulative_covered=cumulative_covered,
                    total_elements=len(self.universe),
                    marginal_cost=cost,
                    cumulative_cost=cumulative_cost,
                    newly_covered_weight=(
                        sum(weights[e] for e in newly_covered)
                        if weighting == "idf"
                        else None
                    ),
                    cumulative_covered_weight=(
                        sum(weights[e] for e in (self.universe - uncovered))
                        if weighting == "idf"
                        else None
                    ),
                )
            )

        return CoverPath(steps=steps, total_elements=len(self.universe))


def solve_set_cover(
    sets: Mapping[Any, Iterable[Any]],
    *,
    universe: Iterable[Any] | None = None,
    costs: Mapping[Any, float] | None = None,
    strategy: Strategy = "greedy",
    epsilon: float = 0.0,
    time_limit: float | None = None,
) -> list[SetName]:
    """Solve a weighted set cover instance.

    Convenience wrapper around :meth:`SetCoverProblem.solve`.
    """
    problem = SetCoverProblem(sets, universe=universe, costs=costs)
    return problem.solve(strategy, epsilon=epsilon, time_limit=time_limit)


def coverage_of(
    sets: Mapping[Any, Iterable[Any]],
    selection: Sequence[SetName],
    *,
    universe: Iterable[Any] | None = None,
) -> float:
    """Fraction of the universe covered by `selection`."""
    return SetCoverProblem(sets, universe=universe).coverage(selection)
