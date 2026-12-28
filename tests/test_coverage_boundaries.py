"""Cross-check the solver, public checker, acquisition and reported metrics."""

from itertools import combinations, product
from math import inf, nan, nextafter

import pandas as pd
import pytest

from rowvoi import (
    CandidateMIPolicy,
    CandidateState,
    GreedyCoveragePolicy,
    KeyProblem,
    compute_gold_key,
    evaluate_keys,
    find_key,
    plan_key_path,
)
from rowvoi.keys import pairwise_coverage
from rowvoi.setcover import SetCoverProblem


def test_unrelated_float_column_preserves_int_ids():
    first = 2**53
    df = pd.DataFrame({"noise": [0.5, 0.5], "id": [first, first + 1]}, index=[7, 8])
    state = CandidateState.uniform([0, 1])
    for frame in (df[["id"]], df):
        assert find_key(frame, [0, 1], strategy="exact") == ["id"]
        assert pairwise_coverage(frame, [0, 1], ["id"]) == 1
        assert state.filter_candidates(frame, "id", first + 1).unique_row == 1
        for policy in (GreedyCoveragePolicy(), CandidateMIPolicy()):
            assert policy.suggest(frame, state).col == "id"


@pytest.mark.parametrize("missing", [nan, pd.NaT, pd.NA, None])
def test_missing_values_are_one_category(missing):
    df = pd.DataFrame({"x": [missing, missing, "seen"]})
    rows = [0, 1, 2]
    state = CandidateState.uniform(rows)
    assert state.filter_candidates(df, "x", pd.NA).candidate_rows == [0, 1]
    assert pairwise_coverage(df, rows, ["x"]) == 2 / 3
    assert CandidateMIPolicy().compute_mi(df, CandidateState.uniform([0, 1]), "x") == 0
    with pytest.raises(ValueError, match="cover"):
        compute_gold_key(df, rows)
    assert find_key(df, rows, epsilon_pairs=1 / 3) == ["x"]
    path = plan_key_path(df, rows)
    assert path.prefix_for_epsilon_pairs(1 / 3) == ["x"]
    with pytest.raises(ValueError, match="cover"):
        path.prefix_for_epsilon_pairs(nextafter(1 / 3, 0))


def test_all_customer_keys_agree_with_duplicate_detection():
    from pathlib import Path

    df = pd.read_csv(Path(__file__).parents[1] / "examples/data/customers_sample.csv")
    problem = KeyProblem(df, range(len(df)))
    for size in range(1, len(df.columns) + 1):
        for cols in combinations(df.columns, size):
            assert problem.is_key(cols) == (not df.duplicated(list(cols)).any())


def test_exhaustive_three_element_covers():
    # The reference checks each element independently, including selections
    # of size zero and elements that no set covers.
    universe = range(3)
    subsets = [set(c) for size in range(4) for c in combinations(universe, size)]
    for left, right in product(subsets, repeat=2):
        sets = {"a": left, "b": right}
        costs = {"a": 1, "b": 3}
        problem = SetCoverProblem(sets, universe=universe, costs=costs)
        for epsilon in (0, nextafter(1 / 3, 0), 1 / 3, 2 / 3, 1):
            feasible = []
            for names in ([], ["a"], ["b"], ["a", "b"]):
                missed = sum(
                    all(e not in sets[name] for name in names) for e in universe
                )
                assert problem.is_cover(names, epsilon=epsilon) == (
                    missed / 3 <= epsilon
                )
                if missed / 3 <= epsilon:
                    feasible.append(sum(costs[name] for name in names))
            if feasible:
                solution = problem.solve("exact", epsilon=epsilon)
                assert problem.total_cost(solution) == min(feasible)
            else:
                with pytest.raises(ValueError, match="cover"):
                    problem.solve("exact", epsilon=epsilon)


@pytest.mark.parametrize(
    "strategy", ["greedy", "exact", "ilp", "sa", "ga", "lp", "hybrid"]
)
def test_unreachable_target_and_empty_cover(strategy):
    problem = SetCoverProblem({"a": {1}, "b": {2}}, universe={1, 2, 3})
    with pytest.raises(ValueError, match="cover"):
        problem.solve(strategy)
    assert problem.solve(strategy, epsilon=1) == []
    path = problem.plan_path()
    assert set(path.prefix_for_epsilon(1 / 3)) == {"a", "b"}
    assert path.prefix_for_epsilon(1) == []


def test_no_reachable_elements_and_search_limits():
    problem = SetCoverProblem({"a": set()}, universe={1})
    with pytest.raises(ValueError, match="cover"):
        problem.plan_path().prefix_for_epsilon(0)
    df = pd.DataFrame({"x": [nan, nan]})
    with pytest.raises(ValueError, match="cover"):
        plan_key_path(df, [0, 1]).prefix_for_epsilon_pairs(0)
    required = SetCoverProblem({i: {i} for i in range(30)})
    assert set(required.solve("ga")) == set(range(30))
    with pytest.raises(TimeoutError):
        required.solve("exact", time_limit=0)


@pytest.mark.parametrize("bad", [-1, nan, inf])
def test_cost_and_tolerance_validation(bad):
    with pytest.raises(ValueError, match="Costs"):
        SetCoverProblem({"a": {0}}, costs={"a": bad})
    problem = SetCoverProblem({"a": {0}}, costs={"a": 0})
    assert problem.plan_path().prefix_for_epsilon(0) == ["a"]
    with pytest.raises(ValueError, match="epsilon"):
        problem.solve(epsilon=bad)


def test_evaluation_compares_feasible_keys_under_same_costs_and_tolerance():
    df = pd.DataFrame({"id": [1, 2, 3], "group": [1, 1, 0]})
    trials = [[0, 1, 2]]
    methods = {"full": lambda *_: ["id"], "empty": lambda *_: []}
    full, empty = evaluate_keys(
        df,
        trials,
        methods,
        costs={"id": 5},
        epsilon_pairs=1 / 3,
        gold_solver=compute_gold_key,
    )
    assert full.gold_key == ["group"]
    assert full.optimality_gap == 4
    assert empty.optimality_gap is None
    full, _ = evaluate_keys(df, trials, methods, gold_solver=lambda *_: [])
    assert full.gold_key is None
    assert full.optimality_gap is None


def test_session_measures_progress_against_original_population():
    from rowvoi import DisambiguationSession, StopRules

    df = pd.DataFrame({"x": [0, 0, 1], "y": [0, 1, 1]}, index=[10, 20, 30])
    session = DisambiguationSession(
        df, [0, 1, 2], policy=GreedyCoveragePolicy(), prior={0: 2, 1: 1, 2: 1}
    )
    steps = session.run(StopRules(epsilon_pairs=1 / 3), true_row=1)
    assert len(steps) == 1
    assert steps[0].pair_coverage_after == 2 / 3
    assert session.state.candidate_rows == [0, 1]
    session.reset()
    assert session.state.candidate_rows == [0, 1, 2]
    assert session.state.posterior == pytest.approx([0.5, 0.25, 0.25])
    steps = session.run(StopRules(target_unique=False, max_steps=5), true_row=1)
    assert len(steps) == 2


def test_entropy_uses_answer_probabilities_and_divides_by_cost_once():
    import numpy as np

    df = pd.DataFrame({"equal_size": [1, 1, 0, 0], "equal_mass": [1, 0, 0, 0]})
    state = CandidateState([0, 1, 2, 3], np.array([0.5, 0.4, 0.05, 0.05]), set(), {})
    costs = {"equal_size": 2, "equal_mass": 2}
    for policy in (
        GreedyCoveragePolicy(objective="entropy", costs=costs),
        CandidateMIPolicy(costs=costs),
    ):
        suggestion = policy.suggest(df, state)
        assert suggestion.col == "equal_mass"
        assert suggestion.score == pytest.approx(0.5)
        assert suggestion.cost_adjusted_score == pytest.approx(0.5)


def test_stopped_ilp_cannot_be_used_as_optimum(monkeypatch):
    from types import SimpleNamespace

    from rowvoi import SolverUnavailableError

    pulp = pytest.importorskip("pulp")
    monkeypatch.setattr("rowvoi.setcover._find_solver", lambda *_, **kwargs: object())
    monkeypatch.setattr(
        pulp.LpProblem,
        "solve",
        lambda *_: SimpleNamespace(status=pulp.LpSolveStatus.Stopped),
    )
    with pytest.raises(SolverUnavailableError, match="certify"):
        SetCoverProblem({"a": {1}}).solve("ilp")
