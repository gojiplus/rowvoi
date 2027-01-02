"""Exercise edge cases in query selection, simulation, and evaluation."""

import numpy as np
import pandas as pd
import pytest

from rowvoi import (
    CandidateMIPolicy,
    CandidateState,
    DisambiguationSession,
    GreedyCoveragePolicy,
    RowVoiModel,
    StopRules,
)
from rowvoi.prob_keys import plan_key_path_probabilistic
from rowvoi.rag import RetrievalSession, answer_likelihoods
from rowvoi.setcover import SetCoverProblem


def test_skip_observed_column():
    df = pd.DataFrame({"a": [0, 0]})
    model = RowVoiModel(noise=0.2).fit(df)
    state = CandidateState.uniform([0, 1])
    state.observed_cols.add("a")
    assert model.suggest_next_feature(df, state, candidate_cols=["a"]) is None


def test_constant_distribution():
    model = RowVoiModel(noise=0.2).fit(pd.DataFrame({"a": [0, 0]}))
    assert model._conditional_value_distribution("a", [0], 0) == {0: 1.0}


def test_prior_restored():
    session = RetrievalSession({"q": [0, 1]}, prior=[1, 3])
    session.reset()
    np.testing.assert_allclose(session.state.posterior, [0.25, 0.75])
    with pytest.raises(ValueError, match="positive total mass"):
        session.reset(prior=[0, 0])


def test_noisy_unexpected_answer():
    assert np.all(answer_likelihoods({"q": [0, 0]}, "q", 1, noise=0.2) > 0)


def test_positional_simulation():
    df = pd.DataFrame({"a": [0, 1]}, index=[4, 8])
    session = DisambiguationSession(df, [0, 1], policy=GreedyCoveragePolicy())
    session.run(StopRules(), true_row=1)
    assert session.state.candidate_rows == [1]


@pytest.mark.parametrize("objective", ["coverage", "entropy"])
def test_free_set(objective):
    problem = SetCoverProblem({"free": [1, 2]}, costs={"free": 0})
    assert problem.plan_path(objective=objective).names() == ["free"]


def test_entropy_selection():
    df = pd.DataFrame({"constant": [1, 1], "key": [1, 2]})
    path = plan_key_path_probabilistic(
        df, [0, 1], RowVoiModel().fit(df), objective="expected_entropy_reduction"
    )
    assert path.steps[0].col == "key"


def test_infeasible_exact_cover():
    with pytest.raises(ValueError, match="infeasible"):
        SetCoverProblem({"a": [1]}, universe=[1, 2]).solve("exact")


def test_exact_timeout():
    with pytest.raises(TimeoutError):
        SetCoverProblem({"a": [1]}).solve("exact", time_limit=0)


@pytest.mark.parametrize("policy", [CandidateMIPolicy(), GreedyCoveragePolicy()])
def test_last_candidate_skips_observed(policy):
    state = CandidateState.uniform([0])
    state.observed_cols.add("a")
    assert policy.suggest(pd.DataFrame({"a": [1], "b": [2]}), state).col == "b"


def test_reset_restores_prior_and_rows():
    session = DisambiguationSession(
        pd.DataFrame({"a": [0, 1]}),
        [0, 1],
        prior={0: 0.25, 1: 0.75},
        policy=GreedyCoveragePolicy(),
    )
    session.observe("a", 0)
    session.reset()
    assert session.state.candidate_rows == [0, 1]
    np.testing.assert_allclose(session.state.posterior, [0.25, 0.75])


def test_entropy_uses_posterior():
    df = pd.DataFrame({"informative": [0, 0, 1], "constant": [9, 9, 9]})
    state = CandidateState([0, 1, 2], np.array([0.9, 0.05, 0.05]), set(), {})
    policy = GreedyCoveragePolicy(
        costs={"informative": 1, "constant": 100}, objective="entropy"
    )
    assert policy.suggest(df, state).col == "informative"


@pytest.mark.parametrize("strategy", ["ga", "hybrid"])
def test_infeasible_population(strategy):
    with pytest.raises(ValueError, match="infeasible"):
        SetCoverProblem({"a": [1]}, universe=[1, 2]).solve(strategy, time_limit=0.01)
