"""Unit tests for the pickle-free state serializers (`neps.state._serialize`)."""

from __future__ import annotations

import json

import pytest

from neps.space.neps_spaces.parameters import (
    Categorical,
    Float,
    Integer,
    IntegerFidelity,
    Operation,
    PipelineSpace,
)
from neps.state._serialize import (
    is_json_serializable_space,
    optimizer_state_from_dict,
    optimizer_state_to_dict,
    pipeline_space_from_dict,
    pipeline_space_to_dict,
    seed_snapshot_from_dict,
    seed_snapshot_to_dict,
    spaces_equivalent,
    trial_from_dict,
    trial_to_dict,
    verify_space_roundtrip,
)
from neps.state.optimizer import BudgetInfo, OptimizationState
from neps.state.seed_snapshot import SeedSnapshot
from neps.state.trial import State, Trial


def _identity(a):
    return a


def _is_json(obj: object) -> None:
    # Raises TypeError if not JSON-serializable.
    json.dumps(obj)


def test_seed_snapshot_roundtrip_is_json_and_equal() -> None:
    snap = SeedSnapshot.new_capture()
    d = seed_snapshot_to_dict(snap)
    _is_json(d)
    restored = seed_snapshot_from_dict(json.loads(json.dumps(d)))
    assert restored == snap


@pytest.mark.parametrize(
    "budget",
    [None, BudgetInfo(worker_cost_to_spend=10, used_cost_budget=1.5, used_evaluations=3)],
)
@pytest.mark.parametrize("shared_state", [None, {}, {"a": "b"}])
def test_optimizer_state_roundtrip(budget, shared_state) -> None:
    state = OptimizationState(
        budget=budget,
        seed_snapshot=SeedSnapshot.new_capture(),
        shared_state=shared_state,
        worker_ids=["w1", "w2"],
    )
    d = optimizer_state_to_dict(state)
    _is_json(d)
    restored = optimizer_state_from_dict(json.loads(json.dumps(d)))
    assert restored.budget == state.budget
    assert restored.seed_snapshot == state.seed_snapshot
    assert restored.shared_state == state.shared_state
    assert restored.worker_ids == state.worker_ids


def test_optimizer_state_rejects_non_json_shared_state() -> None:
    state = OptimizationState(
        budget=None,
        seed_snapshot=SeedSnapshot.new_capture(),
        shared_state={"bad": object()},
    )
    with pytest.raises(TypeError, match="shared_state"):
        optimizer_state_to_dict(state)


def _flat_space() -> PipelineSpace:
    class Space(PipelineSpace):
        x = Float(0.0, 1.0, log=True)
        n = Integer(1, 10)
        c = Categorical(["a", "b", "c"])
        prior_f = Float(0.0, 1.0, prior=0.3, prior_confidence="medium")
        cat_prior = Categorical(["p", "q"], prior=1, prior_confidence="high")
        fid = IntegerFidelity(1, 50)
        const = 42

    return Space()


def test_flat_space_detected_and_roundtrips() -> None:
    space = _flat_space()
    assert is_json_serializable_space(space)
    assert verify_space_roundtrip(space)
    d = pipeline_space_to_dict(space)
    _is_json(d)
    rebuilt = pipeline_space_from_dict(json.loads(json.dumps(d)))
    assert spaces_equivalent(space, rebuilt)
    assert set(d["params"]) == {"x", "n", "c", "prior_f", "cat_prior", "fid", "const"}


def test_operation_space_is_not_json_serializable() -> None:
    class NAS(PipelineSpace):
        op = Operation(operator=_identity, args=None, kwargs=None)

    space = NAS()
    assert not is_json_serializable_space(space)
    # spaces_equivalent still works via the in-memory pickle fallback.
    assert spaces_equivalent(space, space)


def test_classic_search_space_roundtrips() -> None:
    from neps.space.parameters import (
        HPOCategorical,
        HPOConstant,
        HPOFloat,
        HPOInteger,
    )
    from neps.space.search_space import SearchSpace

    space = SearchSpace(
        {
            "a": HPOFloat(0.01, 1.0, log=True),
            "b": HPOInteger(1, 10),
            "c": HPOCategorical(["x", "y", "z"], prior="y", prior_confidence="high"),
            "d": HPOConstant(42),
        }
    )
    assert is_json_serializable_space(space)
    assert verify_space_roundtrip(space)
    d = pipeline_space_to_dict(space)
    _is_json(d)
    rebuilt = pipeline_space_from_dict(json.loads(json.dumps(d)))
    assert isinstance(rebuilt, SearchSpace)
    assert spaces_equivalent(space, rebuilt)
    assert set(rebuilt.elements) == {"a", "b", "c", "d"}


def test_spaces_equivalent_detects_difference() -> None:
    class A(PipelineSpace):
        x = Float(0.0, 1.0)

    class B(PipelineSpace):
        x = Float(0.0, 2.0)

    assert not spaces_equivalent(A(), B())
    assert spaces_equivalent(A(), A())


def _trial(source: str = "run") -> Trial:
    t = Trial.new(
        trial_id="7",
        config={"x": 0.5, "n": 3},
        location="loc",
        previous_trial=None,
        previous_trial_location=None,
        time_sampled=1.0,
        worker_id="w0",
    )
    t.source = source  # type: ignore[assignment]
    report = t.set_complete(
        report_as="success",
        time_end=2.0,
        objective_to_minimize=0.25,
        cost=1.0,
        learning_curve=[0.5, 0.25],
        err=None,
        tb=None,
        extra={"k": "v"},
        evaluation_duration=1.0,
    )
    t.report = report
    return t


def test_trial_roundtrip_preserves_source_and_report() -> None:
    t = _trial(source="imported")
    d = trial_to_dict(t)
    _is_json(d)
    restored = trial_from_dict(json.loads(json.dumps(d)))
    assert restored.source == "imported"
    assert restored.metadata.state == State.SUCCESS
    assert restored.report is not None
    assert restored.report.objective_to_minimize == 0.25
    assert restored.config == {"x": 0.5, "n": 3}
    assert restored.report.extra == {"k": "v"}
