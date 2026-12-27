"""NOTE: These tests are pretty specific to the filebased state implementation.
This could be generalized if we end up with a server based implementation but
for now we're just testing the filebased implementation.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from pytest_cases import case, fixture, parametrize, parametrize_with_cases

import neps
from neps.optimizers import (
    AskFunction,
    OptimizerInfo,
    PredefinedOptimizers,
    load_optimizer,
)
from neps.optimizers.ask_and_tell import AskAndTell
from neps.space import SearchSpace
from neps.space.neps_spaces.parameters import (
    Categorical,
    Float,
    Integer,
    IntegerFidelity,
    PipelineSpace,
)
from neps.state import BudgetInfo, NePSState, OptimizationState, SeedSnapshot
from neps.state.err_dump import ErrDump
from neps.state.filebased import ReaderWriterErrDump
from neps.state.neps_state import TrialRepo
from neps.state.trial import Report, Trial
from neps.utils.files import atomic_write


@case
def case_search_space_no_fid() -> PipelineSpace:
    class Space(PipelineSpace):
        a = Float(0, 1)
        b = Categorical(("a", "b", "c"))
        c = "a"
        d = Integer(0, 10)

    return Space()


@case
def case_search_space_with_fid() -> PipelineSpace:
    class SpaceFid(PipelineSpace):
        a = Float(0, 1)
        b = Categorical(("a", "b", "c"))
        c = "a"
        d = Integer(0, 10)
        e = IntegerFidelity(1, 10)

    return SpaceFid()


@case
def case_search_space_no_fid_with_prior() -> PipelineSpace:
    class SpacePrior(PipelineSpace):
        a = Float(0, 1, prior=0.5, prior_confidence="medium")
        b = Categorical(("a", "b", "c"), prior=0, prior_confidence="medium")
        c = "a"
        d = Integer(0, 10, prior=5, prior_confidence="medium")

    return SpacePrior()


@case
def case_search_space_fid_with_prior() -> PipelineSpace:
    class SpaceFidPrior(PipelineSpace):
        a = Float(0, 1, prior=0.5, prior_confidence="medium")
        b = Categorical(("a", "b", "c"), prior=0, prior_confidence="medium")
        c = "a"
        d = Integer(0, 10, prior=5, prior_confidence="medium")
        e = IntegerFidelity(1, 10)

    return SpaceFidPrior()


# See issue #121
JUST_SKIP = [
    "multifidelity_tpe",
]

# There's no programattic way to check if a class requires or
# doesnt support a fidelity/prior.
# See issue #118, #119, #120
# For now, keep these lists up to date manually and xfail the tests
# that require a fidelity/prior.
REQUIRES_FIDELITY = [
    "successive_halving",
    "asha",
    "hyperband",
    "async_hb",
    "ifbo",
    "priorband",
    "moasha",
    "mo_hyperband",
    "neps_priorband",
    "neps_hyperband",
]
NO_DEFAULT_FIDELITY_SUPPORT = [
    "random_search",
    "grid_search",
    "bayesian_optimization",
    "pibo",
    "neps_random_search",
    "complex_random_search",
    "neps_regularized_evolution",
]
NO_DEFAULT_PRIOR_SUPPORT = [
    "grid_search",
    "bayesian_optimization",
    "ifbo",
    "successive_halving",
    "asha",
    "hyperband",
    "async_hb",
    "random_search",
    "moasha",
    "mo_hyperband",
    "neps_random_search",
    "complex_random_search",
    "neps_regularized_evolution",
]
REQUIRES_PRIOR = [
    "pibo",
    "priorband",
]

REQUIRES_FIDELITY_MO = [
    "moasha",
    "mo_hyperband",
]

REQUIRES_MO_PRIOR = [
    "primo",
]

REQUIRES_NEPS_SPACE = [
    "neps_priorband",
    "neps_random_search",
    "complex_random_search",
    "neps_hyperband",
    "neps_regularized_evolution",
    "neps_local_and_incumbent",
]

REQUIRES_ADDTIONAL_SETUP = ["neps_local_and_incumbent"]


@fixture
@parametrize("key", list(PredefinedOptimizers.keys()))
@parametrize_with_cases("search_space", cases=".", prefix="case_search_space")
def optimizer_and_key_and_search_space(
    key: str, search_space: PipelineSpace
) -> tuple[AskFunction, str, PipelineSpace | SearchSpace]:
    if key in JUST_SKIP:
        pytest.xfail(f"{key} is not instantiable")

    if key in NO_DEFAULT_PRIOR_SUPPORT and search_space.has_priors():
        pytest.xfail(f"{key} crashed with a prior")

    if search_space.fidelity_attrs and key in NO_DEFAULT_FIDELITY_SUPPORT:
        pytest.xfail(f"{key} crashed with a fidelity")

    if key in REQUIRES_FIDELITY and not search_space.fidelity_attrs:
        pytest.xfail(f"{key} requires a fidelity parameter")

    if key in REQUIRES_PRIOR and not search_space.has_priors():
        pytest.xfail(f"{key} requires a prior")

    if key in REQUIRES_FIDELITY_MO and not search_space.fidelity_attrs:
        pytest.xfail(f"Multi-objective optimizer {key} requires a fidelity parameter")

    if key in REQUIRES_MO_PRIOR:
        pytest.xfail("No tests defined for PriMO yet")

    if key in REQUIRES_ADDTIONAL_SETUP:
        pytest.xfail(f"{key} requires additional setup not implemented in this test")

    kwargs: dict[str, Any] = {}
    opt, _ = load_optimizer((key, kwargs), search_space)  # type: ignore
    converted_space = (
        neps.space.neps_spaces.neps_space.convert_neps_to_classic_search_space(
            search_space
        )
    )
    return (
        opt,
        key,
        (
            converted_space
            if converted_space and key not in REQUIRES_NEPS_SPACE
            else search_space
        ),
    )


@parametrize("optimizer_info", [OptimizerInfo(name="blah", info={"a": "b"})])
@parametrize(
    "worker_cost_to_spend",
    [BudgetInfo(worker_cost_to_spend=10, used_cost_budget=0), None],
)
@parametrize("shared_state", [{"a": "b"}, {}])
def case_neps_state_filebased(
    tmp_path: Path,
    worker_cost_to_spend: BudgetInfo | None,
    optimizer_info: OptimizerInfo,
    shared_state: dict[str, Any],
) -> NePSState:
    class TestSpace(PipelineSpace):
        a = Float(0, 1)

    new_path = tmp_path / "neps_state"
    return NePSState.create_or_load(
        path=new_path,
        optimizer_info=optimizer_info,
        optimizer_state=OptimizationState(
            budget=worker_cost_to_spend,
            seed_snapshot=SeedSnapshot.new_capture(),
            shared_state=shared_state,
        ),
        pipeline_space=TestSpace(),
    )


@parametrize_with_cases("neps_state", cases=".", prefix="case_neps_state")
def test_sample_trial(
    neps_state: NePSState,
    optimizer_and_key_and_search_space: tuple[
        AskFunction, str, PipelineSpace | SearchSpace
    ],
    capsys,
) -> None:
    optimizer, key, search_space = optimizer_and_key_and_search_space

    if key in REQUIRES_ADDTIONAL_SETUP:
        pytest.xfail(f"{key} requires additional setup not implemented in this test")

    assert neps_state.lock_and_read_trials() == {}
    assert neps_state.lock_and_get_next_pending_trial() is None
    assert neps_state.lock_and_get_next_pending_trial(n=10) == []
    assert neps_state.all_trial_ids() == []

    trial1 = neps_state.lock_and_sample_trial(optimizer=optimizer, worker_id="1")
    for k, v in trial1.config.items():
        assert v is not None, f"'{k}' is None in {trial1.config}"

    if isinstance(search_space, SearchSpace):
        for name in search_space:
            assert name in trial1.config, f"'{name}' is not in {trial1.config}"
    else:
        config = neps.space.neps_spaces.neps_space.NepsCompatConverter().from_neps_config(
            trial1.config
        )
        resolved_pipeline, _ = neps.space.neps_spaces.neps_space.resolve(
            pipeline=search_space,
            domain_sampler=neps.space.neps_spaces.neps_space.OnlyPredefinedValuesSampler(
                predefined_samplings=config.predefined_samplings
            ),
            environment_values=config.environment_values,
        )
        for name in search_space.get_attrs():
            assert name in resolved_pipeline.get_attrs(), (
                f"'{name}' is not in {resolved_pipeline.get_attrs()}"
            )

    # HACK: Unfortunatly due to windows, who's time.time() is not very
    # precise, we need to introduce a sleep -_-
    time.sleep(0.1)

    assert neps_state.lock_and_read_trials() == {trial1.id: trial1}
    assert neps_state.lock_and_get_next_pending_trial() == trial1
    assert neps_state.lock_and_get_next_pending_trial(n=10) == [trial1]
    assert neps_state.all_trial_ids() == [trial1.id]

    trial2 = neps_state.lock_and_sample_trial(optimizer=optimizer, worker_id="1")
    for k, v in trial1.config.items():
        assert v is not None, f"'{k}' is None in {trial1.config}"

    if isinstance(search_space, SearchSpace):
        for name in search_space:
            assert name in trial1.config, f"'{name}' is not in {trial1.config}"
    else:
        config = neps.space.neps_spaces.neps_space.NepsCompatConverter().from_neps_config(
            trial1.config
        )
        resolved_pipeline, _ = neps.space.neps_spaces.neps_space.resolve(
            pipeline=search_space,
            domain_sampler=neps.space.neps_spaces.neps_space.OnlyPredefinedValuesSampler(
                predefined_samplings=config.predefined_samplings
            ),
            environment_values=config.environment_values,
        )
        for name in search_space.get_attrs():
            assert name in resolved_pipeline.get_attrs(), (
                f"'{name}' is not in {resolved_pipeline.get_attrs()}"
            )

    assert trial1 != trial2

    assert neps_state.lock_and_read_trials() == {trial1.id: trial1, trial2.id: trial2}
    assert neps_state.lock_and_get_next_pending_trial() == trial1
    assert neps_state.lock_and_get_next_pending_trial(n=10) == [trial1, trial2]
    assert sorted(neps_state.all_trial_ids()) == [trial1.id, trial2.id]


def test_optimizers_work_roughly(
    optimizer_and_key_and_search_space: tuple[
        AskFunction, str, PipelineSpace | SearchSpace
    ],
) -> None:
    opt, key, _search_space = optimizer_and_key_and_search_space
    ask_and_tell = AskAndTell(opt)

    for _ in range(20):
        trial = ask_and_tell.ask()
        if key in REQUIRES_FIDELITY_MO:
            ask_and_tell.tell(trial, [1.0, 2.0])
        else:
            ask_and_tell.tell(trial, 1.0)


@fixture
def neps_state(tmp_path: Path) -> NePSState:
    class TestSpace(PipelineSpace):
        a = Float(0, 1)

    return NePSState.create_or_load(
        path=tmp_path / "neps_state",
        optimizer_info=OptimizerInfo(name="random_search", info={}),
        optimizer_state=OptimizationState(
            budget=None,
            seed_snapshot=SeedSnapshot.new_capture(),
            shared_state=None,
        ),
        pipeline_space=TestSpace(),
    )


def test_get_valid_evaluated_trials(
    neps_state: NePSState,
) -> None:
    optimizer, _ = load_optimizer(("random_search", {}), neps_state._pipeline_space)
    trial1 = neps_state.lock_and_sample_trial(optimizer=optimizer, worker_id="1")
    trial2 = neps_state.lock_and_sample_trial(optimizer=optimizer, worker_id="1")
    trial3 = neps_state.lock_and_sample_trial(optimizer=optimizer, worker_id="1")

    report1 = Report(
        objective_to_minimize=0.5,
        err=None,
        cost=0,
        learning_curve=[0],
        extra={},
        tb=None,
        reported_as="success",
        evaluation_duration=1,
    )
    neps_state.lock_and_report_trial_evaluation(
        trial=trial1,
        report=report1,
        worker_id="1",
    )

    report2 = Report(
        objective_to_minimize=float("nan"),
        err=None,
        cost=0,
        learning_curve=[0],
        extra={},
        tb=None,
        reported_as="success",
        evaluation_duration=1,
    )
    neps_state.lock_and_report_trial_evaluation(
        trial=trial2, report=report2, worker_id="1"
    )

    valid_trials = neps_state._trial_repo.get_valid_evaluated_trials()
    assert len(valid_trials) == 1
    assert trial1.id in valid_trials
    assert trial3.id not in valid_trials


def _bare_trial(trial_id: str, directory: Path) -> Trial:
    return Trial(
        config={"a": 1.0},
        metadata=Trial.MetaData(
            id=trial_id,
            location=str(directory / f"config_{trial_id}"),
            state=Trial.State.PENDING,
            previous_trial_id=None,
            previous_trial_location=None,
            sampling_worker_id="w0",
            time_sampled=0.0,
        ),
        report=None,
    )


def test_trial_repo_latest_returns_rebuilt_trials(tmp_path: Path) -> None:
    # Regression: latest() rebuilt trials from disk then returned {}.
    repo = TrialRepo(tmp_path / "configs")
    repo.store_new_trial(_bare_trial("1", repo.directory))
    repo.cache_path.unlink()
    assert set(repo.latest()) == {"1"}

    # An existing but empty cache must not hide on-disk trials either.
    repo.cache_path.write_bytes(b"")
    assert set(repo.latest()) == {"1"}


def _bare_state(tmp_path: Path) -> NePSState:
    class TestSpace(PipelineSpace):
        a = Float(0, 1)

    return NePSState.create_or_load(
        path=tmp_path / "neps_state",
        optimizer_info=OptimizerInfo(name="blah", info={"a": "b"}),
        optimizer_state=OptimizationState(
            budget=None, seed_snapshot=SeedSnapshot.new_capture(), shared_state={}
        ),
        pipeline_space=TestSpace(),
    )


def test_create_or_load_into_precreated_empty_directory(tmp_path: Path) -> None:
    # Regression: "new" must mean no published state, not "dir missing"
    # (the init lock holder / a racing worker may create the dir first).
    path = tmp_path / "neps_state"
    path.mkdir(parents=True)
    state = _bare_state(tmp_path)
    assert state.path == path.resolve()


def test_remove_one_trial_preserves_others_and_errors(tmp_path: Path) -> None:
    # Regression: removing one trial unlinked the whole trial cache and
    # the whole shared-errors file.
    state = _bare_state(tmp_path)
    repo = state._trial_repo
    repo.store_new_trial(
        [_bare_trial("1", repo.directory), _bare_trial("2", repo.directory)]
    )
    ReaderWriterErrDump.write(
        ErrDump(
            [
                ErrDump.SerializableTrialError(
                    trial_id="1", worker_id="w0", err_type="E", err="e1", tb=None
                ),
                ErrDump.SerializableTrialError(
                    trial_id="2", worker_id="w0", err_type="E", err="e2", tb=None
                ),
            ]
        ),
        state._shared_errors_path,
    )

    state.lock_and_remove_trial_by_id("1")

    assert set(repo.latest()) == {"2"}
    remaining = ReaderWriterErrDump.read(state._shared_errors_path)
    assert [err.trial_id for err in remaining.errs] == ["2"]


def test_atomic_write_replaces_and_preserves_on_failure(tmp_path: Path) -> None:
    path = tmp_path / "state.txt"
    path.write_text("old")
    with atomic_write(path, "w", encoding="utf-8") as f:
        f.write("new")
    assert path.read_text(encoding="utf-8") == "new"

    def _write_then_raise() -> None:
        with atomic_write(path, "w", encoding="utf-8") as f:
            f.write("partial")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _write_then_raise()
    # Failed write must not truncate the previously published content,
    # and must not leave temp files behind.
    assert path.read_text(encoding="utf-8") == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["state.txt"]
