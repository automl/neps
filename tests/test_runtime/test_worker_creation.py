from __future__ import annotations

from pathlib import Path

import pytest

from neps import Float, PipelineSpace
from neps.optimizers import OptimizerInfo
from neps.optimizers.algorithms import random_search
from neps.runtime import (
    DefaultReportValues,
    DefaultWorker,
    OnErrorPossibilities,
    WorkerSettings,
    _set_global_trial,
    is_in_progress_trial_set,
)
from neps.state import NePSState, OptimizationState, SeedSnapshot
from neps.state.trial import Trial


@pytest.fixture
def neps_state(tmp_path: Path) -> NePSState:
    return NePSState.create_or_load(
        path=tmp_path / "neps_state",
        optimizer_info=OptimizerInfo(name="blah", info={"nothing": "here"}),
        optimizer_state=OptimizationState(
            budget=None, seed_snapshot=SeedSnapshot.new_capture(), shared_state={}
        ),
        pipeline_space=ASpace(),
    )


class ASpace(PipelineSpace):
    a = Float(0, 1)


def test_create_worker_manual_id(neps_state: NePSState) -> None:
    settings = WorkerSettings(
        on_error=OnErrorPossibilities.IGNORE,
        default_report_values=DefaultReportValues(),
        worker_evaluations_to_spend=1,
        include_in_progress_evaluations_towards_maximum=False,
        worker_cost_to_spend=None,
        worker_fidelities_to_spend=None,
        max_evaluation_time_total_seconds=None,
        max_wallclock_time_seconds=None,
        batch_size=None,
    )

    def eval_fn(config: dict) -> float:
        return 1.0

    test_worker_id = "my_worker_123"

    optimizer = random_search(ASpace())

    worker = DefaultWorker.new(
        state=neps_state,
        settings=settings,
        optimizer=optimizer,
        evaluation_fn=eval_fn,
        worker_id=test_worker_id,
    )

    assert worker.worker_id == test_worker_id
    assert neps_state.lock_and_get_optimizer_state().worker_ids == [test_worker_id]


def test_create_worker_auto_id(neps_state: NePSState) -> None:
    settings = WorkerSettings(
        on_error=OnErrorPossibilities.IGNORE,
        default_report_values=DefaultReportValues(),
        worker_evaluations_to_spend=1,
        include_in_progress_evaluations_towards_maximum=False,
        worker_cost_to_spend=None,
        worker_fidelities_to_spend=None,
        max_evaluation_time_total_seconds=None,
        max_wallclock_time_seconds=None,
        batch_size=None,
    )

    def eval_fn(config: dict) -> float:
        return 1.0

    optimizer = random_search(ASpace())

    worker = DefaultWorker.new(
        state=neps_state,
        settings=settings,
        optimizer=optimizer,
        evaluation_fn=eval_fn,
    )

    assert worker.worker_id == "worker_0"
    assert neps_state.lock_and_get_optimizer_state().worker_ids == [worker.worker_id]


def test_set_global_trial_cleared_on_base_exception() -> None:
    # Regression: _set_global_trial had no try/finally, so a
    # KeyboardInterrupt during evaluation leaked the global trial and
    # every subsequent trial in the process raised "already set".
    trial = Trial(
        config={"x": 1},
        metadata=Trial.MetaData(
            id="1",
            location=".",
            state=Trial.State.EVALUATING,
            previous_trial_id=None,
            previous_trial_location=None,
            sampling_worker_id="w0",
            time_sampled=0.0,
        ),
        report=None,
    )
    with _set_global_trial(trial):
        assert is_in_progress_trial_set()
        with pytest.raises(KeyboardInterrupt):
            raise KeyboardInterrupt
    assert not is_in_progress_trial_set()
