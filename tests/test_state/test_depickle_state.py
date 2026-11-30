"""FLOW2-01: NePS state is stored pickle-free and reading a results directory
never executes code. Also covers legacy `.pkl` dirs migrating to JSON on write.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pytest

from neps.optimizers import OptimizerInfo
from neps.space.neps_spaces.parameters import Float, Integer, PipelineSpace
from neps.state.neps_state import NePSState
from neps.state.optimizer import BudgetInfo, OptimizationState
from neps.state.seed_snapshot import SeedSnapshot


class SimpleSpace(PipelineSpace):
    a = Float(0, 1)
    b = Integer(0, 10)


def _make_run(path: Path) -> NePSState:
    return NePSState.create_or_load(
        path=path,
        optimizer_info=OptimizerInfo(name="test", info={}),
        optimizer_state=OptimizationState(
            budget=BudgetInfo(worker_cost_to_spend=10, used_cost_budget=0),
            seed_snapshot=SeedSnapshot.new_capture(),
            shared_state={},
        ),
        pipeline_space=SimpleSpace(),
    )


def test_new_run_writes_no_pickle_for_state(tmp_path: Path) -> None:
    path = tmp_path / "run"
    _make_run(path)
    # Optimizer state and a flat space are JSON; the trial cache is JSONL.
    assert (path / "optimizer_state.json").exists()
    assert (path / "pipeline_space.json").exists()
    assert not (path / "optimizer_state.pkl").exists()
    assert not (path / "pipeline_space.pkl").exists()
    # No pickle file anywhere under the run directory.
    assert not list(path.rglob("*.pkl"))


class _Evil:
    """A pickle gadget whose `__reduce__` runs `os.system` on unpickle only."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple:
        import os

        return (os.system, (f"touch {self.marker}",))


def test_planted_pickle_is_ignored_on_read(tmp_path: Path) -> None:
    path = tmp_path / "run"
    _make_run(path)

    marker = tmp_path / "SHOULD_NOT_EXIST"
    gadget = pickle.dumps(_Evil(str(marker)))

    # An attacker drops the legacy pickle names into a (new-format) dir.
    (path / "optimizer_state.pkl").write_bytes(gadget)
    (path / "pipeline_space.pkl").write_bytes(gadget)
    (path / "configs" / ".trial_cache.pkl").write_bytes(gadget)

    # Inspection reads the JSON forms and ignores the stray pickles.
    state = NePSState.create_or_load(path, load_only=True)
    state.lock_and_read_trials()
    space = state.lock_and_get_search_space()
    assert isinstance(space, PipelineSpace)
    opt = state.lock_and_get_optimizer_state()
    assert isinstance(opt, OptimizationState)

    assert not marker.exists(), "a planted pickle payload executed on read"


def _identity(a):
    return a


def test_operation_space_persists_as_hardened_pickle(tmp_path: Path) -> None:
    from neps.space.neps_spaces.parameters import Operation
    from neps.state.neps_state import _read_pipeline_space

    class NAS(PipelineSpace):
        op = Operation(operator=_identity, args=None, kwargs=None)

    path = tmp_path / "nas"
    NePSState.create_or_load(
        path=path,
        optimizer_info=OptimizerInfo(name="t", info={}),
        optimizer_state=OptimizationState(
            budget=BudgetInfo(),
            seed_snapshot=SeedSnapshot.new_capture(),
            shared_state={},
        ),
        pipeline_space=NAS(),
    )
    # A callable-bearing space cannot be JSON; it stays a (hardened) pickle,
    # and reading it back requires explicit trust (it holds user code).
    assert (path / "pipeline_space.pkl").exists()
    assert not (path / "pipeline_space.json").exists()
    from neps.state._safe_pickle import PickleDisallowedError

    with pytest.raises(PickleDisallowedError):
        _read_pipeline_space(path)
    reloaded = _read_pipeline_space(path, trust_pickle=True)
    assert reloaded is not None
    assert callable(reloaded.get_attrs()["op"].operator)


def _make_legacy_dir(tmp_path: Path) -> tuple[Path, Any, Any]:
    """A run directory whose state/space are legacy pickles (no JSON)."""
    path = tmp_path / "run"
    state = _make_run(path)
    opt = state.lock_and_get_optimizer_state()
    space = state.lock_and_get_search_space()
    (path / "optimizer_state.json").unlink()
    (path / "pipeline_space.json").unlink()
    (path / "optimizer_state.pkl").write_bytes(pickle.dumps(opt))
    (path / "pipeline_space.pkl").write_bytes(pickle.dumps(space))
    return path, opt, space


def test_legacy_flat_pickle_loads_safely_by_default(tmp_path: Path) -> None:
    # A legacy dir of NePS's own types loads via the allowlist with no trust flag.
    path, opt, _ = _make_legacy_dir(tmp_path)
    state = NePSState.create_or_load(path, load_only=True)
    assert state.lock_and_get_search_space() is not None
    assert state.lock_and_get_optimizer_state().budget == opt.budget


def test_malicious_legacy_pickle_is_refused_by_default(tmp_path: Path) -> None:
    from neps.state._safe_pickle import PickleDisallowedError

    path = tmp_path / "run"
    _make_run(path)
    marker = tmp_path / "SHOULD_NOT_EXIST"
    gadget = pickle.dumps(_Evil(str(marker)))
    # Remove JSON so the .pkl is consulted, and make the pickles hostile.
    (path / "optimizer_state.json").unlink()
    (path / "pipeline_space.json").unlink()
    (path / "optimizer_state.pkl").write_bytes(gadget)
    (path / "pipeline_space.pkl").write_bytes(gadget)

    state = NePSState.create_or_load(path, load_only=True)  # opt-state degrades
    with pytest.raises(PickleDisallowedError):
        state.lock_and_get_search_space()
    with pytest.raises(PickleDisallowedError):
        state.lock_and_get_optimizer_state()
    assert not marker.exists(), "the allowlist executed a hostile gadget"


def test_migrate_is_safe_on_malicious_dir(tmp_path: Path) -> None:
    import neps

    path = tmp_path / "run"
    _make_run(path)
    marker = tmp_path / "SHOULD_NOT_EXIST"
    (path / "optimizer_state.json").unlink()
    (path / "optimizer_state.pkl").write_bytes(pickle.dumps(_Evil(str(marker))))

    changes = neps.migrate_results_directory(path)
    assert not marker.exists(), "migrate executed a hostile gadget"
    assert any("kept" in c for c in changes)
    assert (path / "optimizer_state.pkl").exists()  # left untouched, not converted


def test_migrate_converts_legacy_dir_to_json(tmp_path: Path) -> None:
    import neps

    path, opt, _ = _make_legacy_dir(tmp_path)
    # A stray trial-cache pickle should be removed by migration too.
    (path / "configs" / ".trial_cache.pkl").write_bytes(b"junk")

    changes = neps.migrate_results_directory(path)
    assert any("optimizer_state" in c for c in changes)
    assert any("pipeline_space" in c for c in changes)
    assert any("trial_cache" in c for c in changes)

    # Now pickle-free and readable with no trust needed.
    assert (path / "optimizer_state.json").exists()
    assert (path / "pipeline_space.json").exists()
    assert not list(path.rglob("*.pkl"))
    state = NePSState.create_or_load(path, load_only=True)
    assert state.lock_and_get_search_space() is not None
    assert state.lock_and_get_optimizer_state().budget == opt.budget


def test_legacy_trial_cache_pkl_is_ignored_and_rebuilt(tmp_path: Path) -> None:
    import neps

    class Space(PipelineSpace):
        x = Float(0, 1)

    root = tmp_path / "run"
    neps.run(
        evaluate_pipeline=lambda x: x,
        pipeline_space=Space(),
        root_directory=root,
        optimizer="random_search",
        worker_evaluations_to_spend=2,
    )
    cache = root / "configs" / ".trial_cache.jsonl"
    assert cache.exists()
    # Drop a malicious legacy pickle cache and remove the JSONL cache.
    cache.unlink()
    marker = tmp_path / "SHOULD_NOT_EXIST"
    (root / "configs" / ".trial_cache.pkl").write_bytes(
        pickle.dumps(_Evil(str(marker)))
    )

    state = NePSState.create_or_load(root, load_only=True)
    trials = state.lock_and_read_trials()
    assert len(trials) == 2  # rebuilt from per-config dirs, not the poisoned pickle
    assert not marker.exists(), "the poisoned legacy cache executed on read"
