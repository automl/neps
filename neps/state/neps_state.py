"""The main state object that holds all the shared state objects.

This object is used to interact with the shared state objects in a safe atomic
manner, such that each worker can create an identical NePSState and interact with
it without having to worry about locking or out-dated information.

For an actual instantiation of this object, see
[`create_or_load_filebased_neps_state()`][neps.state.neps_state.NePSState.create_or_load].
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar, overload

import numpy as np

from neps.env import (
    GLOBAL_ERR_FILELOCK_POLL,
    GLOBAL_ERR_FILELOCK_TIMEOUT,
    STATE_FILELOCK_POLL,
    STATE_FILELOCK_TIMEOUT,
    TRIAL_CACHE_MAX_UPDATES_BEFORE_CONSOLIDATION,
    TRIAL_FILELOCK_POLL,
    TRIAL_FILELOCK_TIMEOUT,
    TRUST_PICKLE,
)
from neps.exceptions import NePSError, TrialAlreadyExistsError, TrialNotFoundError
from neps.state._safe_pickle import (
    PickleDisallowedError,
    UnsafePickleError,
    allowlist_load,
    safe_load,
)
from neps.state._serialize import (
    is_json_serializable_space,
    optimizer_state_from_dict,
    optimizer_state_to_dict,
    pipeline_space_from_dict,
    pipeline_space_to_dict,
    spaces_equivalent,
    trial_from_dict,
    trial_to_dict,
    verify_space_roundtrip,
)
from neps.state.err_dump import ErrDump
from neps.state.filebased import (
    FileLocker,
    ReaderWriterErrDump,
    ReaderWriterTrial,
    TrialWriteHint,
)
from neps.state.optimizer import BudgetInfo, OptimizationState
from neps.state.trial import Report, Trial
from neps.utils.files import atomic_write, deserialize, serialize

if TYPE_CHECKING:
    from neps.optimizers import OptimizerInfo
    from neps.optimizers.optimizer import AskFunction
    from neps.space import SearchSpace
    from neps.space.neps_spaces.parameters import PipelineSpace

from neps.utils.common import gc_disabled

logger = logging.getLogger(__name__)


# TODO: Technically we don't need the same Location type for all shared objects.
Loc = TypeVar("Loc")
T = TypeVar("T")

Version: TypeAlias = str

Resource: TypeAlias = Literal[
    "optimizer_info", "optimizer_state", "seed_state", "errors", "configs"
]


N_UNSAFE_RETRIES = 10

CONFIG_PREFIX_LEN = len("config_")


# State is stored as JSON; a legacy `.pkl` is read via the allowlist loader and can
# be converted with `python -m neps.migrate`. See `neps/state/_serialize.py`.
_PICKLE_REFUSED_HINT = (
    " It is not in the safe allowlist (it may be an operation-based space, from a"
    " different library version, or untrusted). Pass trust_pickle=True or set"
    " NEPS_TRUST_PICKLE=1 to load it with the weaker denylist, or re-provide the"
    " pipeline_space in code."
)


def _pickle_reads_allowed(trust_pickle: bool | None) -> bool:  # noqa: FBT001
    return TRUST_PICKLE if trust_pickle is None else trust_pickle


def _read_pickle_file(path: Path, *, trust_pickle: bool | None) -> object:
    """Read a legacy pickle via the allowlist; fall back to the denylist only
    when ``trust_pickle`` is set, else raise :class:`PickleDisallowedError`.
    """
    try:
        with path.open("rb") as f:
            return allowlist_load(f)
    except UnsafePickleError as e:
        if not _pickle_reads_allowed(trust_pickle):
            raise PickleDisallowedError(f"'{path}'." + _PICKLE_REFUSED_HINT) from e
        with path.open("rb") as f:
            return safe_load(f)


def _load_optimizer_state(
    run_dir: Path, *, trust_pickle: bool | None = None
) -> OptimizationState:
    json_path = run_dir / "optimizer_state.json"
    if json_path.exists():
        with json_path.open("r") as f:
            state = optimizer_state_from_dict(json.load(f))
    else:
        state = _read_pickle_file(
            run_dir / "optimizer_state.pkl", trust_pickle=trust_pickle
        )
    assert isinstance(state, OptimizationState)
    return state


def _dump_optimizer_state(run_dir: Path, state: OptimizationState) -> None:
    with atomic_write(run_dir / "optimizer_state.json", "w") as f:
        json.dump(optimizer_state_to_dict(state), f)


def _read_pipeline_space(
    run_dir: Path, *, tolerant: bool = False, trust_pickle: bool | None = None
) -> SearchSpace | PipelineSpace | None:
    json_path = run_dir / "pipeline_space.json"
    if json_path.exists():
        try:
            with json_path.open("r") as f:
                return pipeline_space_from_dict(json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            if not tolerant:
                raise
            logger.debug("Could not load pipeline_space.json (being written?): %s", e)
            return None
    pkl_path = run_dir / "pipeline_space.pkl"
    if pkl_path.exists():
        try:
            return _read_pickle_file(pkl_path, trust_pickle=trust_pickle)
        except PickleDisallowedError:
            if not tolerant:
                raise
            logger.warning(
                "Refusing to deserialize '%s'.%s", pkl_path, _PICKLE_REFUSED_HINT
            )
            return None
        except (EOFError, pickle.UnpicklingError) as e:
            if not tolerant:
                raise
            logger.debug("Could not load pipeline_space.pkl (being written?): %s", e)
            return None
    return None


def _write_pipeline_space(
    run_dir: Path, space: SearchSpace | PipelineSpace
) -> None:
    """Write a flat space as JSON, a callable-bearing/legacy space as pickle.

    Only one of the two forms is kept on disk, so a migrated run never leaves a
    stale pickle behind.
    """
    json_path = run_dir / "pipeline_space.json"
    pkl_path = run_dir / "pipeline_space.pkl"
    if is_json_serializable_space(space) and verify_space_roundtrip(space):  # type: ignore[arg-type]
        with atomic_write(json_path, "w") as f:
            json.dump(pipeline_space_to_dict(space), f)  # type: ignore[arg-type]
        pkl_path.unlink(missing_ok=True)
    else:
        with atomic_write(pkl_path, "wb") as f:
            pickle.dump(space, f, protocol=pickle.HIGHEST_PROTOCOL)
        json_path.unlink(missing_ok=True)


# TODO: Ergonomics of this class sucks
@dataclass
class TrialRepo:
    """A repository for trials that are stored on disk.

    !!! warning

        This class does not implement locking and it is up to the caller to ensure
        there are no race conflicts.
    """

    CACHE_FILE_NAME = ".trial_cache.jsonl"
    UPDATE_CONSOLIDATION_LIMIT = TRIAL_CACHE_MAX_UPDATES_BEFORE_CONSOLIDATION

    directory: Path
    read_only: bool = field(default=False, compare=False)
    cache_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.directory / self.CACHE_FILE_NAME

    def read_trials_from_disk(self) -> dict[str, Trial]:
        """Read every trial from its per-config directory (no pickle)."""
        return {
            trial_id: self.load_trial_from_disk(trial_id)
            for trial_id in self.list_trial_ids()
        }

    def list_trial_ids(self) -> list[str]:
        """List all the trial ids on disk."""
        return [
            config_path.name[CONFIG_PREFIX_LEN:]
            for config_path in self.directory.iterdir()
            if config_path.name.startswith("config_") and config_path.is_dir()
        ]

    def _consolidate_line(self, trials: dict[str, Trial]) -> str:
        return json.dumps(
            {"snapshot": {tid: trial_to_dict(t) for tid, t in trials.items()}}
        )

    def _read_cache_and_maybe_consolidate(
        self,
        *,
        consolidate: bool | None = None,
    ) -> dict[str, Trial]:
        # The cache is a JSON-lines append log (no pickle): an optional leading
        # `{"snapshot": {...}}` full cache, then `{"trial": {...}}` single updates.
        trials: dict[str, Trial] = {}
        updates: list[Trial] = []
        with self.cache_path.open("r") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                datum = json.loads(line)
                if "snapshot" in datum:
                    assert len(trials) == 0, "Multiple caches present."
                    trials = {
                        tid: trial_from_dict(td)
                        for tid, td in datum["snapshot"].items()
                    }
                else:
                    assert "trial" in datum, "Not a trial."
                    updates.append(trial_from_dict(datum["trial"]))

        trials.update({trial.id: trial for trial in updates})
        if consolidate is True or (
            len(updates) > self.UPDATE_CONSOLIDATION_LIMIT and consolidate is None
        ):
            logger.debug(
                "Consolidating trial cache with %d trials and %d updates.",
                len(trials),
                len(updates),
            )
            with atomic_write(self.cache_path, "w") as f:
                f.write(self._consolidate_line(trials))
                f.write("\n")

        return trials

    def get_valid_evaluated_trials(self) -> dict[str, Trial]:
        """Get all trials that have a valid evaluation report."""
        trials = self.latest()
        return {
            trial_id: trial
            for trial_id, trial in trials.items()
            if trial.report is not None
            and trial.report.err is None
            and self._is_valid_objective(trial.report.objective_to_minimize)
        }

    def _is_valid_objective(self, objective: float | list[float] | None) -> bool:
        """Check if an objective value is valid (not NaN)."""
        if objective is None:
            return False
        if isinstance(objective, list | tuple):
            return all(obj is not None and not np.isnan(obj) for obj in objective)
        return not np.isnan(objective)

    def latest(self, *, create_cache_if_missing: bool = True) -> dict[str, Trial]:
        """Get the latest trials from the cache."""
        if self.read_only:
            return self.read_trials_from_disk()

        if not self.cache_path.exists():
            if not create_cache_if_missing:
                return {}
            # If we end up with no cache but there are trials on disk, we need to read in.
            if any(path.name.startswith("config_") for path in self.directory.iterdir()):
                trial_ids = self.list_trial_ids()
                trials = {
                    trial_id: self.load_trial_from_disk(trial_id)
                    for trial_id in trial_ids
                }
                with atomic_write(self.cache_path, "w") as f:
                    f.write(self._consolidate_line(trials))
                    f.write("\n")

            return {}

        return self._read_cache_and_maybe_consolidate()

    def store_new_trial(self, trial: Trial | list[Trial]) -> None:
        """Write a new trial to disk.

        Raises:
            TrialAlreadyExistsError: If the trial already exists on disk.
        """
        if isinstance(trial, Trial):
            config_path = self.directory / f"config_{trial.id}"
            if config_path.exists():
                raise TrialAlreadyExistsError(trial.id, config_path)

            with atomic_write(self.cache_path, "a") as f:
                f.write(json.dumps({"trial": trial_to_dict(trial)}))
                f.write("\n")

            config_path.mkdir(parents=True, exist_ok=True)
            ReaderWriterTrial.write(
                trial,
                self.directory / f"config_{trial.id}",
                hints=["config", "metadata"],
            )
        else:
            for child_trial in trial:
                config_path = self.directory / f"config_{child_trial.id}"
                if config_path.exists():
                    raise TrialAlreadyExistsError(child_trial.id, config_path)
                config_path.mkdir(parents=True, exist_ok=True)

            with atomic_write(self.cache_path, "a") as f:
                for child_trial in trial:
                    f.write(json.dumps({"trial": trial_to_dict(child_trial)}))
                    f.write("\n")

            for child_trial in trial:
                ReaderWriterTrial.write(
                    child_trial,
                    self.directory / f"config_{child_trial.id}",
                    hints=["config", "metadata"],
                )

    def update_trial(
        self,
        trial: Trial,
        *,
        hints: Iterable[TrialWriteHint] | TrialWriteHint | None = ("report", "metadata"),
    ) -> None:
        """Update a trial on disk.

        Args:
            trial: The trial to update.
            hints: The hints to use when updating the trial. Defines what files need
                to be updated.
                If you don't know, leave `None`, this is a micro-optimization.
        """
        with atomic_write(self.cache_path, "a") as f:
            f.write(json.dumps({"trial": trial_to_dict(trial)}))
            f.write("\n")

        ReaderWriterTrial.write(trial, self.directory / f"config_{trial.id}", hints=hints)

    def load_trial_from_disk(self, trial_id: str) -> Trial:
        """Load a trial from disk.

        Raises:
            TrialNotFoundError: If the trial is not found on disk.
        """
        config_path = self.directory / f"config_{trial_id}"
        if not config_path.exists():
            raise TrialNotFoundError(
                f"Trial {trial_id} not found at expected path of {config_path}."
            )

        return ReaderWriterTrial.read(config_path)


@dataclass
class NePSState:  # noqa: PLW1641
    """The main state object that holds all the shared state objects."""

    path: Path

    _trial_lock: FileLocker = field(repr=False)
    _trial_repo: TrialRepo = field(repr=False)

    _optimizer_lock: FileLocker = field(repr=False)

    _optimizer_info_path: Path = field(repr=False)
    _optimizer_info: OptimizerInfo = field(repr=False)

    _optimizer_state_path: Path = field(repr=False)
    _optimizer_state: OptimizationState = field(repr=False)

    _pipeline_space_path: Path = field(repr=False)

    _err_lock: FileLocker = field(repr=False)
    _shared_errors_path: Path = field(repr=False)
    _shared_errors: ErrDump = field(repr=False)

    _pipeline_space: SearchSpace | PipelineSpace | None = field(repr=False, default=None)

    def __eq__(self, other: object) -> bool:
        """Compare two NePSState objects for equality.

        Pipeline spaces are compared structurally (see `spaces_equivalent`) to
        handle cases where the class type differs but the content is equivalent.
        """
        if not isinstance(other, NePSState):
            return NotImplemented

        # Compare all fields except _pipeline_space
        for field_name in [
            "path",
            "_trial_lock",
            "_trial_repo",
            "_optimizer_lock",
            "_optimizer_info_path",
            "_optimizer_info",
            "_optimizer_state_path",
            "_optimizer_state",
            "_pipeline_space_path",
            "_err_lock",
            "_shared_errors_path",
            "_shared_errors",
        ]:
            if getattr(self, field_name) != getattr(other, field_name):
                return False

        # Compare pipeline spaces by pickle dumps
        self_space = self._pipeline_space
        other_space = other._pipeline_space

        if self_space is None and other_space is None:
            return True
        if self_space is None or other_space is None:
            return False

        return spaces_equivalent(self_space, other_space)

    def lock_and_set_new_worker_id(self, worker_id: str | None = None) -> str:
        """Acquire the state lock and set a new worker id in the optimizer state.

        Args:
            worker_id: The worker id to set. If `None`, a new worker id will be generated.

        Returns:
            The worker id that was set.

        Raises:
                NePSError: If the worker id already exists.
        """
        with self._optimizer_lock.lock():
            opt_state = _load_optimizer_state(self.path)
            worker_id = (
                worker_id
                if worker_id is not None
                else _get_worker_name(
                    len(opt_state.worker_ids)
                    if opt_state.worker_ids is not None
                    else 0
                )
            )
            if opt_state.worker_ids and worker_id in opt_state.worker_ids:
                raise NePSError(
                    f"Worker id '{worker_id}' already exists,"
                    f" reserved worker ids: {opt_state.worker_ids}"
                )
            if opt_state.worker_ids is None:
                opt_state.worker_ids = []

            opt_state.worker_ids.append(worker_id)
            _dump_optimizer_state(self.path, opt_state)
            return worker_id

    def lock_and_read_trials(self) -> dict[str, Trial]:
        """Acquire the state lock and read the trials."""
        with self._trial_lock.lock():
            return self._trial_repo.latest()

    @overload
    def lock_and_sample_trial(
        self, optimizer: AskFunction, *, worker_id: str, n: None = None
    ) -> Trial: ...
    @overload
    def lock_and_sample_trial(
        self, optimizer: AskFunction, *, worker_id: str, n: int
    ) -> list[Trial]: ...

    def lock_and_sample_trial(
        self, optimizer: AskFunction, *, worker_id: str, n: int | None = None
    ) -> Trial | list[Trial]:
        """Acquire the state lock and sample a trial."""
        with self._optimizer_lock.lock():
            with self._trial_lock.lock():
                trials_ = self._trial_repo.latest()

            trials = self._sample_trial(
                optimizer,
                trials=trials_,
                worker_id=worker_id,
                n=n,
            )

            with self._trial_lock.lock():
                self._trial_repo.store_new_trial(trials)

            return trials

    def lock_and_import_trials(
        self, imported_configs: list, *, worker_id: str
    ) -> Trial | list[Trial]:
        """Acquire the state lock and import trials from external data.

        Args:
            imported_configs: List of trial dictionaries to import.
            worker_id: The worker ID performing the import.

        Returns:
            Trial or list of Trial objects imported.

        Raises:
            ValueError: If data is not a list or trial import fails.
            NePSError: If storing or reporting trials fails.
        """
        with self._optimizer_lock.lock(), gc_disabled():
            imported_configs = Trial.load_from_dict(
                data=imported_configs,
                worker_id=worker_id,
                trial_directory=self._trial_repo.directory,
            )

            with self._trial_lock.lock():
                self._trial_repo.store_new_trial(imported_configs)
                for trial in imported_configs:
                    assert trial.report is not None
                    self._report_trial_evaluation(
                        trial=trial,
                        report=trial.report,
                        worker_id=worker_id,
                    )
                    # Log imported trial similar to normal evaluation
                    logger.info(
                        f"Imported trial {trial.id} with result: "
                        f"{trial.report.objective_to_minimize}."
                    )
            return imported_configs

    def lock_and_report_trial_evaluation(
        self,
        trial: Trial,
        report: Report,
        *,
        worker_id: str,
    ) -> None:
        """Acquire the state lock and report the trial evaluation."""
        with self._trial_lock.lock(), self._err_lock.lock():
            self._report_trial_evaluation(trial, report, worker_id=worker_id)

    @overload
    def _sample_trial(
        self,
        optimizer: AskFunction,
        *,
        worker_id: str,
        trials: dict[str, Trial],
        n: int,
    ) -> list[Trial]: ...

    @overload
    def _sample_trial(
        self,
        optimizer: AskFunction,
        *,
        worker_id: str,
        trials: dict[str, Trial],
        n: None,
    ) -> Trial: ...

    def _sample_trial(
        self,
        optimizer: AskFunction,
        *,
        worker_id: str,
        trials: dict[str, Trial],
        n: int | None,
    ) -> Trial | list[Trial]:
        """Sample a new trial from the optimizer.

        !!! warning

            Responsibility of locking is on caller.

        Args:
            optimizer: The optimizer to sample the trial from.
            worker_id: The worker that is sampling the trial.
            n: The number of trials to sample.
            trials: The current trials.

        Returns:
            The new trial.
        """
        opt_state = _load_optimizer_state(self.path)

        opt_state.seed_snapshot.set_as_global_seed_state()

        assert callable(optimizer)
        if opt_state.budget is not None:
            # NOTE: All other values of budget are ones that should remain
            # constant, there are currently only these two which are dynamic as
            # optimization unfold
            opt_state.budget.used_cost_budget = sum(
                trial.report.cost
                for trial in trials.values()
                if trial.report is not None and trial.report.cost is not None
            )
            opt_state.budget.used_evaluations = len(trials)

        sampled_configs = optimizer(
            trials=trials,
            budget_info=(
                opt_state.budget.clone() if opt_state.budget is not None else None
            ),
            n=n,
        )

        if not isinstance(sampled_configs, list):
            sampled_configs = [sampled_configs]

        # TODO: Not implemented yet.
        shared_state = opt_state.shared_state

        sampled_trials: list[Trial] = []
        for sampled_config in sampled_configs:
            if sampled_config.previous_config_id is not None:
                previous_trial = trials.get(sampled_config.previous_config_id)
                if previous_trial is None:
                    raise ValueError(
                        f"Previous trial '{sampled_config.previous_config_id}' not found."
                    )
                previous_trial_location = previous_trial.metadata.location
            else:
                previous_trial_location = None

            id_str = sampled_config.id
            config_name = f"{sampled_config.id}"
            parts = id_str.split("_rung_")
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                config_id, rung_id = map(int, parts)
                config_name = f"{config_id}_rung_{rung_id}"

            trial = Trial.new(
                trial_id=sampled_config.id,
                location=str(self._trial_repo.directory / f"config_{config_name}"),
                config=sampled_config.config,
                previous_trial=sampled_config.previous_config_id,
                previous_trial_location=previous_trial_location,
                time_sampled=time.time(),
                worker_id=worker_id,
            )
            sampled_trials.append(trial)

        opt_state.shared_state = shared_state
        opt_state.seed_snapshot.recapture()
        _dump_optimizer_state(self.path, opt_state)

        if n is None:
            assert len(sampled_trials) == 1
            return sampled_trials[0]

        return sampled_trials

    def _report_trial_evaluation(
        self,
        trial: Trial,
        report: Report,
        *,
        worker_id: str,
    ) -> None:
        """Update the trial with the evaluation report and update the optimizer state
        accordingly.

        Args:
            trial: The trial that was evaluated.
            report: The evaluation report.
            optimizer: The optimizer to update and get the state from
            worker_id: The worker that evaluated the trial.
        """
        # IMPORTANT: We need to attach the report to the trial before updating the things.
        trial.report = report
        self._trial_repo.update_trial(trial, hints=["report", "metadata"])

        if report.err is not None:
            with self._err_lock.lock():
                err_dump = ReaderWriterErrDump.read(self._shared_errors_path)
                err_dump.errs.append(
                    ErrDump.SerializableTrialError(
                        trial_id=trial.id,
                        worker_id=worker_id,
                        err_type=type(report.err).__name__,
                        err=str(report.err),
                        tb=report.tb,
                    )
                )
                ReaderWriterErrDump.write(err_dump, self._shared_errors_path)

    def all_trial_ids(self) -> list[str]:
        """Get all the trial ids."""
        return self._trial_repo.list_trial_ids()

    def lock_and_get_errors(self) -> ErrDump:
        """Get all the errors that have occurred during the optimization."""
        with self._err_lock.lock():
            return ReaderWriterErrDump.read(self._shared_errors_path)

    def lock_and_get_optimizer_info(self) -> OptimizerInfo:
        """Get the optimizer information."""
        with self._optimizer_lock.lock():
            return _deserialize_optimizer_info(self._optimizer_info_path)

    @property
    def fidelity_name(self) -> str | None:
        """The key a fidelity takes in a trial's config, if the space has one."""
        derived = self._optimizer_info.get("derived") or {}
        fidelity = derived.get("fidelity") or {}
        return fidelity.get("name")

    def lock_and_get_search_space(
        self, *, trust_pickle: bool | None = None
    ) -> SearchSpace | PipelineSpace | None:
        """Get the pipeline space, with the lock acquired.

        Args:
            trust_pickle: Allow deserializing a legacy/operation-based
                `pipeline_space.pkl`. Defaults to the `NEPS_TRUST_PICKLE` env var
                (off), so an untrusted directory is refused rather than unpickled.

        Returns:
            The pipeline space if it was saved to disk, None otherwise.
        """
        with self._optimizer_lock.lock():
            return _read_pipeline_space(self.path, trust_pickle=trust_pickle)

    def lock_and_get_optimizer_state(
        self, *, trust_pickle: bool | None = None
    ) -> OptimizationState:
        """Get the optimizer state."""
        with self._optimizer_lock.lock():
            return _load_optimizer_state(self.path, trust_pickle=trust_pickle)

    def _get_optimizer_state(self) -> OptimizationState:
        """Get optimizer state without acquiring the optimizer lock.

        The caller is responsible for holding the optimizer lock.
        """
        return _load_optimizer_state(self.path)

    def lock_and_update_global_budgets(
        self,
        *,
        total_evaluations_to_spend: int | None,
        total_cost_to_spend: float | None,
        total_fidelities_to_spend: int | float | None,
    ) -> None:
        """Update the global budgets stored for this run."""
        if (
            total_evaluations_to_spend is None
            and total_cost_to_spend is None
            and total_fidelities_to_spend is None
        ):
            return

        with self._optimizer_lock.lock():
            optimizer_state = self._get_optimizer_state()

            if optimizer_state.budget is None:
                optimizer_state.budget = BudgetInfo()

            if total_evaluations_to_spend is not None:
                optimizer_state.budget.total_evaluations_to_spend = (
                    total_evaluations_to_spend
                )

            if total_cost_to_spend is not None:
                optimizer_state.budget.total_cost_to_spend = total_cost_to_spend

            if total_fidelities_to_spend is not None:
                optimizer_state.budget.total_fidelities_to_spend = (
                    total_fidelities_to_spend
                )

            _dump_optimizer_state(self.path, optimizer_state)

    def lock_and_get_global_budgets(
        self,
    ) -> tuple[int | None, float | None, int | float | None]:
        """Get the global budgets stored for this run."""
        optimizer_state = self.lock_and_get_optimizer_state()

        if optimizer_state.budget is None:
            return None, None, None

        return (
            getattr(
                optimizer_state.budget,
                "total_evaluations_to_spend",
                None,
            ),
            getattr(
                optimizer_state.budget,
                "total_cost_to_spend",
                None,
            ),
            getattr(
                optimizer_state.budget,
                "total_fidelities_to_spend",
                None,
            ),
        )

    def lock_and_get_trial_by_id(self, trial_id: str) -> Trial:
        """Get a trial by its id."""
        with self._trial_lock.lock():
            return self._trial_repo.load_trial_from_disk(trial_id)

    def unsafe_retry_get_trial_by_id(self, trial_id: str) -> Trial:
        """Get a trial by id but use unsafe retries."""
        for _ in range(N_UNSAFE_RETRIES):
            try:
                return self._trial_repo.load_trial_from_disk(trial_id)
            except TrialNotFoundError as e:
                raise e
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Failed to get trial '%s' due to an error: %s", trial_id, e
                )
                time.sleep(0.1)
                continue

        raise NePSError(
            f"Failed to get trial '{trial_id}' after {N_UNSAFE_RETRIES} retries."
        )

    def put_updated_trial(
        self,
        trial: Trial,
        *,
        hints: list[TrialWriteHint] | TrialWriteHint | None = None,
    ) -> None:
        """Update the trial.

        Args:
            trial: The trial to update.
            hints: The hints to use when updating the trial. Defines what files need
                to be updated.
                If you don't know, leave `None`, this is a micro-optimization.
        """
        with self._trial_lock.lock():
            self._trial_repo.update_trial(trial, hints=hints)

    @overload
    def lock_and_get_next_pending_trial(self) -> Trial | None: ...

    @overload
    def lock_and_get_next_pending_trial(self, n: int) -> list[Trial]: ...

    def lock_and_get_next_pending_trial(
        self,
        n: int | None = None,
    ) -> Trial | list[Trial] | None:
        """Get the next pending trial."""
        with self._trial_lock.lock():
            trials = self._trial_repo.latest()
            pendings = sorted(
                [
                    trial
                    for trial in trials.values()
                    if trial.metadata.state == Trial.State.PENDING
                ],
                key=lambda t: t.metadata.time_sampled,
            )
            if n is None:
                return pendings[0] if pendings else None
            return pendings[:n]

    def lock_and_get_current_evaluating_trials(self) -> list[Trial]:
        """Get the current evaluating trials."""
        with self._trial_lock.lock():
            trials = self._trial_repo.latest()
            return [
                trial
                for trial in trials.values()
                if trial.metadata.state == Trial.State.EVALUATING
            ]

    def lock_and_remove_trial_by_id(self, trial_id: str) -> None:
        """Remove a trial by its id from disk and all associated caches.

        Args:
            trial_id: The trial id to remove

        Raises:
            NePSError: If an error occurs during removal
        """
        import shutil

        with self._trial_lock.lock(), self._err_lock.lock():
            config_path = self._trial_repo.directory / f"config_{trial_id}"
            if not config_path.exists():
                raise NePSError(
                    f"Trial '{trial_id}' not found at expected path '{config_path}'."
                )

            try:
                shutil.rmtree(config_path)

                if self._trial_repo.cache_path.exists():
                    self._trial_repo.cache_path.unlink()

                if self._shared_errors_path.exists():
                    self._shared_errors_path.unlink()

            except Exception as e:
                raise NePSError(f"Failed to remove trial '{trial_id}': {e}") from e

    def lock_and_reset_trial_by_id(self, trial_id: str) -> None:
        """Reset a trial to a pending state, keeping its config on disk.

        Clears the trial's report and resets its metadata so it will be
        picked up and re-evaluated as if it were newly sampled.

        Args:
            trial_id: The trial id to reset

        Raises:
            NePSError: If an error occurs during reset
        """
        with self._trial_lock.lock(), self._err_lock.lock():
            config_path = self._trial_repo.directory / f"config_{trial_id}"
            if not config_path.exists():
                raise NePSError(
                    f"Trial '{trial_id}' not found at expected path '{config_path}'."
                )

            try:
                trial = self._trial_repo.load_trial_from_disk(trial_id)
                trial.reset()
                trial.report = None

                report_path = config_path / ReaderWriterTrial.REPORT_FILENAME
                if report_path.exists():
                    report_path.unlink()

                ReaderWriterTrial.write(trial, config_path, hints="metadata")

                if self._trial_repo.cache_path.exists():
                    self._trial_repo.cache_path.unlink()

                if self._shared_errors_path.exists():
                    self._shared_errors_path.unlink()

            except Exception as e:
                raise NePSError(f"Failed to reset trial '{trial_id}': {e}") from e

    @classmethod
    def create_or_load(  # noqa: C901, PLR0912, PLR0915
        cls,
        path: Path,
        *,
        load_only: bool = False,
        optimizer_info: OptimizerInfo | None = None,
        optimizer_state: OptimizationState | None = None,
        pipeline_space: SearchSpace | PipelineSpace | None = None,
        trust_pickle: bool | None = None,
    ) -> NePSState:
        """Create a new NePSState in a directory or load the existing one
        if it already exists, depending on the argument.

        !!! warning

            We check that the optimizer info in the NePSState on disk matches
            the one that is passed. However we do not lock this check so it
            is possible that if two processes try to create a NePSState at the
            same time, both with different optimizer infos, that one will fail
            to create the NePSState. This is a limitation of the current design.

            In principal, we could allow multiple optimizers to be run and share
            the same set of trials.

            We do the same check for the pipeline space, if provided.

        Args:
            path: The directory to create the state in.
            load_only: If True, only load the state and do not create a new one.
            optimizer_info: The optimizer info to use.
            optimizer_state: The optimizer state to use.
            pipeline_space: The pipeline space to save. Optional - if provided, it will be
                saved to disk and validated on subsequent loads.
            trust_pickle: Allow deserializing a legacy/operation-based ``*.pkl`` from
                the directory. Defaults to the ``NEPS_TRUST_PICKLE`` env var (off), so
                an untrusted directory is refused rather than unpickled.

        Returns:
            The NePSState.

        Raises:
            NePSError: If the optimizer info on disk does not match the one provided,
                or if the pipeline space on disk does not match the one provided.
            FileNotFoundError: If load_only=True and no NePSState exists at the path.
        """
        path = path.absolute().resolve()
        is_new = not path.exists()
        if load_only:
            if is_new:
                raise FileNotFoundError(f"No NePSState found at '{path}'.")
        else:
            assert optimizer_info is not None
            assert optimizer_state is not None
            # TODO: assert pipeline_space is None -> optional for backward compatibility

        path.mkdir(parents=True, exist_ok=True)
        config_dir = path / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)

        optimizer_info_path = path / "optimizer_info.yaml"
        # Nominal paths for the dataclass fields; the actual files (and legacy
        # `.pkl` fallbacks) are resolved from `path` by the state-file helpers.
        optimizer_state_path = path / "optimizer_state.json"
        pipeline_space_path = path / "pipeline_space.json"
        shared_errors_path = path / "shared_errors.jsonl"

        # We have to do one bit of sanity checking to ensure that the optimzier
        # info on disk manages the one we have recieved, otherwise we are unsure which
        # optimizer is being used.
        # NOTE: We assume that we do not have to worry about a race condition
        # here where we have two different NePSState objects with two different optimizer
        # infos trying to be created at the same time. This avoids the need to lock to
        # check the optimizer info. If this assumption changes, then we would have
        # to first lock before we do this check
        if not is_new:
            existing_info = _deserialize_optimizer_info(optimizer_info_path)
            if not load_only:
                assert optimizer_info is not None
                if not _optimizer_info_matches(existing_info, optimizer_info):
                    raise NePSError(
                        "The optimizer info on disk does not match the one provided."
                        f"\nOn disk: {existing_info}"
                        f"\n   Loaded from {path}."
                        f"\nProvided: {optimizer_info}"
                    )

                if (
                    optimizer_info is not None
                    and existing_info.get("derived", {}).get("fidelity") is None
                    and optimizer_info.get("derived", {}).get("fidelity") is not None
                ):
                    fidelity = optimizer_info["derived"]["fidelity"]  # type: ignore
                    existing_info.setdefault("derived", {})["fidelity"] = fidelity  # type: ignore
                    try:
                        serialize(existing_info, path=optimizer_info_path)
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"Could not backfill the fidelity name: {e}")
            try:
                optimizer_state = _load_optimizer_state(path, trust_pickle=trust_pickle)
            except UnsafePickleError:
                if not load_only:
                    raise
                logger.warning(
                    "Refused to load a potentially unsafe legacy optimizer state;"
                    " continuing without it (read-only). The run directory may be"
                    " untrusted or corrupted."
                )
                optimizer_state = None  # type: ignore[assignment]

            # Load and validate pipeline space if it exists
            existing_space = _read_pipeline_space(
                path, tolerant=True, trust_pickle=trust_pickle
            )
            if existing_space is not None:
                if (
                    not load_only
                    and pipeline_space is not None
                    and not spaces_equivalent(existing_space, pipeline_space)
                ):
                    raise NePSError(
                        "The pipeline space on disk does not match the one provided."
                        f"\nPipeline space is saved at: {path}\n\nTo continue this run:"
                        " either omit the pipeline_space parameter or use"
                        " neps.load_pipeline_space() to load the existing one.\n\nTo"
                        " start a new run with different parameters, use a different"
                        " root_directory or set overwrite_root_directory=True."
                    )
                pipeline_space = existing_space
            elif pipeline_space is None and not load_only:
                # No pipeline space on disk and none provided for a new/continued run.
                # Fine for backward compatibility (old runs) but worth noting.
                logger.info(
                    "No pipeline space provided and none found on disk. "
                    "This is fine for backward compatibility but consider providing one."
                )

            optimizer_info = existing_info
            error_dump = ReaderWriterErrDump.read(shared_errors_path)
        else:
            assert optimizer_info is not None
            assert optimizer_state is not None

            serialize(optimizer_info, path=optimizer_info_path)
            _dump_optimizer_state(path, optimizer_state)

            # Save pipeline space if provided. Flat spaces are stored as JSON;
            # callable-bearing spaces fall back to a hardened pickle. The in-memory
            # `pipeline_space` is kept as-is (structural equality is reconstruction
            # invariant, so no read-back is needed).
            if pipeline_space is not None:
                _write_pipeline_space(path, pipeline_space)

            error_dump = ErrDump([])

        return NePSState(
            path=path,
            _trial_repo=TrialRepo(config_dir, read_only=load_only),
            # Locks,
            _trial_lock=FileLocker(
                lock_path=path / ".configs.lock",
                poll=TRIAL_FILELOCK_POLL,
                timeout=TRIAL_FILELOCK_TIMEOUT,
            ),
            _optimizer_lock=FileLocker(
                lock_path=path / ".optimizer.lock",
                poll=STATE_FILELOCK_POLL,
                timeout=STATE_FILELOCK_TIMEOUT,
            ),
            _err_lock=FileLocker(
                lock_path=path / ".errors.lock",
                poll=GLOBAL_ERR_FILELOCK_POLL,
                timeout=GLOBAL_ERR_FILELOCK_TIMEOUT,
            ),
            # State
            _optimizer_info_path=optimizer_info_path,
            _optimizer_info=optimizer_info,
            _optimizer_state_path=optimizer_state_path,
            _optimizer_state=optimizer_state,  # type: ignore
            _pipeline_space_path=pipeline_space_path,
            _shared_errors_path=shared_errors_path,
            _shared_errors=error_dump,
            _pipeline_space=pipeline_space,
        )


def _deserialize_optimizer_info(path: Path) -> OptimizerInfo:
    from neps.optimizers import OptimizerInfo  # Fighting circular import

    deserialized = deserialize(path)
    if "name" not in deserialized or "info" not in deserialized:
        raise NePSError(
            "Invalid optimizer info deserialized from"
            f" {path}. Did not find"
            " keys 'name' and 'info'."
        )
    name = deserialized["name"]
    info = deserialized["info"]
    if not isinstance(name, str):
        raise NePSError(
            f"Invalid optimizer name '{name}' deserialized from {path}. Expected a `str`."
        )

    if not isinstance(info, dict | None):
        raise NePSError(
            f"Invalid optimizer info '{info}' deserialized from"
            f" {path}. Expected a `dict` or `None`."
        )
    optimizer_info = OptimizerInfo(name=name, info=info or {})
    if isinstance(derived := deserialized.get("derived"), dict):
        optimizer_info["derived"] = derived
    return optimizer_info


def _optimizer_info_matches(on_disk: OptimizerInfo, provided: OptimizerInfo) -> bool:
    if on_disk["name"] != provided["name"]:
        return False

    disk_info, provided_info = on_disk["info"], provided["info"]
    if any(k not in provided_info or provided_info[k] != v for k, v in disk_info.items()):
        return False

    if unrecorded := sorted(set(provided_info) - set(disk_info)):
        logger.info(
            "Optimizer settings %s are not recorded in the existing run, accepting"
            " the provided values.",
            unrecorded,
        )
    return True


def _get_worker_name(idx: int) -> str:
    return f"worker_{idx}"
