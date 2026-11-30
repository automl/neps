"""Migrate a legacy pickle-based NePS run directory to the pickle-free format.

NePS used to persist optimizer state and the pipeline space as ``*.pkl`` files.
Reading those deserializes pickle, which executes code, so by default NePS now
refuses to read them (see ``NEPS_TRUST_PICKLE``). This command converts a directory
you trust to the JSON format once, so it can be opened without that risk.

Usage:
    python -m neps.migrate <root_directory>

Only run this on a directory you trust: converting it deserializes the existing
pickle. An operation-based ``pipeline_space.pkl`` (one holding user callables)
cannot be represented as JSON and is left as a pickle.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def migrate_results_directory(root_directory: str | Path) -> list[str]:  # noqa: C901
    """Convert a run directory's legacy ``.pkl`` state files to JSON in place.

    Only run this on a directory you trust: it deserializes the existing pickle.

    Args:
        root_directory: The neps run directory (the path passed to ``neps.run``).

    Returns:
        A human-readable list of the changes made (empty if already pickle-free).

    Raises:
        FileNotFoundError: If ``root_directory`` does not exist.
    """
    from neps.state._safe_pickle import PickleDisallowedError
    from neps.state.neps_state import (
        _dump_optimizer_state,
        _load_optimizer_state,
        _read_pipeline_space,
        _write_pipeline_space,
    )

    root = Path(root_directory)
    if not root.exists():
        raise FileNotFoundError(f"No directory at '{root}'.")

    changes: list[str] = []

    # Migration only ever uses the safe allowlist loader (trust_pickle=False), so
    # running it on an untrusted directory cannot execute code: a pickle it cannot
    # safely read is left in place and reported, never deserialized with the denylist.
    os_pkl = root / "optimizer_state.pkl"
    os_json = root / "optimizer_state.json"
    if os_pkl.exists() and not os_json.exists():
        try:
            _dump_optimizer_state(
                root, _load_optimizer_state(root, trust_pickle=False)
            )
        except PickleDisallowedError:
            changes.append(
                "optimizer_state.pkl kept (not in the safe allowlist; left untouched)"
            )
        else:
            os_pkl.unlink()
            changes.append("optimizer_state.pkl -> optimizer_state.json")
    elif os_pkl.exists() and os_json.exists():
        os_pkl.unlink()  # stale: JSON takes precedence, so the pickle is dead weight
        changes.append("removed stale optimizer_state.pkl")

    ps_pkl = root / "pipeline_space.pkl"
    ps_json = root / "pipeline_space.json"
    if ps_pkl.exists() and not ps_json.exists():
        try:
            space = _read_pipeline_space(root, trust_pickle=False)
        except PickleDisallowedError:
            space = None
            changes.append(
                "pipeline_space.pkl kept (operation-based or untrusted; left untouched)"
            )
        if space is not None:
            _write_pipeline_space(root, space)
            if ps_json.exists():
                changes.append("pipeline_space.pkl -> pipeline_space.json")
    elif ps_pkl.exists() and ps_json.exists():
        ps_pkl.unlink()
        changes.append("removed stale pipeline_space.pkl")

    cache = root / "configs" / ".trial_cache.pkl"
    if cache.exists():
        cache.unlink()
        changes.append(".trial_cache.pkl removed (rebuilt from per-config on next read)")

    return changes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m neps.migrate",
        description=(
            "Convert a legacy pickle-based NePS run directory to the pickle-free"
            " JSON format. Only run this on a directory you trust: it deserializes"
            " the existing pickle."
        ),
    )
    parser.add_argument(
        "root_directory", type=Path, help="The neps run directory to migrate."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    made = migrate_results_directory(args.root_directory)
    if made:
        print(f"Migrated {args.root_directory}:")
        for change in made:
            print(f"  - {change}")
    else:
        print(f"Nothing to migrate in {args.root_directory} (already pickle-free).")
