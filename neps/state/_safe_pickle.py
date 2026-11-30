"""Restricted unpickler for the pickle that NePS state can still contain.

NePS now stores its state as JSON (see `neps/state/_serialize.py`), so this
backstop only guards the two remaining cases: reading a legacy `.pkl` run
directory (migrated to JSON on the next write), and reading an operation-based
``pipeline_space.pkl`` whose user callables cannot be represented as JSON. The
denylist is not a guarantee; it is why those two cases are the only pickle left.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import IO, Any, ClassVar

__all__ = [
    "PickleDisallowedError",
    "UnsafePickleError",
    "allowlist_load",
    "safe_load",
    "safe_loads",
]


class UnsafePickleError(pickle.UnpicklingError):
    """A pickle referenced a blocked module or callable."""


class PickleDisallowedError(UnsafePickleError):
    """A pickle read was refused because the directory is not trusted.

    Subclasses :class:`UnsafePickleError` so existing handlers that degrade on an
    unsafe pickle treat a disallowed one the same way.
    """


_BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "nt",
        "posix",
        "posixpath",
        "ntpath",
        "genericpath",
        "subprocess",
        "sys",
        "shutil",
        "socket",
        "ssl",
        "asyncio",
        "multiprocessing",
        "threading",
        "signal",
        "ctypes",
        "cffi",
        "importlib",
        "imp",
        "runpy",
        "code",
        "codeop",
        "pty",
        "platform",
        "pdb",
        "bdb",
        "trace",
        "webbrowser",
        "pickle",
        "pickletools",
        "shelve",
        "dbm",
        "marshal",
        "fcntl",
        "termios",
        "resource",
        "pwd",
        "grp",
        "spwd",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "requests",
        "builtins",
        "__builtin__",
    }
)

_BLOCKED_NAMES: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "spawn",
        "spawnl",
        "spawnv",
        "exec",
        "eval",
        "execfile",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "call",
        "check_call",
        "check_output",
        "run",
        "Popen",
    }
)

_ALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "int",
        "float",
        "complex",
        "bool",
        "str",
        "bytes",
        "bytearray",
        "object",
        "type",
        "slice",
        "range",
        "NoneType",
        "Ellipsis",
        "NotImplemented",
    }
)


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that refuses code-execution gadgets."""

    _blocked_modules: ClassVar[frozenset[str]] = _BLOCKED_MODULES
    _blocked_names: ClassVar[frozenset[str]] = _BLOCKED_NAMES
    _allowed_builtins: ClassVar[frozenset[str]] = _ALLOWED_BUILTINS

    def find_class(self, module: str, name: str) -> Any:
        top = module.split(".", 1)[0]

        if module in ("builtins", "__builtin__") and name in self._allowed_builtins:
            return super().find_class(module, name)

        if top in self._blocked_modules or module in self._blocked_modules:
            raise UnsafePickleError(
                f"Refusing to load '{module}.{name}' from a pickle: module '{module}'"
                " is blocked as a potential code-execution vector. The run directory"
                " may be untrusted or corrupted."
            )

        if name in self._blocked_names:
            raise UnsafePickleError(
                f"Refusing to load '{module}.{name}' from a pickle: name '{name}' is"
                " blocked as a potential code-execution vector."
            )

        return super().find_class(module, name)


def safe_loads(data: bytes) -> Any:
    """Deserialize bytes with the restricted unpickler."""
    return RestrictedUnpickler(io.BytesIO(data)).load()


def safe_load(file: IO[bytes] | str | Path) -> Any:
    """Deserialize a file or path with the restricted unpickler."""
    if isinstance(file, (str, Path)):
        with Path(file).open("rb") as f:
            return RestrictedUnpickler(f).load()
    return RestrictedUnpickler(file).load()


# Allowlist unpickler: permits only the globals NePS's own state references and
# refuses everything else, so it is safe on an untrusted directory. A space holding
# user callables (`Operation`) is not on the list and is refused, not run.

# NePS's own classes / reduce helpers that appear in a persisted state pickle.
_ALLOWED_NEPS: frozenset[str] = frozenset(
    {
        "neps.state.optimizer.OptimizationState",
        "neps.state.optimizer.BudgetInfo",
        "neps.state.seed_snapshot.SeedSnapshot",
        "neps.state.trial.Trial",
        "neps.state.trial.MetaData",
        "neps.state.trial.Report",
        "neps.state.trial.State",
        "neps.space.neps_spaces.parameters.PipelineSpace",
        "neps.space.neps_spaces.parameters.Float",
        "neps.space.neps_spaces.parameters.Integer",
        "neps.space.neps_spaces.parameters.Categorical",
        "neps.space.neps_spaces.parameters.Fidelity",
        "neps.space.neps_spaces.parameters.IntegerFidelity",
        "neps.space.neps_spaces.parameters.FloatFidelity",
        "neps.space.neps_spaces.parameters.ConfidenceLevel",
        "neps.space.neps_spaces.parameters._Unset",
        "neps.space.neps_spaces.parameters._get_unset_singleton",
        "neps.space.neps_spaces.parameters._reconstruct_pipeline_space_with_class",
        "neps.space.domain.Domain",
        "neps.space.parameters.HPOFloat",
        "neps.space.parameters.HPOInteger",
        "neps.space.parameters.HPOCategorical",
        "neps.space.parameters.HPOConstant",
        "neps.space.search_space.SearchSpace",
    }
)

# Pure data reconstructors from stdlib / numpy / torch. `numpy.core` and
# `numpy._core` are both listed to span numpy 1.x and 2.x.
_ALLOWED_RECONSTRUCTORS: frozenset[str] = frozenset(
    {
        "collections.OrderedDict",
        "numpy.dtype",
        "numpy.ndarray",
        "numpy.core.numeric._frombuffer",
        "numpy._core.numeric._frombuffer",
        "numpy.core.multiarray._reconstruct",
        "numpy._core.multiarray._reconstruct",
        "numpy.core.multiarray.scalar",
        "numpy._core.multiarray.scalar",
        "torch._utils._rebuild_tensor_v2",
        "torch._utils._rebuild_device_tensor_from_numpy",
    }
)

# `torch.<name>` dtype singletons (pure data).
_ALLOWED_TORCH_DTYPES: frozenset[str] = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "bfloat16",
        "complex64",
        "complex128",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "bool",
    }
)


def _safe_load_torch_storage(b: bytes) -> Any:
    """Replacement for ``torch.storage._load_from_bytes``.

    The real function calls ``torch.load(..., weights_only=False)`` on nested
    bytes, which is an unrestricted unpickle and would be a bypass. This forces
    ``weights_only=True`` so a tensor's storage loads without executing code.
    """
    import torch

    return torch.load(io.BytesIO(b), weights_only=True)


class AllowlistUnpickler(pickle.Unpickler):
    """Unpickler that permits only an explicit allowlist of NePS state globals."""

    def find_class(self, module: str, name: str) -> Any:
        full = f"{module}.{name}"
        if module in ("builtins", "__builtin__") and name in _ALLOWED_BUILTINS:
            return super().find_class(module, name)
        if full in _ALLOWED_NEPS or full in _ALLOWED_RECONSTRUCTORS:
            return super().find_class(module, name)
        if module == "torch" and name in _ALLOWED_TORCH_DTYPES:
            return super().find_class(module, name)
        if full == "torch.storage._load_from_bytes":
            return _safe_load_torch_storage
        raise UnsafePickleError(
            f"Refusing to load '{full}': it is not in the NePS state allowlist."
            " The pickle is either an operation-based (callable) space, from a"
            " different NePS/numpy/torch version, or untrusted/corrupt."
        )


def allowlist_load(file: IO[bytes] | str | Path) -> Any:
    """Deserialize a pickle permitting only NePS's own state globals.

    Safe to run on an untrusted directory: anything outside the allowlist raises
    :class:`UnsafePickleError` instead of executing.
    """
    if isinstance(file, (str, Path)):
        with Path(file).open("rb") as f:
            return AllowlistUnpickler(f).load()
    return AllowlistUnpickler(file).load()
