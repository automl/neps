"""Pickle-free (de)serialization of NePS state to JSON-compatible dicts.

NePS run directories are shared, so their on-disk state must not be a pickle that
executes code on load (CWE-502, FLOW2-01). This module converts the state objects
NePS persists -- ``OptimizationState`` (incl. ``SeedSnapshot``), ``Trial`` and flat
``PipelineSpace`` instances -- to and from plain JSON-compatible dicts. RNG arrays
and torch tensors are stored as base64 raw bytes plus a small header (never via
``np.save``/``torch.save``, which themselves pickle).

Pipeline spaces that embed user callables (``Operation``) cannot be represented as
JSON; :func:`is_json_serializable_space` detects that case so the caller can fall
back to (hardened) pickle for those alone.
"""

from __future__ import annotations

import base64
import json
from dataclasses import asdict, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from neps.state.optimizer import BudgetInfo, OptimizationState
from neps.state.seed_snapshot import SeedSnapshot
from neps.state.trial import MetaData, Report, State, Trial

if TYPE_CHECKING:
    from neps.space.neps_spaces.parameters import PipelineSpace

__all__ = [
    "is_json_serializable_space",
    "optimizer_state_from_dict",
    "optimizer_state_to_dict",
    "pipeline_space_from_dict",
    "pipeline_space_to_dict",
    "seed_snapshot_from_dict",
    "seed_snapshot_to_dict",
    "spaces_equivalent",
    "trial_from_dict",
    "trial_to_dict",
    "verify_space_roundtrip",
]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


# --- SeedSnapshot ---
def _tensor_to_dict(tensor: Any) -> dict[str, Any]:
    cpu = tensor.cpu().contiguous()
    return {
        "b64": _b64(cpu.numpy().tobytes()),
        "dtype": str(cpu.numpy().dtype),
        "shape": list(cpu.shape),
    }


def _tensor_from_dict(d: dict[str, Any]) -> Any:
    import torch

    arr = np.frombuffer(_unb64(d["b64"]), dtype=np.dtype(d["dtype"])).copy()
    return torch.from_numpy(arr).reshape(d["shape"])


def seed_snapshot_to_dict(snap: SeedSnapshot) -> dict[str, Any]:
    """Serialize a ``SeedSnapshot`` to a JSON-compatible dict."""
    np_name, np_arr, np_pos, np_has_gauss, np_gauss = snap.np_rng
    py_version, py_state, py_gauss = snap.py_rng
    return {
        "py_rng": [int(py_version), [int(x) for x in py_state], py_gauss],
        "np_rng": {
            "name": np_name,
            "b64": _b64(np.asarray(np_arr).tobytes()),
            "dtype": str(np.asarray(np_arr).dtype),
            "shape": list(np.asarray(np_arr).shape),
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_gauss),
        },
        "torch_rng": (
            _tensor_to_dict(snap.torch_rng) if snap.torch_rng is not None else None
        ),
        "torch_cuda_rng": (
            [_tensor_to_dict(t) for t in snap.torch_cuda_rng]
            if snap.torch_cuda_rng is not None
            else None
        ),
    }


def seed_snapshot_from_dict(d: dict[str, Any]) -> SeedSnapshot:
    """Reconstruct a ``SeedSnapshot`` from :func:`seed_snapshot_to_dict` output."""
    py_version, py_state, py_gauss = d["py_rng"]
    np_d = d["np_rng"]
    np_arr = (
        np.frombuffer(_unb64(np_d["b64"]), dtype=np.dtype(np_d["dtype"]))
        .reshape(np_d["shape"])
        .copy()
    )
    return SeedSnapshot(
        np_rng=(
            np_d["name"],
            np_arr,
            int(np_d["pos"]),
            int(np_d["has_gauss"]),
            float(np_d["cached_gaussian"]),
        ),
        py_rng=(int(py_version), tuple(int(x) for x in py_state), py_gauss),
        torch_rng=(
            _tensor_from_dict(d["torch_rng"]) if d["torch_rng"] is not None else None
        ),
        torch_cuda_rng=(
            [_tensor_from_dict(t) for t in d["torch_cuda_rng"]]
            if d["torch_cuda_rng"] is not None
            else None
        ),
    )


# --- OptimizationState ---
def _require_json(value: Any, *, field: str) -> Any:
    try:
        json.dumps(value)
    except (TypeError, ValueError) as e:
        raise TypeError(
            f"Cannot serialize optimizer state field {field!r} to JSON: {value!r}."
            " NePS no longer persists optimizer state as pickle; this field must hold"
            " JSON-compatible data."
        ) from e
    return value


def optimizer_state_to_dict(state: OptimizationState) -> dict[str, Any]:
    """Serialize an ``OptimizationState`` to a JSON-compatible dict."""
    return {
        "budget": asdict(state.budget) if state.budget is not None else None,
        "seed_snapshot": seed_snapshot_to_dict(state.seed_snapshot),
        "shared_state": _require_json(state.shared_state, field="shared_state"),
        "worker_ids": list(state.worker_ids) if state.worker_ids is not None else None,
    }


def optimizer_state_from_dict(d: dict[str, Any]) -> OptimizationState:
    """Reconstruct an ``OptimizationState`` from :func:`optimizer_state_to_dict`."""
    return OptimizationState(
        budget=BudgetInfo(**d["budget"]) if d["budget"] is not None else None,
        seed_snapshot=seed_snapshot_from_dict(d["seed_snapshot"]),
        shared_state=d["shared_state"],
        worker_ids=d["worker_ids"],
    )


# --- Trial ---
def trial_to_dict(trial: Trial) -> dict[str, Any]:
    """Serialize a ``Trial`` to a JSON-compatible dict (incl. ``source``)."""
    metadata = asdict(trial.metadata)
    metadata["state"] = metadata["state"].value
    report: dict[str, Any] | None = None
    if trial.report is not None:
        report = asdict(trial.report)
        if report.get("err") is not None:
            report["err"] = str(report["err"])
    return {
        "config": dict(trial.config),
        "metadata": metadata,
        "report": report,
        "source": trial.source,
    }


def trial_from_dict(d: dict[str, Any]) -> Trial:
    """Reconstruct a ``Trial`` from :func:`trial_to_dict` output."""
    metadata = dict(d["metadata"])
    metadata["state"] = State(metadata["state"])
    return Trial(
        config=d["config"],
        metadata=MetaData(**metadata),
        report=Report(**d["report"]) if d["report"] is not None else None,
        source=d.get("source", "run"),
    )


# --- PipelineSpace (flat spaces only) ---
def _params_module() -> Any:
    from neps.space.neps_spaces import parameters

    return parameters


def _hpo_classes() -> tuple[Any, ...]:
    from neps.space.parameters import (
        HPOCategorical,
        HPOConstant,
        HPOFloat,
        HPOInteger,
    )
    from neps.space.search_space import SearchSpace

    return SearchSpace, HPOFloat, HPOInteger, HPOCategorical, HPOConstant


_JSON_SCALARS = (bool, int, float, str)


def _param_is_serializable(value: Any) -> bool:
    p = _params_module()
    if isinstance(value, p.Fidelity):
        return isinstance(value.domain, (p.Float, p.Integer))
    if isinstance(value, (p.Float, p.Integer)):
        return True
    if isinstance(value, p.Categorical):
        choices = value.choices
        return isinstance(choices, tuple) and all(
            isinstance(c, _JSON_SCALARS) for c in choices
        )
    # A plain constant value declared on the space.
    return isinstance(value, _JSON_SCALARS) or value is None


def _hpo_is_serializable(value: Any) -> bool:
    _, HPOFloat, HPOInteger, HPOCategorical, HPOConstant = _hpo_classes()
    if isinstance(value, (HPOFloat, HPOInteger)):
        return True
    if isinstance(value, HPOCategorical):
        return all(isinstance(c, _JSON_SCALARS) for c in value.choices)
    if isinstance(value, HPOConstant):
        return isinstance(value.value, _JSON_SCALARS) or value.value is None
    return False


def is_json_serializable_space(space: Any) -> bool:
    """True if every parameter of ``space`` can be represented as JSON.

    Handles both a new ``PipelineSpace`` and a classic ``SearchSpace`` of basic
    HPO parameters. False for a space containing an ``Operation``/``Resample``/
    ``ByName`` or a ``Categorical`` of non-scalar choices.
    """
    p = _params_module()
    if isinstance(space, p.PipelineSpace):
        return all(_param_is_serializable(v) for v in space.get_attrs().values())
    SearchSpace = _hpo_classes()[0]
    if isinstance(space, SearchSpace):
        return all(_hpo_is_serializable(v) for v in space.elements.values())
    return False


def _prior_attrs(domain: Any) -> dict[str, Any]:
    p = _params_module()
    attrs = dict(domain.get_attrs())
    prior = attrs.get("prior", p._UNSET)
    if prior is p._UNSET:
        return {}
    confidence = attrs["prior_confidence"]
    return {
        "prior": prior,
        "prior_confidence": getattr(confidence, "value", confidence),
    }


def _param_to_dict(value: Any) -> dict[str, Any]:
    p = _params_module()
    if isinstance(value, p.Fidelity):
        return {"kind": "Fidelity", "domain": _param_to_dict(value.domain)}
    if isinstance(value, p.Float):
        attrs = dict(value.get_attrs())
        return {
            "kind": "Float",
            "lower": attrs["lower"],
            "upper": attrs["upper"],
            "log": attrs["log"],
            "log_base": attrs["log_base"],
            **_prior_attrs(value),
        }
    if isinstance(value, p.Integer):
        attrs = dict(value.get_attrs())
        return {
            "kind": "Integer",
            "lower": attrs["lower"],
            "upper": attrs["upper"],
            "log": attrs["log"],
            "log_base": attrs["log_base"],
            **_prior_attrs(value),
        }
    if isinstance(value, p.Categorical):
        return {
            "kind": "Categorical",
            "choices": list(value.choices),
            **_prior_attrs(value),
        }
    return {"kind": "constant", "value": value}


def _param_from_dict(d: dict[str, Any]) -> Any:
    p = _params_module()
    kind = d["kind"]
    prior_kwargs: dict[str, Any] = {}
    if "prior" in d:
        prior_kwargs = {"prior": d["prior"], "prior_confidence": d["prior_confidence"]}
    if kind == "Fidelity":
        return p.Fidelity(domain=_param_from_dict(d["domain"]))
    if kind == "Float":
        return p.Float(
            lower=d["lower"],
            upper=d["upper"],
            log=d["log"],
            log_base=d["log_base"],
            **prior_kwargs,
        )
    if kind == "Integer":
        return p.Integer(
            lower=d["lower"],
            upper=d["upper"],
            log=d["log"],
            log_base=d["log_base"],
            **prior_kwargs,
        )
    if kind == "Categorical":
        return p.Categorical(choices=d["choices"], **prior_kwargs)
    if kind == "constant":
        return d["value"]
    raise ValueError(f"Unknown parameter kind: {kind!r}")


def _hpo_to_dict(value: Any) -> dict[str, Any]:
    # Only the dataclass's init fields (not derived `center`/`domain`).
    attrs = {f.name: getattr(value, f.name) for f in fields(value) if f.init}
    return {"kind": type(value).__name__, **attrs}


def _hpo_from_dict(d: dict[str, Any]) -> Any:
    _, HPOFloat, HPOInteger, HPOCategorical, HPOConstant = _hpo_classes()
    classes = {
        "HPOFloat": HPOFloat,
        "HPOInteger": HPOInteger,
        "HPOCategorical": HPOCategorical,
        "HPOConstant": HPOConstant,
    }
    cls = classes[d["kind"]]
    return cls(**{k: v for k, v in d.items() if k != "kind"})


def pipeline_space_to_dict(space: Any) -> dict[str, Any]:
    """Serialize a flat ``PipelineSpace`` or classic ``SearchSpace`` to a dict."""
    p = _params_module()
    if isinstance(space, p.PipelineSpace):
        return {
            "kind": "PipelineSpace",
            "class": f"{space.__class__.__module__}:{space.__class__.__qualname__}",
            "params": {
                name: _param_to_dict(value)
                for name, value in space.get_attrs().items()
            },
        }
    SearchSpace = _hpo_classes()[0]
    if isinstance(space, SearchSpace):
        return {
            "kind": "SearchSpace",
            "elements": {
                name: _hpo_to_dict(value)
                for name, value in space.elements.items()
            },
        }
    raise TypeError(f"Cannot serialize search space of type {type(space).__name__!r}.")


def pipeline_space_from_dict(d: dict[str, Any]) -> Any:
    """Reconstruct the space from :func:`pipeline_space_to_dict` output."""
    kind = d.get("kind", "PipelineSpace")
    if kind == "SearchSpace":
        SearchSpace = _hpo_classes()[0]
        return SearchSpace(
            elements={
                name: _hpo_from_dict(pd) for name, pd in d["elements"].items()
            }
        )
    p = _params_module()
    space = p.PipelineSpace()
    for name, param_dict in d["params"].items():
        setattr(space, name, _param_from_dict(param_dict))
    return space


def _canonical_params(space: Any) -> str | None:
    if not is_json_serializable_space(space):
        return None
    d = pipeline_space_to_dict(space)
    content = d.get("params", d.get("elements"))
    return json.dumps(
        {"kind": d["kind"], "content": content}, sort_keys=True, default=str
    )


def spaces_equivalent(a: Any, b: Any) -> bool:
    """Structural equality for two search spaces, pickle-free when possible.

    Flat ``PipelineSpace`` instances are compared by their canonical parameter
    dicts. Anything else (callable-bearing spaces, classic ``SearchSpace``) falls
    back to ``pickle.dumps`` equality, which only *serializes* in memory and never
    unpickles untrusted bytes, so it carries no code-execution risk.
    """
    ca = _canonical_params(a)
    cb = _canonical_params(b)
    if ca is not None and cb is not None:
        return ca == cb
    if (ca is None) != (cb is None):
        return False
    import pickle

    return pickle.dumps(a) == pickle.dumps(b)


def verify_space_roundtrip(space: PipelineSpace) -> bool:
    """True if ``space`` survives a dict round-trip unchanged (write-time guard)."""
    try:
        rebuilt = pipeline_space_from_dict(pipeline_space_to_dict(space))
    except Exception:  # noqa: BLE001 - any failure means "do not use JSON"
        return False
    return _canonical_params(space) == _canonical_params(rebuilt)
