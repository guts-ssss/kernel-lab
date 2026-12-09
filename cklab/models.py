"""Core data structures, naming validators, and hashing helpers for cklab."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRIAL_ID_RE = re.compile(r"^trial_(?:0[0-9]{2}|[1-9][0-9]{2,})$")
VERSION_ID_RE = re.compile(r"^version_(?:0[0-9]{2}|[1-9][0-9]{2,})$")
EXEC_ID_RE = re.compile(r"^exec_(?:0[0-9]{2}|[1-9][0-9]{2,})$")

VALID_TRIAL_STATES = {
    "untested",
    "screen-failed",
    "screen-passed",
    "qualified",
    "sealed",
    "activation-pending",
    "released",
    "invalidated",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_id(prefix: str, index: int) -> str:
    if index < 1:
        raise ValueError(f"Index must be >= 1, got {index}")
    if index < 1000:
        return f"{prefix}_{index:03d}"
    return f"{prefix}_{index}"


def validate_trial_id(trial_id: str) -> None:
    if not TRIAL_ID_RE.match(trial_id):
        raise ValueError(f"Invalid canonical trial_id: {trial_id!r}")


def validate_version_id(version_id: str) -> None:
    if not VERSION_ID_RE.match(version_id):
        raise ValueError(f"Invalid canonical version_id: {version_id!r}")


def validate_exec_id(exec_id: str) -> None:
    if not EXEC_ID_RE.match(exec_id):
        raise ValueError(f"Invalid canonical exec_id: {exec_id!r}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_code_hash(code: str) -> str:
    """Hash normalized source for dedup (exact bytes hash stored separately)."""
    return sha256_text(code.strip())


def effective_python_ast_hash(code: str) -> str:
    """AST hash ignoring comments, blank lines, and docstrings for cosmetic-edit detection."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return sha256_text(code)

    class StripDocstrings(ast.NodeTransformer):
        def _strip(self, node: Any) -> Any:
            self.generic_visit(node)
            body = getattr(node, "body", None)
            if (
                isinstance(body, list)
                and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:]
            return node

        def visit_Module(self, node: ast.Module) -> Any:
            return self._strip(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            return self._strip(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
            return self._strip(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> Any:
            return self._strip(node)

    cleaned = StripDocstrings().visit(tree)
    dumped = ast.dump(cleaned, include_attributes=False)
    return sha256_text(dumped)


@dataclass
class MetricBudget:
    meaningful_gain_min_speedup: float = 1.03
    max_parent_latency_regression_ratio: float = 1.02  # candidate / release_parent <= 1.02
    max_baseline_latency_regression_ratio: float = 1.00  # candidate / baseline <= 1.00
    max_parent_per_case_regression_ratio: float = 1.05
    max_baseline_per_case_regression_ratio: float = 1.05
    max_parent_memory_regression_ratio: float = 1.05
    max_baseline_memory_regression_ratio: float = 1.05
    max_abs_error: float = 1e-2
    max_rel_error: float = 1e-2
    max_abs_mean_drift: float = 5e-3
    require_robustness: bool = True
    require_determinism: bool = False
    require_batch_invariance: bool = False
    endpoint_target_speedup: float = 1.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricBudget":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class TaskContract:
    task_id: str
    name: str
    operator_family: str
    hardware_target: str
    dtype: str
    problem_spec_path: str
    baseline_source_path: str
    reference_spec_path: str
    public_entry_symbol: str = "kernel_forward"
    target_release_count: int | None = None
    budget: MetricBudget = field(default_factory=MetricBudget)
    bottleneck_tags: list[str] = field(default_factory=list)
    notes: str = ""
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["budget"] = self.budget.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskContract":
        d = dict(data)
        d["budget"] = MetricBudget.from_dict(d.get("budget") or {})
        return cls(**d)


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
