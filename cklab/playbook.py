"""Cross-task reusable trajectory knowledge base (Trajectory Playbook).

Distills verified optimization trajectories from completed runs into compact,
evidence-bound TrajectoryCards:
  - winning_transition: high-gain parent -> child jumps that passed all gates
  - stepping_stone: intermediate dips/rebuilds whose descendants reached run best
  - anti_pattern: verified failures (robustness/numerical/compile/slowdown)
  - hardware_lesson: architecture-specific tuning & scheduling patterns

Supports strict contamination isolation (exclude_task_ids / exclude_run_ids)
and closed-loop empirical feedback (card_usage updates card confidence).
"""
from __future__ import annotations

import difflib
import fcntl
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .archive import RunArchive
from .hardware_model import build_blackwell_hardware_seed_cards
from .models import sha256_text, utc_now

PLAYBOOK_SCHEMA_SQL = """
PRAGMA journal_mode=OFF;
PRAGMA synchronous=OFF;

CREATE TABLE cards (
    card_id TEXT PRIMARY KEY,
    card_type TEXT NOT NULL,
    title TEXT NOT NULL,
    source_run_id TEXT NOT NULL,
    source_task_id TEXT NOT NULL,
    source_trial_id TEXT NOT NULL,
    operator_family TEXT NOT NULL,
    hardware_target TEXT NOT NULL,
    dtype TEXT NOT NULL,
    bottleneck_tags_json TEXT NOT NULL,
    mechanism_tags_json TEXT NOT NULL,
    bottleneck_signature TEXT NOT NULL,
    actionable_pattern TEXT NOT NULL,
    code_snippet TEXT NOT NULL,
    pitfalls TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    speedup_vs_parent REAL,
    speedup_vs_baseline REAL,
    helped_count INTEGER NOT NULL DEFAULT 0,
    neutral_count INTEGER NOT NULL DEFAULT 0,
    hurt_count INTEGER NOT NULL DEFAULT 0,
    confidence_score REAL NOT NULL DEFAULT 1.0,
    distinct_helped_tasks INTEGER NOT NULL DEFAULT 0,
    ready_for_helper_promotion INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE card_usage (
    usage_id TEXT PRIMARY KEY,
    card_id TEXT NOT NULL,
    target_run_id TEXT NOT NULL,
    target_task_id TEXT NOT NULL,
    target_trial_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    measured_speedup_vs_parent REAL,
    measured_speedup_vs_baseline REAL,
    notes TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE cards_fts USING fts5(
    card_id UNINDEXED,
    title,
    operator_family,
    hardware_target,
    bottleneck_signature,
    actionable_pattern,
    pitfalls,
    mechanism_tags,
    bottleneck_tags
);
"""

CODE_FEATURE_PATTERNS: list[tuple[str, str]] = [
    ("triton_jit", r"@triton\.jit"),
    ("multi_row_per_cta", r"BLOCK_M|ROWS_PER_CTA|row_offs|pid_m"),
    ("persistent_grid", r"num_sms|NUM_SMS|for\s+\w+\s+in\s+range\([^)]*num_programs"),
    ("vectorized_block_load", r"tl\.load\([^)]*eviction_policy|tl\.max_contiguous|tl\.multiple_of"),
    ("fp32_accumulation", r"\.to\(tl\.float32\)|tl\.float32"),
    ("single_pass_fusion", r"tl\.sum\([^)]*axis|rsqrt|tl\.math\.rsqrt"),
    ("fast_math_activation", r"tl\.sigmoid|tl\.math\.tanh|tl\.math\.erf|tl\.exp\("),
    ("explicit_warp_stage_cfg", r"num_warps\s*=|num_stages\s*="),
    ("shape_specialized_dispatch", r"if\s+.*<=\s*\d+|BLOCK_N\s*=\s*triton\.next_power_of_2"),
    ("no_intermediate_hbm", r"torch\.empty_like|torch\.empty\("),
    ("tl_dot_tensorcore", r"tl\.dot\("),
    ("cuda_inline_or_cpp", r"load_inline|__global__|#include\s*<cuda"),
]


def infer_mechanism_tags(code: str, existing: list[str] | None = None) -> list[str]:
    tags = set(existing or [])
    for name, pattern in CODE_FEATURE_PATTERNS:
        if re.search(pattern, code):
            tags.add(name)
    return sorted(tags)


def extract_compact_diff(parent_code: str, child_code: str, max_lines: int = 38) -> str:
    diff_lines = list(
        difflib.unified_diff(
            parent_code.splitlines(),
            child_code.splitlines(),
            fromfile="parent.py",
            tofile="child.py",
            n=2,
            lineterm="",
        )
    )
    if not diff_lines:
        return ""
    if len(diff_lines) > max_lines:
        return "\n".join(diff_lines[:max_lines] + [f"... ({len(diff_lines) - max_lines} more diff lines omitted)"])
    return "\n".join(diff_lines)


def extract_key_code_excerpt(code: str, max_lines: int = 34) -> str:
    """Extract kernel signature & main loop excerpt for compact cross-task transfer."""
    lines = code.splitlines()
    start = 0
    for i, ln in enumerate(lines):
        if "@triton.jit" in ln or "def kernel_forward" in ln or "__global__" in ln:
            start = i
            break
    excerpt = lines[start : start + max_lines]
    if len(lines) > start + max_lines:
        excerpt.append(f"# ... ({len(lines) - (start + max_lines)} more lines)")
    return "\n".join(excerpt)


class TrajectoryPlaybook:
    """Persistent cross-task repository of evidence-backed optimization trajectory cards."""

    def __init__(self, playbook_dir: Path) -> None:
        self.playbook_dir = Path(playbook_dir).resolve()
        self.cards_ledger = self.playbook_dir / "cards.jsonl"
        self.usage_ledger = self.playbook_dir / "usage.jsonl"
        self.db_path = self.playbook_dir / "playbook.sqlite"
        self.lock_path = self.playbook_dir / ".playbook.lock"

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        self.playbook_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _iter_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if raw:
                    rows.append(json.loads(raw))
        return rows

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def add_cards(self, cards: list[dict[str, Any]]) -> list[str]:
        """Idempotently append cards by card_id and atomically rebuild FTS5 SQLite."""
        added: list[str] = []
        with self._write_lock():
            existing_ids = {c["card_id"] for c in self._iter_jsonl(self.cards_ledger)}
            for card in cards:
                cid = card["card_id"]
                if cid in existing_ids:
                    continue
                card = dict(card)
                card.setdefault("created_at", utc_now())
                self._append_jsonl(self.cards_ledger, card)
                existing_ids.add(cid)
                added.append(cid)
            self._rebuild_db_unlocked()
        return added

    def seed_blackwell_hardware_lessons(self) -> list[str]:
        """Idempotently load curated Blackwell B200/B300 hardware_lesson cards into Playbook."""
        return self.add_cards(build_blackwell_hardware_seed_cards())

    def record_usage(
        self,
        card_id: str,
        target_run_id: str,
        target_task_id: str,
        target_trial_id: str,
        outcome: str,
        measured_speedup_vs_parent: float | None = None,
        measured_speedup_vs_baseline: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record empirical feedback when a subsequent trial cites a playbook card."""
        if outcome not in ("helped", "neutral", "hurt"):
            raise ValueError(f"Invalid card usage outcome: {outcome!r}")
        rec = {
            "usage_id": sha256_text(f"{card_id}:{target_run_id}:{target_trial_id}")[:16],
            "card_id": card_id,
            "target_run_id": target_run_id,
            "target_task_id": target_task_id,
            "target_trial_id": target_trial_id,
            "outcome": outcome,
            "measured_speedup_vs_parent": measured_speedup_vs_parent,
            "measured_speedup_vs_baseline": measured_speedup_vs_baseline,
            "notes": notes,
            "created_at": utc_now(),
        }
        with self._write_lock():
            existing = {u["usage_id"] for u in self._iter_jsonl(self.usage_ledger)}
            if rec["usage_id"] not in existing:
                self._append_jsonl(self.usage_ledger, rec)
                self._rebuild_db_unlocked()
        return rec

    def rebuild_db(self) -> None:
        with self._write_lock():
            self._rebuild_db_unlocked()

    def _rebuild_db_unlocked(self) -> None:
        tmp_db = self.playbook_dir / f".playbook.{os.getpid()}.sqlite.tmp"
        if tmp_db.exists():
            tmp_db.unlink()
        conn = sqlite3.connect(str(tmp_db))
        try:
            conn.executescript(PLAYBOOK_SCHEMA_SQL)
            usage_stats: dict[str, dict[str, int]] = {}
            helped_tasks_by_card: dict[str, set[str]] = {}
            for u in self._iter_jsonl(self.usage_ledger):
                conn.execute(
                    "INSERT OR REPLACE INTO card_usage VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        u["usage_id"],
                        u["card_id"],
                        u["target_run_id"],
                        u["target_task_id"],
                        u["target_trial_id"],
                        u["outcome"],
                        u.get("measured_speedup_vs_parent"),
                        u.get("measured_speedup_vs_baseline"),
                        u.get("notes", ""),
                        u["created_at"],
                    ),
                )
                st = usage_stats.setdefault(u["card_id"], {"helped": 0, "neutral": 0, "hurt": 0})
                st[u["outcome"]] = st.get(u["outcome"], 0) + 1
                if u["outcome"] == "helped":
                    helped_tasks_by_card.setdefault(u["card_id"], set()).add(str(u["target_task_id"]))

            for c in self._iter_jsonl(self.cards_ledger):
                st = usage_stats.get(c["card_id"], {"helped": 0, "neutral": 0, "hurt": 0})
                helped, neutral, hurt = st["helped"], st["neutral"], st["hurt"]
                distinct_tasks = len(helped_tasks_by_card.get(c["card_id"], set()))
                # Rule of 3 (from SGLang JIT skill): promote a pattern to a shared helper once
                # empirically verified across >= 3 distinct tasks with more wins than regressions.
                ready_promote = 1 if (distinct_tasks >= 3 and helped > hurt) else 0
                # Laplace-smoothed empirical confidence in [0.2, 2.0].
                # Neutral trials (no regression, e.g. plateau refinement near 0.90+ SOL) should
                # preserve confidence (~1.0), not decay it toward 0.3 as if they were failures;
                # helped trials boost confidence above 1.0, and hurt trials penalize it.
                conf = (2.0 + 1.45 * helped + 1.0 * neutral) / (2.0 + helped + neutral + 1.5 * hurt)
                conf = max(0.2, min(2.0, conf))
                conn.execute(
                    "INSERT OR REPLACE INTO cards VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        c["card_id"],
                        c["card_type"],
                        c["title"],
                        c["source_run_id"],
                        c["source_task_id"],
                        c["source_trial_id"],
                        c["operator_family"],
                        c["hardware_target"],
                        c["dtype"],
                        json.dumps(c.get("bottleneck_tags", []), ensure_ascii=False),
                        json.dumps(c.get("mechanism_tags", []), ensure_ascii=False),
                        c["bottleneck_signature"],
                        c["actionable_pattern"],
                        c.get("code_snippet", ""),
                        c.get("pitfalls", ""),
                        json.dumps(c.get("evidence", {}), ensure_ascii=False),
                        c.get("speedup_vs_parent"),
                        c.get("speedup_vs_baseline"),
                        helped,
                        neutral,
                        hurt,
                        conf,
                        distinct_tasks,
                        ready_promote,
                        c["created_at"],
                    ),
                )
                conn.execute(
                    "INSERT INTO cards_fts VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        c["card_id"],
                        c["title"],
                        c["operator_family"],
                        c["hardware_target"],
                        c["bottleneck_signature"],
                        c["actionable_pattern"],
                        c.get("pitfalls", ""),
                        " ".join(c.get("mechanism_tags", [])),
                        " ".join(c.get("bottleneck_tags", [])),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        tmp_db.replace(self.db_path)

    def list_cards(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            self.rebuild_db()
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute("SELECT * FROM cards ORDER BY confidence_score DESC, speedup_vs_baseline DESC").fetchall()]
        finally:
            conn.close()

    def retrieve(
        self,
        operator_family: str,
        hardware_target: str,
        dtype: str,
        bottleneck_tags: list[str] | None = None,
        query_text: str = "",
        exclude_task_ids: list[str] | None = None,
        exclude_run_ids: list[str] | None = None,
        max_winning: int = 4,
        max_stepping: int = 2,
        max_anti: int = 3,
        max_hardware: int = 2,
        card_filter: str = "all",
        strict_dtype_match: bool = True,
        suppress_high_hurt: bool = True,
        min_score: float = 0.0,
        min_win_speedup: float = 1.0,
        min_win_sol: float | None = None,
        diversify_source_tasks: bool = True,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retrieve relevant cross-task cards with strict contamination exclusion.

        card_filter:
          - "all": hardware lessons + winning transitions + stepping stones + anti-patterns
          - "hw_only": only `hardware_lesson` cards (hardware-prior ablation A3)
          - "trajectory_only": only cross-task distilled trajectory cards
        strict_dtype_match:
          - When True, trajectory cards (`winning_transition`, `stepping_stone`, `anti_pattern`)
            must share the exact precision/dtype family with the target task (preventing e.g.
            NVFP4 scale/packing trajectories from being retrieved into FP8 tasks).
            Universal `hardware_lesson` cards remain exempt.
        suppress_high_hurt:
          - When True, auto-retire trajectory cards whose empirical cross-task feedback shows
            clear net harm (`hurt >= 5` and `helped / (helped + hurt) < 0.20`).
        """
        if card_filter not in ("all", "hw_only", "trajectory_only"):
            raise ValueError(f"Unsupported card_filter: {card_filter!r}")
        if not self.db_path.exists():
            self.rebuild_db()
        all_cards = self.list_cards()
        excl_tasks = set(exclude_task_ids or [])
        excl_runs = set(exclude_run_ids or [])
        btags = set(bottleneck_tags or [])
        q_tokens = set(re.findall(r"[a-z0-9_]+", query_text.lower()))

        def _dtype_compatible(card_dt: str, target_dt: str) -> bool:
            c_dt = (card_dt or "").lower().strip()
            t_dt = (target_dt or "").lower().strip()
            if not c_dt or not t_dt or c_dt == t_dt:
                return True
            # Quantized precision families (nvfp4 / fp4 / fp8 / int8 / int4) have incompatible
            # tensor-core instructions, scale-factor layouts, and packing semantics and must
            # never cross-pollinate when strict_dtype_match is enabled.
            quant_families = ("nvfp4", "fp4", "fp8", "int8", "int4")
            c_qf = next((q for q in quant_families if q in c_dt), None)
            t_qf = next((q for q in quant_families if q in t_dt), None)
            if c_qf is not None or t_qf is not None:
                return c_qf == t_qf
            # Multi-dtype standard float tasks (e.g. `fp16_fp32`, `fp16_bf16`) share
            # compatible memory/reduction mechanics with their constituent float dtypes.
            float_tokens = {"fp16", "bf16", "fp32", "float16", "bfloat16", "float32"}
            norm = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
            c_toks = {norm.get(tok, tok) for tok in re.split(r"[^a-z0-9]+", c_dt) if tok in float_tokens}
            t_toks = {norm.get(tok, tok) for tok in re.split(r"[^a-z0-9]+", t_dt) if tok in float_tokens}
            if c_toks and t_toks:
                return bool(c_toks & t_toks)
            return c_dt == t_dt

        scored: list[tuple[float, dict[str, Any]]] = []
        for c in all_cards:
            if c["source_task_id"] in excl_tasks or c["source_run_id"] in excl_runs:
                continue
            if card_filter == "hw_only" and c["card_type"] != "hardware_lesson":
                continue
            if card_filter == "trajectory_only" and c["card_type"] == "hardware_lesson":
                continue
            if c["card_type"] != "hardware_lesson":
                if strict_dtype_match and not _dtype_compatible(c.get("dtype", ""), dtype):
                    continue
                if suppress_high_hurt:
                    h_cnt = int(c.get("helped_count") or 0)
                    u_cnt = int(c.get("hurt_count") or 0)
                    if u_cnt >= 5 and (h_cnt + u_cnt) > 0 and (h_cnt / float(h_cnt + u_cnt)) < 0.20:
                        continue
            score = 0.0
            c_btags = set(json.loads(c["bottleneck_tags_json"] or "[]"))
            c_mtags = set(json.loads(c["mechanism_tags_json"] or "[]"))
            # Keep hardware_lesson cards strictly demand-gated (prevent prompt bloat per §6.2):
            # require matching hardware family AND at least one overlapping bottleneck/query signal.
            if c["card_type"] == "hardware_lesson":
                hw_match = (
                    c["hardware_target"].lower() == hardware_target.lower()
                    or any(tok in c["hardware_target"].lower() for tok in hardware_target.lower().split("_") if len(tok) >= 3)
                )
                tag_overlap = len(btags & c_btags)
                q_hit = any(tok in (c["title"] + " " + " ".join(c_btags) + " " + " ".join(c_mtags)).lower() for tok in q_tokens if len(tok) > 2)
                if not (hw_match and (tag_overlap > 0 or q_hit)):
                    continue
            if c["hardware_target"].lower() == hardware_target.lower():
                score += 2.0
            elif any(tok in c["hardware_target"].lower() for tok in hardware_target.lower().split("_")):
                score += 0.8
            if c["operator_family"].lower() == operator_family.lower():
                score += 2.5
            elif set(c["operator_family"].lower().split("_")) & set(operator_family.lower().split("_")):
                score += 1.2
            if c["dtype"].lower() == dtype.lower():
                score += 0.6
            score += 1.0 * len(btags & c_btags)
            if q_tokens:
                blob = (
                    f"{c['title']} {c['bottleneck_signature']} {c['actionable_pattern']} "
                    f"{c['pitfalls']} {' '.join(c_mtags)} {' '.join(c_btags)}"
                ).lower()
                hits = sum(1 for tok in q_tokens if len(tok) > 2 and tok in blob)
                score += min(2.5, 0.35 * hits)

            # Weight by measured gain (for winning/stepping) and empirical confidence
            spd_b = float(c.get("speedup_vs_baseline") or 1.0)
            ev_obj = json.loads(c["evidence_json"] or "{}")
            if c["card_type"] in ("winning_transition", "stepping_stone", "hardware_lesson"):
                score += min(2.0, max(0.0, spd_b - 1.0) * 0.5)
                if ev_obj.get("mean_sol_score") is not None:
                    # Reward genuinely higher-SOL trajectories proportionally (e.g. 0.94 vs 0.72)
                    score += max(0.0, float(ev_obj["mean_sol_score"]) - 0.50) * 4.0
            score *= float(c.get("confidence_score") or 1.0)

            c_out = dict(c)
            c_out["retrieval_score"] = round(score, 4)
            c_out["bottleneck_tags"] = sorted(c_btags)
            c_out["mechanism_tags"] = sorted(c_mtags)
            c_out["evidence"] = ev_obj
            scored.append((score, c_out))

        scored.sort(key=lambda x: (-x[0], -(x[1].get("speedup_vs_baseline") or 0.0)))

        def _pick_group(ctype: str, limit: int, *, apply_win_gates: bool = False) -> list[dict[str, Any]]:
            cands: list[dict[str, Any]] = []
            for sc, c in scored:
                if c["card_type"] != ctype:
                    continue
                if min_score > 0.0 and sc < min_score:
                    continue
                if apply_win_gates:
                    if min_win_speedup > 1.0 and float(c.get("speedup_vs_baseline") or 1.0) < min_win_speedup:
                        continue
                    if min_win_sol is not None:
                        ev_sol = (c.get("evidence") or {}).get("mean_sol_score")
                        if ev_sol is not None and float(ev_sol) < min_win_sol:
                            continue
                cands.append(c)
            if not diversify_source_tasks or limit <= 1:
                return cands[:limit]
            picked: list[dict[str, Any]] = []
            seen_src: set[str] = set()
            for c in cands:
                st = str(c.get("source_task_id") or "")
                if st not in seen_src:
                    picked.append(c)
                    seen_src.add(st)
                    if len(picked) >= limit:
                        return picked
            for c in cands:
                if c not in picked:
                    picked.append(c)
                    if len(picked) >= limit:
                        break
            return picked

        winning = _pick_group("winning_transition", max_winning, apply_win_gates=True)
        hardware = _pick_group("hardware_lesson", max_hardware)
        stepping = _pick_group("stepping_stone", max_stepping)
        anti = _pick_group("anti_pattern", max_anti)
        return {
            "winning": winning,
            "hardware_lessons": hardware,
            "stepping_stones": stepping,
            "anti_patterns": anti,
        }

    def doctor(self, prune_high_hurt: bool = False) -> dict[str, Any]:
        """Inspect Playbook health: type counts, dtype breakdown, Rule-of-3 promotions, and toxic cards."""
        if not self.db_path.exists():
            self.rebuild_db()
        cards = self.list_cards()
        by_type: dict[str, int] = {}
        by_dtype: dict[str, int] = {}
        toxic: list[dict[str, Any]] = []
        promote_ready: list[dict[str, Any]] = []
        for c in cards:
            ct = c["card_type"]
            by_type[ct] = by_type.get(ct, 0) + 1
            dt = c["dtype"]
            by_dtype[dt] = by_dtype.get(dt, 0) + 1
            h = int(c.get("helped_count") or 0)
            u = int(c.get("hurt_count") or 0)
            if ct != "hardware_lesson" and u >= 5 and (h + u) > 0 and (h / float(h + u)) < 0.20:
                toxic.append({
                    "card_id": c["card_id"],
                    "card_type": ct,
                    "dtype": dt,
                    "helped": h,
                    "hurt": u,
                    "confidence": round(float(c.get("confidence_score") or 0.0), 3),
                    "title": c["title"],
                })
            if int(c.get("ready_for_helper_promotion") or 0) == 1:
                promote_ready.append({
                    "card_id": c["card_id"],
                    "distinct_helped_tasks": int(c.get("distinct_helped_tasks") or 0),
                    "helped": h,
                    "hurt": u,
                    "title": c["title"],
                })

        pruned_ids: list[str] = []
        if prune_high_hurt and toxic:
            toxic_set = {t["card_id"] for t in toxic}
            with self._write_lock():
                kept = [c for c in self._iter_jsonl(self.cards_ledger) if c.get("card_id") not in toxic_set]
                tmp = self.cards_ledger.with_suffix(".jsonl.tmp")
                tmp.write_text(
                    "\n".join(json.dumps(c, ensure_ascii=False, sort_keys=True) for c in kept) + ("\n" if kept else ""),
                    encoding="utf-8",
                )
                tmp.replace(self.cards_ledger)
                self._rebuild_db_unlocked()
            pruned_ids = sorted(toxic_set)

        return {
            "playbook_dir": str(self.playbook_dir),
            "total_cards": len(cards) - len(pruned_ids),
            "by_type": by_type,
            "by_dtype": by_dtype,
            "toxic_high_hurt_cards": toxic,
            "pruned_card_ids": pruned_ids,
            "ready_for_helper_promotion": promote_ready,
        }

    def merge_from(self, other_dir: Path, *, min_win_sol: float = 0.70, skip_high_hurt: bool = True) -> dict[str, Any]:
        """Import high-quality non-toxic cards from another Playbook directory (idempotent)."""
        other = TrajectoryPlaybook(Path(other_dir))
        if not other.db_path.exists():
            other.rebuild_db()
        raw_by_id = {c["card_id"]: c for c in other._iter_jsonl(other.cards_ledger) if c.get("card_id")}
        to_add: list[dict[str, Any]] = []
        skipped_low_quality = 0
        skipped_toxic = 0
        for row in other.list_cards():
            cid = row["card_id"]
            raw = raw_by_id.get(cid)
            if not raw:
                continue
            ct = row["card_type"]
            h = int(row.get("helped_count") or 0)
            u = int(row.get("hurt_count") or 0)
            if skip_high_hurt and ct != "hardware_lesson" and u >= 5 and (h + u) > 0 and (h / float(h + u)) < 0.20:
                skipped_toxic += 1
                continue
            if ct == "winning_transition":
                ev = raw.get("evidence") or {}
                msol = ev.get("mean_sol_score")
                if msol is not None and float(msol) < min_win_sol:
                    skipped_low_quality += 1
                    continue
            to_add.append(raw)
        added = self.add_cards(to_add)
        return {
            "source": str(other_dir),
            "added_count": len(added),
            "skipped_low_quality": skipped_low_quality,
            "skipped_toxic": skipped_toxic,
            "total_cards_after": len(self.list_cards()),
        }

    def format_for_prompt(self, retrieved: dict[str, list[dict[str, Any]]], include_code: bool = False) -> str:
        """Render compact cross-task trajectory cards for LLM Controller / Child prompts.

        Defaults to `include_code=False` (mechanism-only abstraction) to prevent prompt
        anchoring to a single prior backend (e.g., locking a Triton-only local optimum)
        while keeping prompt tokens compact.
        """
        blocks: list[str] = []
        hw_list = retrieved.get("hardware_lessons") or []
        all_empty = not (retrieved["winning"] or hw_list or retrieved["stepping_stones"] or retrieved["anti_patterns"])
        if all_empty:
            return ""

        blocks.append("## Cross-Task Reusable Trajectory Playbook (Verified Empirical Priors)")
        blocks.append(
            "These cards were distilled from verified GPU runs on OTHER operators. "
            "Treat them as backend-agnostic optimization mechanisms and pitfalls to adapt — NEVER as rigid templates. "
            "If the current backend (e.g., Triton) plateaus below theoretical bandwidth/latency limits, feel free to "
            "switch backends (e.g., native CUDA C++ via torch.utils.cpp_extension.load_inline) while still honoring "
            "the hardware and numerical principles below. "
            "When you adopt or adapt a card, include its card_id in cited_card_ids."
        )

        if retrieved["winning"]:
            blocks.append("\n### High-Leverage Winning Transitions")
            for c in retrieved["winning"]:
                ev = c["evidence"]
                blocks.append(
                    f"- [{c['card_id']}] **{c['title']}** "
                    f"(from `{c['source_task_id']}` on `{c['hardware_target']}`, "
                    f"gain={c.get('speedup_vs_parent') or 1.0:.2f}x vs parent, "
                    f"{c.get('speedup_vs_baseline') or 1.0:.2f}x vs baseline, "
                    f"robust={ev.get('robust_verdict', 'UNKNOWN')}, tags={c['mechanism_tags']})\n"
                    f"  - When: {c['bottleneck_signature']}\n"
                    f"  - Mechanism: {c['actionable_pattern']}\n"
                    f"  - Watch out: {c['pitfalls']}"
                )
                if include_code and c.get("code_snippet"):
                    snippet = "\n    ".join(c["code_snippet"].splitlines()[:22])
                    blocks.append(f"  - Key code pattern:\n    ```python\n    {snippet}\n    ```")

        if hw_list:
            blocks.append("\n### Hardware Architecture Priors (Matched on Demand)")
            for c in hw_list:
                blocks.append(
                    f"- [{c['card_id']}] **{c['title']}** (target=`{c['hardware_target']}`)\n"
                    f"  - Guidance: {c['actionable_pattern']}\n"
                    f"  - Pitfall: {c['pitfalls']}"
                )

        if retrieved["stepping_stones"]:
            blocks.append("\n### Stepping-Stone Paths (Temporary Dip -> Later Breakthrough)")
            for c in retrieved["stepping_stones"]:
                blocks.append(
                    f"- [{c['card_id']}] **{c['title']}** (from `{c['source_task_id']}`)\n"
                    f"  - Pattern: {c['actionable_pattern']}\n"
                    f"  - Caution: {c['pitfalls']}"
                )

        if retrieved["anti_patterns"]:
            blocks.append("\n### Verified Anti-Patterns & Failure Modes to Avoid")
            for c in retrieved["anti_patterns"]:
                blocks.append(
                    f"- [{c['card_id']}] **{c['title']}** (from `{c['source_task_id']}`)\n"
                    f"  - Failure/Trap: {c['pitfalls']}\n"
                    f"  - Avoid / Fix: {c['actionable_pattern']}"
                )
        return "\n".join(blocks)


def distill_run_to_playbook(
    archive: RunArchive,
    playbook: TrajectoryPlaybook,
    llm_client: Any | None = None,
    min_gain_ratio: float = 1.04,
    min_win_speedup: float = 1.10,
) -> dict[str, Any]:
    """Distill a completed run's lineage archive into reusable TrajectoryCards."""
    meta = archive.get_run_meta()
    contract = archive.load_contract()
    rows = archive.query_readonly("SELECT * FROM v_scored_trials ORDER BY trial_id ASC")
    by_id = {r["trial_id"]: r for r in rows}

    # Identify best valid node and trace its root->best lineage path
    best_rows = archive.query_readonly("SELECT * FROM v_best_correct LIMIT 1")
    best_id = best_rows[0]["trial_id"] if best_rows else None
    best_path_ids: list[str] = []
    cur = best_id
    seen: set[str] = set()
    while cur and cur not in seen and cur in by_id:
        seen.add(cur)
        best_path_ids.append(cur)
        cur = by_id[cur].get("source_parent_id")
    best_path_ids.reverse()
    best_path_set = set(best_path_ids)

    cards: list[dict[str, Any]] = []
    best_speedup_overall = float(by_id[best_id]["geomean_speedup_vs_baseline"]) if best_id and by_id[best_id].get("geomean_speedup_vs_baseline") else 1.0

    # Track running best over trial creation order to detect stepping stones
    running_best = 1.0
    running_best_at_trial: dict[str, float] = {}
    for r in rows:
        tid = r["trial_id"]
        running_best_at_trial[tid] = running_best
        spd = r.get("geomean_speedup_vs_baseline")
        if r.get("correct") == 1 and r.get("anti_cheat_pass") == 1 and r.get("robust_verdict") != "NOT_ROBUST" and spd:
            running_best = max(running_best, float(spd))

    for r in rows:
        tid = r["trial_id"]
        if tid == "baseline":
            continue
        pid = r.get("source_parent_id") or "baseline"
        parent = by_id.get(pid)
        parent_spd = float(parent["geomean_speedup_vs_baseline"]) if (parent and parent.get("geomean_speedup_vs_baseline")) else 1.0
        cand_spd = float(r["geomean_speedup_vs_baseline"]) if r.get("geomean_speedup_vs_baseline") else None
        cand_code = Path(r["source_path"]).read_text(encoding="utf-8") if Path(r["source_path"]).exists() else ""
        parent_code = (
            Path(parent["source_path"]).read_text(encoding="utf-8")
            if (parent and Path(parent["source_path"]).exists())
            else ""
        )
        mtags = infer_mechanism_tags(cand_code, json.loads(r["mechanism_tags_json"] or "[]"))
        diff_excerpt = extract_compact_diff(parent_code, cand_code)
        code_excerpt = extract_key_code_excerpt(cand_code)

        is_valid = (
            r.get("correct") == 1
            and r.get("anti_cheat_pass") == 1
            and r.get("robust_verdict") != "NOT_ROBUST"
            and cand_spd is not None
        )

        # 1. Winning transitions (valid + clear gain over parent or strong overall gain)
        # Quality gate: require meaningful overall speedup >= min_win_speedup so suboptimal
        # runs still record anti_patterns without polluting winning_transition retrieval.
        if is_valid and cand_spd is not None:
            gain_vs_parent = cand_spd / parent_spd if parent_spd > 0 else cand_spd
            if cand_spd >= min_win_speedup and (gain_vs_parent >= min_gain_ratio or tid == best_id):
                card_id = f"card_win_{sha256_text(meta['run_id'] + ':' + tid)[:10]}"
                title = f"{r['direction'][:80]}"
                pattern = (
                    f"Hypothesis: {r['hypothesis']} | Direction: {r['direction']} | "
                    f"Mechanisms detected: {', '.join(mtags)}."
                )
                pitfalls = (
                    f"Verified max_abs_error={r.get('max_abs_error')}, "
                    f"max_abs_mean_drift={r.get('max_abs_mean_drift')}, "
                    f"peak_memory_mb={r.get('peak_memory_mb')}, robust={r.get('robust_verdict')}. "
                    "Always validate unaligned tail blocks and non-power-of-two inner dims."
                )
                card = {
                    "card_id": card_id,
                    "card_type": "winning_transition",
                    "title": title,
                    "source_run_id": meta["run_id"],
                    "source_task_id": meta["task_id"],
                    "source_trial_id": tid,
                    "operator_family": meta["operator_family"],
                    "hardware_target": meta["hardware_target"],
                    "dtype": meta["dtype"],
                    "bottleneck_tags": contract.bottleneck_tags,
                    "mechanism_tags": mtags,
                    "bottleneck_signature": f"{meta['operator_family']} ({meta['dtype']} on {meta['hardware_target']}), tags={contract.bottleneck_tags}",
                    "actionable_pattern": pattern,
                    "code_snippet": code_excerpt,
                    "pitfalls": pitfalls,
                    "evidence": {
                        "exec_id": r["exec_id"],
                        "source_parent_id": pid,
                        "speedup_vs_parent": round(gain_vs_parent, 4),
                        "speedup_vs_baseline": round(cand_spd, 4),
                        "median_latency_ms": r.get("median_latency_ms"),
                        "peak_memory_mb": r.get("peak_memory_mb"),
                        "max_abs_error": r.get("max_abs_error"),
                        "max_abs_mean_drift": r.get("max_abs_mean_drift"),
                        "robust_verdict": r.get("robust_verdict"),
                        "on_best_path": tid in best_path_set,
                        "diff_excerpt": diff_excerpt,
                    },
                    "speedup_vs_parent": round(gain_vs_parent, 4),
                    "speedup_vs_baseline": round(cand_spd, 4),
                }
                cards.append(card)

            # 2. Stepping-stone detection (CompoundingKernel §7 criterion)
            if tid in best_path_set and tid != best_id:
                rb_before = running_best_at_trial.get(tid, 1.0)
                is_dip_vs_parent = (cand_spd < 0.95 * parent_spd)
                is_below_running_best = (cand_spd < 0.90 * rb_before)
                if is_dip_vs_parent or is_below_running_best:
                    card_id = f"card_step_{sha256_text(meta['run_id'] + ':' + tid)[:10]}"
                    cards.append(
                        {
                            "card_id": card_id,
                            "card_type": "stepping_stone",
                            "title": f"Stepping stone: {r['direction'][:65]}",
                            "source_run_id": meta["run_id"],
                            "source_task_id": meta["task_id"],
                            "source_trial_id": tid,
                            "operator_family": meta["operator_family"],
                            "hardware_target": meta["hardware_target"],
                            "dtype": meta["dtype"],
                            "bottleneck_tags": contract.bottleneck_tags,
                            "mechanism_tags": mtags,
                            "bottleneck_signature": f"Structural rewrite on {meta['operator_family']} where first attempt dipped to {cand_spd:.2f}x before descendants hit {best_speedup_overall:.2f}x",
                            "actionable_pattern": (
                                f"Do not discard structural rewrite '{r['direction']}' if its initial speed dips "
                                f"({cand_spd:.2f}x vs parent {parent_spd:.2f}x); follow-up tuning on this lineage reached {best_speedup_overall:.2f}x."
                            ),
                            "code_snippet": diff_excerpt or code_excerpt,
                            "pitfalls": "Requires follow-up pass on block sizing, register pressure, or warp config to unlock full speed.",
                            "evidence": {
                                "exec_id": r["exec_id"],
                                "dip_speedup": round(cand_spd, 4),
                                "parent_speedup": round(parent_spd, 4),
                                "eventual_best_speedup": round(best_speedup_overall, 4),
                                "best_descendant": best_id,
                            },
                            "speedup_vs_parent": round(cand_spd / parent_spd, 4) if parent_spd > 0 else 1.0,
                            "speedup_vs_baseline": round(best_speedup_overall, 4),
                        }
                    )

        # 3. Anti-patterns (failures, NOT_ROBUST, or severe slowdown)
        else:
            if r.get("exec_id"):
                card_id = f"card_anti_{sha256_text(meta['run_id'] + ':' + tid)[:10]}"
                fcat = r.get("failure_category") or "execution_failure"
                fsum = str(r.get("failure_summary") or "failed verification")[:320]
                cards.append(
                    {
                        "card_id": card_id,
                        "card_type": "anti_pattern",
                        "title": f"Avoid ({fcat}): {r['direction'][:60]}",
                        "source_run_id": meta["run_id"],
                        "source_task_id": meta["task_id"],
                        "source_trial_id": tid,
                        "operator_family": meta["operator_family"],
                        "hardware_target": meta["hardware_target"],
                        "dtype": meta["dtype"],
                        "bottleneck_tags": contract.bottleneck_tags,
                        "mechanism_tags": mtags,
                        "bottleneck_signature": f"Failure mode `{fcat}` in {meta['operator_family']} ({meta['dtype']} on {meta['hardware_target']})",
                        "actionable_pattern": f"When attempting '{r['direction']}', guard against: {fsum}",
                        "code_snippet": diff_excerpt[:800],
                        "pitfalls": f"Failed gate `{fcat}`: {fsum}",
                        "evidence": {
                            "exec_id": r["exec_id"],
                            "failure_category": fcat,
                            "failure_summary": fsum,
                            "robust_verdict": r.get("robust_verdict"),
                        },
                        "speedup_vs_parent": None,
                        "speedup_vs_baseline": None,
                    }
                )
        if is_valid and cand_spd is not None and (cand_spd / parent_spd) < 0.88 and tid not in best_path_set:
            card_id = f"card_slow_{sha256_text(meta['run_id'] + ':' + tid)[:10]}"
            cards.append(
                {
                    "card_id": card_id,
                    "card_type": "anti_pattern",
                    "title": f"Slowdown ({cand_spd / parent_spd:.2f}x): {r['direction'][:55]}",
                    "source_run_id": meta["run_id"],
                    "source_task_id": meta["task_id"],
                    "source_trial_id": tid,
                    "operator_family": meta["operator_family"],
                    "hardware_target": meta["hardware_target"],
                    "dtype": meta["dtype"],
                    "bottleneck_tags": contract.bottleneck_tags,
                    "mechanism_tags": mtags,
                    "bottleneck_signature": f"Performance regression on {meta['operator_family']} ({meta['hardware_target']})",
                    "actionable_pattern": f"'{r['direction']}' regressed latency ({cand_spd:.2f}x vs parent {parent_spd:.2f}x) without yielding stronger descendants.",
                    "code_snippet": diff_excerpt[:600],
                    "pitfalls": f"Measured slowdown: {cand_spd / parent_spd:.2f}x relative to {pid}.",
                    "evidence": {
                        "exec_id": r["exec_id"],
                        "speedup_vs_parent": round(cand_spd / parent_spd, 4),
                        "speedup_vs_baseline": round(cand_spd, 4),
                    },
                    "speedup_vs_parent": round(cand_spd / parent_spd, 4),
                    "speedup_vs_baseline": round(cand_spd, 4),
                }
            )

    # Optional LLM abstraction pass to make winning & anti-pattern cards cross-operator general
    if llm_client is not None and cards:
        try:
            _refine_cards_with_llm(llm_client, meta, cards)
        except Exception:
            # Distillation must remain robust even if optional LLM abstraction fails
            pass

    added_ids = playbook.add_cards(cards)
    return {
        "run_id": meta["run_id"],
        "task_id": meta["task_id"],
        "best_trial_id": best_id,
        "best_speedup_vs_baseline": best_speedup_overall,
        "best_path": best_path_ids,
        "cards_extracted": len(cards),
        "cards_added": len(added_ids),
        "card_ids": [c["card_id"] for c in cards],
    }


def _refine_cards_with_llm(llm_client: Any, meta: dict[str, Any], cards: list[dict[str, Any]]) -> None:
    """Use LLM to generalize operator-specific cards into reusable cross-operator patterns."""
    compact = [
        {
            "card_id": c["card_id"],
            "card_type": c["card_type"],
            "title": c["title"],
            "mechanism_tags": c["mechanism_tags"],
            "actionable_pattern": c["actionable_pattern"],
            "pitfalls": c["pitfalls"],
            "speedup_vs_parent": c["speedup_vs_parent"],
            "speedup_vs_baseline": c["speedup_vs_baseline"],
            "code_snippet": c["code_snippet"][:1000],
        }
        for c in cards[:8]
    ]
    prompt = (
        "You are distilling verified GPU kernel optimization trajectories into reusable cross-task "
        "engineering cards for future kernel optimization on OTHER operators.\n"
        f"Source run: task={meta['task_id']}, family={meta['operator_family']}, hw={meta['hardware_target']}, dtype={meta['dtype']}.\n"
        "For each card, return a JSON object mapping card_id -> "
        "{\"title\": str, \"bottleneck_signature\": str, \"actionable_pattern\": str, \"pitfalls\": str}.\n"
        "Rules:\n"
        "1. Generalize away operator-specific variable names so the GPU pattern transfers cleanly to OTHER fused/elementwise/reduction/norm/activation kernels.\n"
        "2. Stay concrete: preserve exact Triton/CUDA techniques (tiling, multi-row CTA, FP32 accumulation, masking, warp/stage counts, avoiding intermediate HBM writes, numerical pitfalls).\n"
        "3. Never fabricate numbers or contradict the measured evidence.\n"
        "4. Output ONLY valid JSON.\n\n"
        f"Cards:\n{json.dumps(compact, ensure_ascii=False, indent=2)}"
    )
    raw = llm_client.complete_json(prompt, system="Return strict JSON only.")
    if not isinstance(raw, dict):
        return
    for c in cards:
        upd = raw.get(c["card_id"])
        if isinstance(upd, dict):
            for field in ("title", "bottleneck_signature", "actionable_pattern", "pitfalls"):
                if isinstance(upd.get(field), str) and upd[field].strip():
                    c[field] = upd[field].strip()
