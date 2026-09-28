"""Phase 2B: exact-match failure / recovery / correctness-event comparison, 3B <-> 7B.

Reads only the committed Phase-2A trajectory tables
    results/3b_7b_comparison/trajectories/trajectory_long.csv
    results/3b_7b_comparison/trajectories/trajectory_summary.csv
    results/3b_7b_comparison/trajectories/correctness_transitions.csv
and writes event-structure counts, registries, figures and a summary to
results/3b_7b_comparison/phase2b_events/.

Correctness-event structure only. Every failure/recovery term means an
exact-match failure/recovery under the frozen protocol. Uncertainty metrics
are not read or used; no warning, threshold, AUROC, precision/recall,
lead-time, risk-coverage or EWMA/CUSUM quantity is computed, and no model or
family ranking is made.

Primary event fields are the new explicit Phase-2A fields (first_failure_stage,
first_c_to_w_severity, any_corrupted_stage_incorrect, has_recovery,
first_recovery_stage, C->W / W->C counts) and correctness_pattern; the
Analysis-B-compatible fields are only consistency-checked.

Run from the repository root:
    python scripts/analyze_3b_7b_failure_events.py [--check]
With --check nothing is written; existing outputs must equal a fresh run.
"""

import argparse
import csv
import hashlib
import io
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from analyze_blur_trajectories import normalize_answer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAJ_DIR = Path("results/3b_7b_comparison/trajectories")
LONG_CSV = TRAJ_DIR / "trajectory_long.csv"
SUMMARY_CSV = TRAJ_DIR / "trajectory_summary.csv"
TRANSITIONS_CSV = TRAJ_DIR / "correctness_transitions.csv"
TRAJ_REPORT = TRAJ_DIR / "TRAJECTORY_VALIDATION.md"
OUTPUT_DIR = Path("results/3b_7b_comparison/phase2b_events")

MODELS = ["3b", "7b"]
MODEL_LABELS = {"3b": "Qwen2.5-VL-3B", "7b": "Qwen2.5-VL-7B"}
FAMILIES = ["blur", "dark", "noise", "jpeg"]
SCOPES = ["all"] + FAMILIES
STAGES = ["clean", "mild", "medium", "severe"]
CORRUPTED = STAGES[1:]
PAIRS = ["clean->mild", "mild->medium", "medium->severe"]
TYPES = ["C->C", "C->W", "W->W", "W->C"]
BUCKETS = ["1", "2-4", "5+"]
BOOL_COLUMNS = {
    "is_shared_clean_baseline", "is_correct", "answer_changed_from_clean", "is_5plus_tokens",
    "clean_correct", "mild_correct", "medium_correct", "severe_correct", "final_severe_correct",
    "any_corrupted_stage_incorrect", "has_recovery", "already_incorrect_clean", "ever_failed_under_corruption",
    "ever_recovered_after_failure", "from_correct", "to_correct", "answer_changed", "length_bucket_changed",
}
ALL_PATTERNS = ["".join("C" if (n >> (3 - i)) & 1 == 0 else "W" for i in range(4)) for n in range(16)]
FORBIDDEN_WORDS = ["prove", "superior", "best", "worst", "better", "worse", "winner", "easiest", "hardest",
                   "formatting error", "semantically correct", "reliable warning"]
FORBIDDEN_COLUMN_TERMS = ["warning", "risk", "threshold", "alarm", "auroc", "calibrat", "score", "uncertainty",
                          "entropy", "probability", "nll"]

MODEL_COLORS = {"3b": "#2a78d6", "7b": "#eb6834"}
NEUTRAL = "#52514e"
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"


class EventError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EventError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="Require existing outputs to equal a fresh run; write nothing.")
    return parser.parse_args()


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    require(proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def read_verified(path: Path, recorded: dict) -> list:
    require(bool(git("ls-files", "--", path.as_posix()).strip()), f"{path} is not tracked.")
    require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")
    text = (REPO_ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    require(recorded.get(path.name) == digest, f"{path} SHA-256 {digest} != recorded {recorded.get(path.name)}.")
    return list(csv.DictReader(io.StringIO(text)))


def load_inputs() -> tuple:
    for path in (TRAJ_REPORT, Path("scripts/analyze_blur_trajectories.py")):
        require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")
    report = (REPO_ROOT / TRAJ_REPORT).read_text(encoding="utf-8")
    recorded = dict(re.findall(r"^\| `([a-z_]+\.csv)` \| \d+ \| `([0-9a-f]{64})` \|$", report, flags=re.M))
    long_rows = read_verified(LONG_CSV, recorded)
    summary = read_verified(SUMMARY_CSV, recorded)
    transitions = read_verified(TRANSITIONS_CSV, recorded)
    digests = {name: recorded[name] for name in (LONG_CSV.name, SUMMARY_CSV.name, TRANSITIONS_CSV.name)}
    for rows in (long_rows, summary, transitions):
        for r in rows:
            for key in BOOL_COLUMNS & set(r):
                require(r[key] in ("True", "False"), f"{key}: expected True/False, got {r[key]!r}.")
                r[key] = r[key] == "True"
    for r in long_rows:
        r["num_non_special_answer_tokens"] = int(r["num_non_special_answer_tokens"])
    for t in transitions:
        t["transition_index"] = int(t["transition_index"])
        t["tokens_from"], t["tokens_to"] = int(t["tokens_from"]), int(t["tokens_to"])
    for s in summary:
        s["number_of_C_to_W_transitions"] = int(s["number_of_C_to_W_transitions"])
        s["number_of_W_to_C_transitions"] = int(s["number_of_W_to_C_transitions"])
    return long_rows, summary, transitions, digests


# --------------------------------------------------------------------------
# Validation of the inputs (gates 1-4, 12, 14, 15)
# --------------------------------------------------------------------------

def bucket(tokens: int) -> str:
    return "1" if tokens == 1 else ("2-4" if tokens <= 4 else "5+")


def validate_inputs(long_rows: list, summary: list, transitions: list) -> dict:
    require(len(summary) == 160, f"trajectory_summary has {len(summary)} rows, expected 160.")
    require(len(transitions) == 480, f"correctness_transitions has {len(transitions)} rows, expected 480.")
    require(len(long_rows) == 640, f"trajectory_long has {len(long_rows)} rows, expected 640.")
    require(Counter(s["model"] for s in summary) == Counter({"3b": 80, "7b": 80}), "80 trajectories per model.")
    require(set(Counter((s["model"], s["family"]) for s in summary).values()) == {20}
            and len({(s["model"], s["family"]) for s in summary}) == 8, "20 trajectories per model/family.")
    keys = [s["trajectory_key"] for s in summary]
    require(len(set(keys)) == 160, "Duplicate trajectory keys.")

    stages = {}
    for r in long_rows:
        stages.setdefault(r["trajectory_key"], {})[r["stage"]] = r
        # Frozen exact-match correctness, unchanged (gate 15) and bucket fidelity (gate 14).
        require(normalize_answer(r["generated_answer"]) == r["normalized_prediction"], "normalized prediction.")
        require(r["is_correct"] == (r["normalized_prediction"] == r["normalized_ground_truth"]),
                f"{r['trajectory_key']}/{r['stage']}: exact-match correctness changed.")
        require(r["answer_length_bucket"] == bucket(r["num_non_special_answer_tokens"])
                and r["is_5plus_tokens"] == (r["num_non_special_answer_tokens"] >= 5), "answer-length bucket.")
    require(set(stages) == set(keys) and all(sorted(v) == sorted(STAGES) for v in stages.values()),
            "Each trajectory needs clean/mild/medium/severe once.")

    by_traj_t = {}
    for t in transitions:
        by_traj_t.setdefault(t["trajectory_key"], []).append(t)
        a, b = stages[t["trajectory_key"]][t["from_stage"]], stages[t["trajectory_key"]][t["to_stage"]]
        require(f"{t['from_stage']}->{t['to_stage']}" == PAIRS[t["transition_index"] - 1], "transition order.")
        require((t["from_correct"], t["to_correct"]) == (a["is_correct"], b["is_correct"]), "transition correctness.")
        require(t["transition_type"] == ("C" if a["is_correct"] else "W") + "->" + ("C" if b["is_correct"] else "W"),
                "transition type.")
        require(t["answer_changed"] == (a["normalized_prediction"] != b["normalized_prediction"]), "answer_changed.")
        require((t["tokens_from"], t["tokens_to"]) == (a["num_non_special_answer_tokens"], b["num_non_special_answer_tokens"])
                and t["length_bucket_to"] == bucket(t["tokens_to"]) and t["length_bucket_from"] == bucket(t["tokens_from"]),
                "transition token context.")
    require(all(len(v) == 3 for v in by_traj_t.values()) and set(by_traj_t) == set(keys), "3 transitions per trajectory.")

    # Event fields must follow mechanically from the pattern and the transitions.
    for s in summary:
        st = stages[s["trajectory_key"]]
        pattern = "".join("C" if st[x]["is_correct"] else "W" for x in STAGES)
        require(s["correctness_pattern"] == pattern, f"{s['trajectory_key']}: correctness_pattern.")
        ts = sorted(by_traj_t[s["trajectory_key"]], key=lambda t: t["transition_index"])
        cw = [t["to_stage"] for t in ts if t["transition_type"] == "C->W"]
        wc = [t["to_stage"] for t in ts if t["transition_type"] == "W->C"]
        first_w = pattern.find("W")
        expected = {
            "first_failure_stage": STAGES[first_w] if first_w >= 0 else "none",
            "first_c_to_w_severity": cw[0] if cw else "none",
            "any_corrupted_stage_incorrect": "W" in pattern[1:],
            "has_recovery": bool(wc),
            "first_recovery_stage": wc[0] if wc else "none",
            "number_of_C_to_W_transitions": len(cw),
            "number_of_W_to_C_transitions": len(wc),
        }
        for field, value in expected.items():
            require(s[field] == value, f"{s['trajectory_key']}: {field} = {s[field]!r}, expected {value!r}.")
        # Gate 12: a clean error alone never yields a corruption C->W event.
        if pattern[0] == "W":
            require(s["first_c_to_w_severity"] == "none" or s["first_c_to_w_severity"] in cw,
                    f"{s['trajectory_key']}: C->W without a C->W transition.")
            require(s["first_c_to_w_severity"] != "clean", "clean is never a C->W severity.")
        # Analysis-B-compatible fields: consistency only.
        require(s["ever_failed_under_corruption"] == bool(cw), "Analysis-B ever_failed_under_corruption.")
        require(s["already_incorrect_clean"] == (pattern[0] == "W"), "Analysis-B already_incorrect_clean.")
    return {"stages": stages, "transitions_by_traj": by_traj_t}


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def in_scope(row: dict, model: str, scope: str) -> bool:
    return row["model"] == model and (scope == "all" or row["family"] == scope)


def pattern_counts(summary: list) -> list:
    out = []
    for m in MODELS:
        for scope in SCOPES:
            c = Counter(s["correctness_pattern"] for s in summary if in_scope(s, m, scope))
            for p in ALL_PATTERNS:
                if c[p]:
                    out.append({"model": m, "family": scope, "correctness_pattern": p,
                                "pattern_display": "-".join(p), "count": c[p]})
            require(sum(c.values()) == (80 if scope == "all" else 20), "pattern counts do not reconcile.")
    return out


def categorical_counts(summary: list, field: str, categories: list, expected_total: int = 160) -> list:
    out = []
    for m in MODELS:
        for scope in SCOPES:
            c = Counter(s[field] for s in summary if in_scope(s, m, scope))
            require(set(c) <= set(categories), f"Unexpected {field} values {set(c) - set(categories)}.")
            rec = {"model": m, "family": scope}
            rec.update({cat: c.get(cat, 0) for cat in categories})
            rec["total"] = sum(c.values())
            out.append(rec)
    require(sum(r["total"] for r in out if r["family"] == "all") == expected_total, f"{field} totals != 160.")
    for m in MODELS:
        fam = [r for r in out if r["model"] == m and r["family"] != "all"]
        total = next(r for r in out if r["model"] == m and r["family"] == "all")
        for cat in categories:
            require(sum(r[cat] for r in fam) == total[cat], f"{field}: family counts do not sum to model total.")
    return out


def presence_counts(summary: list) -> list:
    out = []
    for m in MODELS:
        for scope in SCOPES:
            sub = [s for s in summary if in_scope(s, m, scope)]
            k = sum(s["any_corrupted_stage_incorrect"] for s in sub)
            out.append({"model": m, "family": scope, "at_least_one_incorrect_corrupted_stage": k,
                        "all_corrupted_stages_correct": len(sub) - k, "total": len(sub)})
    return out


def transition_counts(transitions: list) -> list:
    out = []

    def add(model, family, pair, sub):
        c = Counter(t["transition_type"] for t in sub)
        rec = {"model": model, "family": family, "adjacent_pair": pair}
        rec.update({ty: c.get(ty, 0) for ty in TYPES})
        rec["total"] = len(sub)
        out.append(rec)

    for m in ["all"] + MODELS:
        for scope in SCOPES:
            for pair in ["all"] + PAIRS:
                sub = [t for t in transitions
                       if (m == "all" or t["model"] == m) and (scope == "all" or t["family"] == scope)
                       and (pair == "all" or f"{t['from_stage']}->{t['to_stage']}" == pair)]
                add(m, scope, pair, sub)
    grand = next(r for r in out if (r["model"], r["family"], r["adjacent_pair"]) == ("all", "all", "all"))
    require(grand["total"] == 480 and sum(grand[ty] for ty in TYPES) == 480, "Transition counts != 480.")
    for m in MODELS:
        require(sum(r["total"] for r in out if r["model"] == m and r["family"] != "all" and r["adjacent_pair"] != "all")
                == 240, "Model transitions do not reconcile to 240.")
        require(sum(r["total"] for r in out if r["model"] == m and r["family"] == "all" and r["adjacent_pair"] != "all")
                == 240, "Model pair transitions do not reconcile to 240.")
    require(sum(r["total"] for r in out if r["model"] in MODELS and r["family"] == "all" and r["adjacent_pair"] == "all")
            == 480, "Per-model transitions do not reconcile to 480.")
    return out


def recovery_counts(summary: list) -> list:
    out = []
    for m in MODELS:
        for scope in SCOPES:
            sub = [s for s in summary if in_scope(s, m, scope)]
            rec = {"model": m, "family": scope, "trajectories": len(sub),
                   "with_any_w_to_c": sum(s["has_recovery"] for s in sub)}
            for st in CORRUPTED:
                rec[f"first_recovery_{st}"] = sum(s["first_recovery_stage"] == st for s in sub)
            rec["exactly_one_w_to_c"] = sum(s["number_of_W_to_C_transitions"] == 1 for s in sub)
            rec["two_or_more_w_to_c"] = sum(s["number_of_W_to_C_transitions"] >= 2 for s in sub)
            require(rec["with_any_w_to_c"] == rec["exactly_one_w_to_c"] + rec["two_or_more_w_to_c"]
                    == sum(rec[f"first_recovery_{st}"] for st in CORRUPTED), "Recovery counts do not reconcile.")
            out.append(rec)
    return out


def stage_block(stages: dict, prefix: str = "") -> dict:
    rec = {}
    for st in STAGES:
        rec[f"{prefix}{st}_generated_answer"] = stages[st]["generated_answer"]
        rec[f"{prefix}{st}_normalized_prediction"] = stages[st]["normalized_prediction"]
        rec[f"{prefix}{st}_tokens"] = stages[st]["num_non_special_answer_tokens"]
    return rec


def recovery_registry(summary: list, ctx: dict) -> list:
    out = []
    for s in summary:
        if s["has_recovery"]:
            st = ctx["stages"][s["trajectory_key"]]
            require(s["number_of_W_to_C_transitions"] >= 1, "recovery registry row without W->C.")
            rec = {c: s[c] for c in ("trajectory_key", "model", "family", "image_id", "question_id")}
            rec.update({"question": st["clean"]["question"], "ground_truth": st["clean"]["ground_truth"],
                        "correctness_pattern": s["correctness_pattern"]})
            rec.update(stage_block(st))
            rec.update({c: s[c] for c in ("first_failure_stage", "first_c_to_w_severity", "first_recovery_stage",
                                          "number_of_C_to_W_transitions", "number_of_W_to_C_transitions")})
            out.append(rec)
    return out


def clean_incorrect_registry(summary: list, ctx: dict) -> tuple:
    out = []
    for s in summary:
        if s["first_failure_stage"] == "clean":
            st = ctx["stages"][s["trajectory_key"]]
            require(not st["clean"]["is_correct"], "clean-incorrect registry row with correct clean stage.")
            rec = {c: s[c] for c in ("trajectory_key", "model", "family", "image_id", "question_id")}
            rec.update({"question": st["clean"]["question"], "ground_truth": st["clean"]["ground_truth"],
                        "clean_generated_answer": st["clean"]["generated_answer"],
                        "clean_normalized_prediction": st["clean"]["normalized_prediction"],
                        "correctness_pattern": s["correctness_pattern"]})
            rec.update({c: s[c] for c in ("first_c_to_w_severity", "any_corrupted_stage_incorrect", "has_recovery",
                                          "first_recovery_stage", "number_of_W_to_C_transitions")})
            rec.update({f"{x}_tokens": st[x]["num_non_special_answer_tokens"] for x in STAGES})
            out.append(rec)
    unique = {}
    for m in MODELS:
        samples = sorted({(r["image_id"], r["question_id"]) for r in out if r["model"] == m})
        require(sum(r["model"] == m for r in out) == 4 * len(samples),
                "Each clean-incorrect sample must appear in exactly 4 family trajectories.")
        unique[m] = samples
    return out, unique


def cross_model(summary: list) -> list:
    index = {(s["model"], s["family"], s["image_id"], s["question_id"]): s for s in summary}
    out = []
    for s3 in (s for s in summary if s["model"] == "3b"):
        s7 = index.get(("7b", s3["family"], s3["image_id"], s3["question_id"]))
        require(s7 is not None, f"No 7B partner for {s3['trajectory_key']}.")
        rec = {"image_id": s3["image_id"], "question_id": s3["question_id"], "family": s3["family"],
               "trajectory_key_3b": s3["trajectory_key"], "trajectory_key_7b": s7["trajectory_key"],
               "correctness_pattern_3b": s3["correctness_pattern"], "correctness_pattern_7b": s7["correctness_pattern"],
               "patterns_equal": s3["correctness_pattern"] == s7["correctness_pattern"]}
        for field in ("first_failure_stage", "first_c_to_w_severity", "has_recovery", "any_corrupted_stage_incorrect",
                      "clean_correct", "severe_correct"):
            rec[f"{field}_3b"], rec[f"{field}_7b"] = s3[field], s7[field]
        out.append(rec)
    require(len(out) == 80, f"Cross-model comparison has {len(out)} units, expected 80.")
    require(len({(r["image_id"], r["question_id"], r["family"]) for r in out}) == 80, "Cross-model pairs not unique.")
    require(len({r["trajectory_key_7b"] for r in out}) == 80, "A 7B trajectory is paired more than once.")
    return out


def both_or(a: bool, b: bool) -> str:
    return {(True, True): "both", (True, False): "3b_only", (False, True): "7b_only", (False, False): "neither"}[(a, b)]


OVERLAP_MEASURES = [
    ("correctness_pattern", ["same", "different"]),
    ("c_to_w_event_exists", ["both", "3b_only", "7b_only", "neither"]),
    ("first_c_to_w_severity_when_both", ["same", "different"]),
    ("recovery_exists", ["both", "3b_only", "7b_only", "neither"]),
    ("severe_exact_match_correct", ["both", "3b_only", "7b_only", "neither"]),
]


def overlap_counts(pairs: list) -> list:
    out = []
    for scope in SCOPES:
        sub = [p for p in pairs if scope == "all" or p["family"] == scope]
        values = {
            "correctness_pattern": ["same" if p["patterns_equal"] else "different" for p in sub],
            "c_to_w_event_exists": [both_or(p["first_c_to_w_severity_3b"] != "none", p["first_c_to_w_severity_7b"] != "none")
                                    for p in sub],
            "first_c_to_w_severity_when_both": [
                "same" if p["first_c_to_w_severity_3b"] == p["first_c_to_w_severity_7b"] else "different"
                for p in sub if p["first_c_to_w_severity_3b"] != "none" and p["first_c_to_w_severity_7b"] != "none"],
            "recovery_exists": [both_or(p["has_recovery_3b"], p["has_recovery_7b"]) for p in sub],
            "severe_exact_match_correct": [both_or(p["severe_correct_3b"], p["severe_correct_7b"]) for p in sub],
        }
        for measure, cats in OVERLAP_MEASURES:
            c = Counter(values[measure])
            n = len(values[measure])
            require(sum(c.values()) == n and set(c) <= set(cats), f"{measure} overlap does not reconcile.")
            if measure != "first_c_to_w_severity_when_both":
                require(n == len(sub), f"{measure} must cover every paired unit.")
            for cat in cats:
                out.append({"family": scope, "measure": measure, "category": cat, "count": c.get(cat, 0), "n": n})
    return out


def transition_registry(transitions: list, ctx: dict, summary: list, ttype: str) -> list:
    sidx = {s["trajectory_key"]: s for s in summary}
    out = []
    for t in transitions:
        if t["transition_type"] != ttype:
            continue
        st = ctx["stages"][t["trajectory_key"]]
        a, b = st[t["from_stage"]], st[t["to_stage"]]
        s = sidx[t["trajectory_key"]]
        first_field = "first_c_to_w_severity" if ttype == "C->W" else "first_recovery_stage"
        rec = {c: t[c] for c in ("transition_key", "model", "trajectory_key", "family", "image_id", "question_id",
                                 "from_stage", "to_stage", "transition_type")}
        rec.update({
            "source_condition_key_from": a["source_condition_key"], "source_condition_key_to": b["source_condition_key"],
            "question": a["question"], "ground_truth": a["ground_truth"],
            "generated_answer_from": a["generated_answer"], "generated_answer_to": b["generated_answer"],
            "normalized_prediction_from": a["normalized_prediction"], "normalized_prediction_to": b["normalized_prediction"],
            "tokens_from": t["tokens_from"], "tokens_to": t["tokens_to"],
            "length_bucket_from": t["length_bucket_from"], "length_bucket_to": t["length_bucket_to"],
            "length_bucket_changed": t["length_bucket_changed"], "is_5plus_to": t["tokens_to"] >= 5,
            "correctness_pattern": s["correctness_pattern"],
            "is_first_of_type_in_trajectory": s[first_field] == t["to_stage"],
        })
        require((a["is_correct"], b["is_correct"]) == ((True, False) if ttype == "C->W" else (False, True)),
                f"{t['transition_key']}: registry row is not {ttype}.")
        out.append(rec)
    return out


FORMAT_CONTEXT_COLUMNS = [
    "model", "family", "trajectory_key", "transition_key", "from_stage", "to_stage", "transition_type",
    "tokens_from", "tokens_to", "length_bucket_from", "length_bucket_to", "length_bucket_changed", "is_5plus_to",
    "normalized_prediction_from", "normalized_prediction_to", "ground_truth",
]


def failure_length_counts(failures: list, summary: list, ctx: dict) -> list:
    out = []
    for m in MODELS:
        for stage in ["all"] + CORRUPTED:
            sub = [f for f in failures if f["model"] == m and (stage == "all" or f["to_stage"] == stage)]
            c = Counter(f["length_bucket_to"] for f in sub)
            out.append({"model": m, "event": "c_to_w_destination", "stage": stage,
                        **{f"bucket_{b}": c.get(b, 0) for b in BUCKETS}, "total": len(sub)})
        for stage in ["all"] + STAGES:
            sub = [s for s in summary if s["model"] == m and s["first_failure_stage"] != "none"
                   and (stage == "all" or s["first_failure_stage"] == stage)]
            c = Counter(ctx["stages"][s["trajectory_key"]][s["first_failure_stage"]]["answer_length_bucket"] for s in sub)
            out.append({"model": m, "event": "first_failure_stage", "stage": stage,
                        **{f"bucket_{b}": c.get(b, 0) for b in BUCKETS}, "total": len(sub)})
    for r in out:
        require(sum(r[f"bucket_{b}"] for b in BUCKETS) == r["total"], "Length-bucket counts do not reconcile.")
    return out


def answer_change_counts(transitions: list) -> list:
    out = []
    for m in ["all"] + MODELS:
        for ty in TYPES:
            sub = [t for t in transitions if (m == "all" or t["model"] == m) and t["transition_type"] == ty]
            changed = sum(t["answer_changed"] for t in sub)
            out.append({"model": m, "transition_type": ty, "answer_unchanged": len(sub) - changed,
                        "answer_changed": changed, "total": len(sub)})
            # Mechanical identities under exact match with a fixed ground truth.
            if ty in ("C->W", "W->C"):
                require(changed == len(sub), f"{ty} without an answer change is impossible under exact match.")
            if ty == "C->C":
                require(changed == 0, "C->C with an answer change is impossible under exact match.")
    require(sum(r["total"] for r in out if r["model"] == "all") == 480, "Answer-change counts != 480.")
    return out


def pattern_disagreements(pairs: list, ctx: dict) -> list:
    out = []
    for p in pairs:
        if p["patterns_equal"]:
            continue
        rec = {c: p[c] for c in ("image_id", "question_id", "family", "trajectory_key_3b", "trajectory_key_7b",
                                 "correctness_pattern_3b", "correctness_pattern_7b",
                                 "first_failure_stage_3b", "first_failure_stage_7b",
                                 "first_c_to_w_severity_3b", "first_c_to_w_severity_7b")}
        s3, s7 = ctx["stages"][p["trajectory_key_3b"]], ctx["stages"][p["trajectory_key_7b"]]
        rec["ground_truth"] = s3["clean"]["ground_truth"]
        rec.update({f"source_condition_key_{x}": s3[x]["source_condition_key"] for x in STAGES})
        for x in STAGES:
            rec[f"{x}_normalized_prediction_3b"] = s3[x]["normalized_prediction"]
            rec[f"{x}_normalized_prediction_7b"] = s7[x]["normalized_prediction"]
        for x in STAGES:
            rec[f"{x}_tokens_3b"] = s3[x]["num_non_special_answer_tokens"]
            rec[f"{x}_tokens_7b"] = s7[x]["num_non_special_answer_tokens"]
        out.append(rec)
    return out


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------

def cell(value) -> str:
    if value is None:
        return ""
    return str(value)


def render_csv(rows: list, columns: list = None) -> bytes:
    columns = columns or list(rows[0])
    for col in columns:
        require(not any(term in col.lower() for term in FORBIDDEN_COLUMN_TERMS), f"Forbidden column {col}.")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        require(set(row) >= set(columns), "Row is missing columns.")
        writer.writerow([cell(row[c]) for c in columns])
    return buffer.getvalue().encode("utf-8")


# --------------------------------------------------------------------------
# Figures (event structure only)
# --------------------------------------------------------------------------

def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#b5b4ae", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False,
    })


def png_bytes(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buffer.getvalue()


def model_legend(fig, y: float) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m], label=MODEL_LABELS[m]) for m in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, y))


def grouped_bars(ax, categories: list, values: dict, horizontal: bool = False) -> None:
    width = 0.38
    for i, m in enumerate(MODELS):
        pos = [k + (i - 0.5) * (width + 0.02) for k in range(len(categories))]
        if horizontal:
            ax.barh(pos, values[m], height=width, color=MODEL_COLORS[m])
        else:
            ax.bar(pos, values[m], width=width, color=MODEL_COLORS[m])
    if horizontal:
        ax.set_yticks(range(len(categories)), categories)
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.set_xticks(range(len(categories)), categories)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def panels_by_scope(title: str, ylabel: str, categories: list, table: list, fields: list = None) -> bytes:
    fields = fields or categories
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.9), sharey=True)
    for ax, scope in zip(axes, SCOPES):
        rows = {r["model"]: r for r in table if r["family"] == scope}
        grouped_bars(ax, categories, {m: [rows[m][f] for f in fields] for m in MODELS})
        ax.set_title("all families (80 per model)" if scope == "all" else f"{scope} (20 per model)")
        ax.tick_params(axis="x", labelsize=8, labelrotation=40)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, y=0.99)
    model_legend(fig, 0.905)
    fig.subplots_adjust(top=0.72, wspace=0.12)
    return png_bytes(fig)


def figures(patterns, first_failure, first_cw, trans, recovery, overlap, lengths) -> dict:
    style()
    out = {}
    observed = [p for p in ALL_PATTERNS if any(r["correctness_pattern"] == p for r in patterns if r["family"] == "all")]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(observed) + 1.6))
    counts = {m: [next((r["count"] for r in patterns if r["model"] == m and r["family"] == "all"
                        and r["correctness_pattern"] == p), 0) for p in observed] for m in MODELS}
    grouped_bars(ax, ["-".join(p) for p in observed], counts, horizontal=True)
    ax.set_xlabel("Trajectories (80 per model; clean baseline shared by 4 family trajectories)")
    ax.set_ylabel("clean-mild-medium-severe (C = exact-match correct)")
    fig.suptitle("Observed exact-match correctness patterns per model, all families", y=1.0)
    model_legend(fig, 0.965)
    fig.subplots_adjust(top=0.86)
    out["figures/fig01_correctness_pattern_counts.png"] = png_bytes(fig)

    out["figures/fig02_first_failure_stage_counts.png"] = panels_by_scope(
        "First exact-match failure stage per trajectory ('clean' = already incorrect before corruption)",
        "Trajectories", ["clean", "mild", "medium", "severe", "none"], first_failure)
    out["figures/fig03_first_c_to_w_severity_counts.png"] = panels_by_scope(
        "Earliest corrupted stage reached by a C->W transition per trajectory",
        "Trajectories", ["mild", "medium", "severe", "none"], first_cw)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, pair in zip(axes, PAIRS):
        rows = {r["model"]: r for r in trans if r["family"] == "all" and r["adjacent_pair"] == pair}
        grouped_bars(ax, TYPES, {m: [rows[m][ty] for ty in TYPES] for m in MODELS})
        ax.set_title(f"{pair} (80 per model)")
    axes[0].set_ylabel("Transitions")
    fig.suptitle("Adjacent exact-match correctness transitions by stage pair", y=0.99)
    model_legend(fig, 0.905)
    fig.subplots_adjust(top=0.72, wspace=0.12)
    out["figures/fig04_transition_type_counts.png"] = png_bytes(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    rec = {m: [next(r for r in recovery if r["model"] == m and r["family"] == f)["with_any_w_to_c"] for f in FAMILIES]
           for m in MODELS}
    grouped_bars(axes[0], FAMILIES, rec)
    axes[0].set_title("Trajectories with any W->C (20 per model and family)")
    axes[0].set_ylabel("Trajectories")
    first = {m: [next(r for r in recovery if r["model"] == m and r["family"] == "all")[f"first_recovery_{s}"]
                 for s in CORRUPTED] for m in MODELS}
    grouped_bars(axes[1], CORRUPTED, first)
    axes[1].set_title("Stage of the first W->C, all families")
    fig.suptitle("Exact-match recovery (W->C) events", y=0.99)
    model_legend(fig, 0.905)
    fig.subplots_adjust(top=0.72, wspace=0.2)
    out["figures/fig05_recovery_counts.png"] = png_bytes(fig)

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.4))
    titles = {"correctness_pattern": "Same correctness pattern", "c_to_w_event_exists": "C->W event exists",
              "first_c_to_w_severity_when_both": "Same first C->W severity",
              "recovery_exists": "W->C recovery exists", "severe_exact_match_correct": "Severe stage correct"}
    for ax, (measure, cats) in zip(axes, OVERLAP_MEASURES):
        vals = [next(r["count"] for r in overlap if r["family"] == "all" and r["measure"] == measure
                     and r["category"] == c) for c in cats]
        n = next(r["n"] for r in overlap if r["family"] == "all" and r["measure"] == measure)
        ax.bar(range(len(cats)), vals, width=0.6, color=NEUTRAL)
        for x, v in enumerate(vals):
            ax.text(x, v, str(v), ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xticks(range(len(cats)), [c.replace("_", "\n") for c in cats], fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(f"{titles[measure]}\n(n={n})", fontsize=9)
    axes[0].set_ylabel("Paired 3B/7B trajectory units")
    fig.suptitle("Event overlap between 3B and 7B for the same sample and family (80 paired units; "
                 "severity panel: units where both have a C->W)", y=1.06)
    fig.subplots_adjust(wspace=0.35)
    out["figures/fig06_cross_model_event_overlap.png"] = png_bytes(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, event, title in ((axes[0], "c_to_w_destination", "Destination of every C->W transition"),
                             (axes[1], "first_failure_stage", "Stage of the first exact-match failure")):
        rows = {r["model"]: r for r in lengths if r["event"] == event and r["stage"] == "all"}
        grouped_bars(ax, BUCKETS, {m: [rows[m][f"bucket_{b}"] for b in BUCKETS] for m in MODELS})
        ax.set_title(title)
        ax.set_xlabel("Answer length at that stage (non-special tokens)")
    axes[0].set_ylabel("Events")
    fig.suptitle("Answer-length context of exact-match failure events (5+ = 5+ token exact-match failure)", y=0.99)
    model_legend(fig, 0.905)
    fig.subplots_adjust(top=0.72, wspace=0.1)
    out["figures/fig07_failure_answer_length_buckets.png"] = png_bytes(fig)
    return out


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def md_table(header: list, body: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in row) + " |" for row in body]


def render_summary(digests, patterns, first_failure, first_cw, presence, trans, recovery, unique_clean,
                   clean_registry, pairs, overlap, failures, recoveries, lengths, changes, disagreements,
                   outputs) -> bytes:
    def get(table, **kw):
        return next(r for r in table if all(r[k] == v for k, v in kw.items()))

    L = [
        "# Phase 2B: exact-match failure and recovery events, 3B <-> 7B",
        "",
        "Generated by `scripts/analyze_3b_7b_failure_events.py` from the committed Phase-2A tables",
        "(`results/3b_7b_comparison/trajectories/`), verified against the SHA-256 values recorded in",
        "`TRAJECTORY_VALIDATION.md`:",
        "",
    ]
    L += [f"- `{name}`: `{digest}`" for name, digest in digests.items()]
    L += [
        "",
        "**Scope.** Correctness-event structure only. \"Failure\" and \"recovery\" always mean an",
        "exact-match failure (C->W) or exact-match recovery (W->C) under the frozen protocol",
        "(lowercase, strip, delete `string.punctuation`, collapse whitespace, exact equality). No",
        "uncertainty metric is read. No warning, threshold, AUROC, precision/recall, false-alarm,",
        "lead-time, risk-coverage or EWMA/CUSUM quantity is computed, and no model or family is ranked.",
        "",
        "**Units.** 160 model-specific trajectories (80 per model, 20 per model and family), 480",
        "adjacent transitions, 80 paired 3B/7B units (sample x family). Totals across families reuse",
        "the same clean baseline for four trajectories: they count trajectories, not independent clean",
        "observations. Patterns are written clean-mild-medium-severe (C = exact-match correct).",
        "",
        "## FACT - correctness patterns (trajectories)",
        "",
    ]
    observed = [p for p in ALL_PATTERNS if any(r["correctness_pattern"] == p for r in patterns)]
    body = []
    for p in observed:
        row = ["-".join(p)]
        for m in MODELS:
            for scope in SCOPES:
                row.append(next((r["count"] for r in patterns if r["model"] == m and r["family"] == scope
                                 and r["correctness_pattern"] == p), 0))
        body.append(row)
    L += md_table(["pattern"] + [f"{m} {s}" for m in MODELS for s in SCOPES], body)
    L += ["", "Totals: 80 per model (`all`), 20 per model and family.", "",
          "## FACT - first exact-match failure stage (`first_failure_stage`)", "",
          "`clean` = the sample was already exact-match incorrect before corruption; it is not a",
          "corruption-caused failure.", ""]
    L += md_table(["model", "family", "clean", "mild", "medium", "severe", "none", "total"],
                  [[r["model"], r["family"], r["clean"], r["mild"], r["medium"], r["severe"], r["none"], r["total"]]
                   for r in first_failure])
    L += ["", "## FACT - earliest corrupted C->W transition (`first_c_to_w_severity`)", "",
          "Differs from `first_failure_stage` when the clean stage is incorrect: W-C-C-W counts as",
          "`first_failure_stage = clean` and `first_c_to_w_severity = severe`.", ""]
    L += md_table(["model", "family", "mild", "medium", "severe", "none", "total"],
                  [[r["model"], r["family"], r["mild"], r["medium"], r["severe"], r["none"], r["total"]] for r in first_cw])
    L += ["", "## FACT - corrupted-stage exact-match failure presence (`any_corrupted_stage_incorrect`)", "",
          "Presence of at least one incorrect corrupted stage; this is not the same as a C->W",
          "transition (a trajectory that is incorrect from clean onward has no C->W).", ""]
    L += md_table(["model", "family", ">=1 incorrect corrupted stage", "all corrupted stages correct", "total"],
                  [[r["model"], r["family"], r["at_least_one_incorrect_corrupted_stage"],
                    r["all_corrupted_stages_correct"], r["total"]] for r in presence])
    L += ["", "## FACT - adjacent transitions", ""]
    body = []
    for m in MODELS:
        for scope in SCOPES:
            r = get(trans, model=m, family=scope, adjacent_pair="all")
            body.append([m, scope, "all pairs"] + [r[t] for t in TYPES] + [r["total"]])
        for pair in PAIRS:
            r = get(trans, model=m, family="all", adjacent_pair=pair)
            body.append([m, "all", pair] + [r[t] for t in TYPES] + [r["total"]])
    L += md_table(["model", "family", "pair"] + TYPES + ["total"], body)
    g = get(trans, model="all", family="all", adjacent_pair="all")
    L += ["", f"All transitions: " + ", ".join(f"{t} {g[t]}" for t in TYPES) + f"; total {g['total']}.",
          "Model x family x pair counts: `correctness_transition_counts.csv`.", "",
          "## FACT - recovery (W->C)", ""]
    L += md_table(["model", "family", "with any W->C", "first at mild", "first at medium", "first at severe",
                   "exactly one", "two or more"],
                  [[r["model"], r["family"], r["with_any_w_to_c"], r["first_recovery_mild"], r["first_recovery_medium"],
                    r["first_recovery_severe"], r["exactly_one_w_to_c"], r["two_or_more_w_to_c"]] for r in recovery])
    L += ["", f"Recovery trajectories: `recovery_registry.csv` ({sum(r['with_any_w_to_c'] for r in recovery if r['family'] == 'all')} rows);",
          f"all W->C transitions: `recovery_transition_registry.csv` ({len(recoveries)} rows).", "",
          "## FACT - clean exact-match errors", ""]
    for m in MODELS:
        samples = unique_clean[m]
        L.append(f"- {MODEL_LABELS[m]}: {len(samples)} unique clean samples exact-match incorrect "
                 f"({', '.join(f'{i}/{q}' for i, q in samples)}), appearing in {4 * len(samples)} trajectories "
                 f"(each clean sample starts all four family trajectories).")
    L += [f"- Registry: `clean_incorrect_registry.csv` ({len(clean_registry)} trajectory rows).", "",
          "## FACT - cross-model event overlap (80 paired units)", ""]
    body = []
    for measure, cats in OVERLAP_MEASURES:
        for c in cats:
            body.append([measure, c] + [get(overlap, family=s, measure=measure, category=c)["count"] for s in SCOPES])
        body.append([measure, "n"] + [get(overlap, family=s, measure=measure, category=cats[0])["n"] for s in SCOPES])
    L += md_table(["measure", "category"] + SCOPES, body)
    L += ["", f"Per-unit comparison: `cross_model_event_comparison.csv`; pattern disagreements with",
          f"predictions per stage: `cross_model_pattern_disagreements.csv` ({len(disagreements)} rows).", "",
          "## FACT - answer-length context of exact-match failure events", "",
          "Answer length is recorded as context; labels are unchanged. A failure whose destination answer",
          "has 5+ tokens is a \"5+ token exact-match failure\".", ""]
    body = []
    for m in MODELS:
        for event in ("c_to_w_destination", "first_failure_stage"):
            for r in (x for x in lengths if x["model"] == m and x["event"] == event):
                body.append([m, event, r["stage"], r["bucket_1"], r["bucket_2-4"], r["bucket_5+"], r["total"]])
    L += md_table(["model", "event", "stage", "1 token", "2-4 tokens", "5+ tokens", "total"], body)
    L += ["", f"All C->W transitions with context: `failure_transition_format_context.csv` and",
          f"`failure_transition_registry.csv` ({len(failures)} rows).", "",
          "## FACT - answer change by transition type", ""]
    L += md_table(["model", "transition", "normalized answer unchanged", "changed", "total"],
                  [[r["model"], r["transition_type"], r["answer_unchanged"], r["answer_changed"], r["total"]]
                   for r in changes])
    L += ["", "Under exact match with a fixed ground truth these identities are mechanical: every C->W and",
          "W->C changes the normalized answer and no C->C does. Only W->W is informative (an incorrect",
          "answer that stays the same or changes to a different incorrect answer).", ""]

    # Observations from fixed templates.
    L += ["## OBSERVATION - descriptive event patterns", ""]
    for m in MODELS:
        a = get(first_failure, model=m, family="all")
        L.append(f"- {MODEL_LABELS[m]}: {a['none']} of 80 trajectories stay exact-match correct at every stage; "
                 f"{a['clean']} start incorrect at clean; {a['mild'] + a['medium'] + a['severe']} first fail at a "
                 f"corrupted stage.")
    for m in MODELS:
        rc = get(recovery, model=m, family="all")
        L.append(f"- {MODEL_LABELS[m]}: {rc['with_any_w_to_c']} of 80 trajectories contain a W->C recovery, so "
                 f"exact-match correctness is not monotonic across severity in these trajectories.")
    for m in MODELS:
        r = get(lengths, model=m, event="c_to_w_destination", stage="all")
        L.append(f"- {MODEL_LABELS[m]}: {r['bucket_5+']} of {r['total']} C->W transitions end in a 5+ token "
                 f"exact-match failure ({r['bucket_1']} end in a 1-token answer, {r['bucket_2-4']} in 2-4 tokens).")
    for m in MODELS:
        r = get(lengths, model=m, event="first_failure_stage", stage="clean")
        if r["total"]:
            L.append(f"- {MODEL_LABELS[m]}: of the {r['total']} trajectories that are incorrect at clean, the clean "
                     f"answer has 5+ tokens in {r['bucket_5+']}.")
    pe = get(overlap, family="all", measure="correctness_pattern", category="same")["count"]
    cw = {c: get(overlap, family="all", measure="c_to_w_event_exists", category=c)["count"]
          for c in ("both", "3b_only", "7b_only", "neither")}
    L.append(f"- {pe} of 80 paired units have the same correctness pattern for both models. A C->W event occurs "
             f"in both models for {cw['both']} units, only 3B for {cw['3b_only']}, only 7B for {cw['7b_only']}, "
             f"neither for {cw['neither']}.")
    ww = {m: get(changes, model=m, transition_type="W->W") for m in MODELS}
    L.append("- W->W transitions with a changed normalized answer: " +
             "; ".join(f"{MODEL_LABELS[m]} {ww[m]['answer_changed']} of {ww[m]['total']}" for m in MODELS) + ".")
    L += [
        "",
        "## IMPORTANT LIMITATIONS",
        "",
        "- Exact-match correctness: any normalized string difference from the ground truth counts as",
        "  incorrect. No semantic, substring, synonym or judge-based scoring was applied.",
        "- 7B long answers: 7B often answers with phrases or sentences; every 7B answer with 5+ tokens is",
        "  exact-match incorrect (Checkpoint 11). Many 7B failure events therefore coincide with a change",
        "  of answer length. Answer length is context only; no label was changed.",
        "- Clean baseline reuse: the same clean answer starts all four family trajectories of a",
        "  model/sample, so clean-stage events are counted four times in cross-family totals.",
        "- Non-monotonic correctness: recoveries (W->C) show that exact-match correctness does not",
        "  always decrease with severity; `first_failure_stage` and `first_c_to_w_severity` are never",
        "  reset by a later recovery.",
        "- Small samples: 20 image-question pairs; each model/family cell has 20 trajectories.",
        "",
        "## NOT YET TESTED",
        "",
        "- Whether any uncertainty metric, or its change, precedes or predicts a later exact-match failure.",
        "- Warning performance, false alarms, thresholds, lead time, calibration, risk coverage.",
        "- Statistical significance of any difference in event counts.",
        "",
        "## Validation",
        "",
        "- Inputs tracked, unmodified at HEAD and equal to the recorded SHA-256 values; 160 summary rows,",
        "  480 transitions, 640 stage rows; 80 trajectories per model, 20 per model and family.",
        "- Event fields re-derived from the stage correctness and transitions (0 mismatches); frozen",
        "  exact-match correctness and answer-length buckets reproduced for all 640 stage rows.",
        "- Pattern, first-failure, first-C->W, presence and recovery counts reconcile to 160 (80 per",
        "  model, family counts sum to model totals); transition counts reconcile to 480 (240 per model).",
        "- Cross-model comparison: exactly 80 one-to-one pairs. Every recovery-registry row has >= 1 W->C;",
        "  every failure-registry row is a C->W; no clean-initial error is counted as a C->W event.",
        "- No uncertainty, warning or risk column is produced.",
        "- `python scripts/analyze_3b_7b_failure_events.py --check` regenerates every output byte-identically.",
        "",
        "## Outputs",
        "",
    ]
    L += [f"- `{name}`" for name in sorted(outputs)]
    L.append("")
    text = "\n".join(L)
    for word in FORBIDDEN_WORDS:
        require(not re.search(r"\b" + re.escape(word), text.lower()), f"Summary wording guard: {word!r}.")
    return text.encode("utf-8")


def main() -> None:
    args = parse_args()
    require(Path.cwd().samefile(REPO_ROOT), f"Run from the repository root ({REPO_ROOT}).")
    long_rows, summary, transitions, digests = load_inputs()
    ctx = validate_inputs(long_rows, summary, transitions)

    patterns = pattern_counts(summary)
    first_failure = categorical_counts(summary, "first_failure_stage", ["clean", "mild", "medium", "severe", "none"])
    first_cw = categorical_counts(summary, "first_c_to_w_severity", ["mild", "medium", "severe", "none"])
    presence = presence_counts(summary)
    trans = transition_counts(transitions)
    recovery = recovery_counts(summary)
    rec_registry = recovery_registry(summary, ctx)
    clean_registry, unique_clean = clean_incorrect_registry(summary, ctx)
    pairs = cross_model(summary)
    overlap = overlap_counts(pairs)
    failures = transition_registry(transitions, ctx, summary, "C->W")
    recoveries = transition_registry(transitions, ctx, summary, "W->C")
    lengths = failure_length_counts(failures, summary, ctx)
    changes = answer_change_counts(transitions)
    disagreements = pattern_disagreements(pairs, ctx)
    require(len(failures) == get_total(trans, "C->W") and len(recoveries) == get_total(trans, "W->C"),
            "Registries do not match transition counts.")
    require(sum(r["number_of_C_to_W_transitions"] for r in summary) == len(failures), "C->W registry size.")

    outputs = {
        "correctness_pattern_counts.csv": render_csv(patterns),
        "first_failure_stage_counts.csv": render_csv(first_failure),
        "first_c_to_w_counts.csv": render_csv(first_cw),
        "corrupted_stage_failure_presence.csv": render_csv(presence),
        "correctness_transition_counts.csv": render_csv(trans),
        "recovery_counts.csv": render_csv(recovery),
        "recovery_registry.csv": render_csv(rec_registry),
        "clean_incorrect_registry.csv": render_csv(clean_registry),
        "cross_model_event_comparison.csv": render_csv(pairs),
        "cross_model_event_overlap.csv": render_csv(overlap),
        "cross_model_pattern_disagreements.csv": render_csv(disagreements),
        "failure_transition_registry.csv": render_csv(failures),
        "failure_transition_format_context.csv": render_csv(failures, FORMAT_CONTEXT_COLUMNS),
        "recovery_transition_registry.csv": render_csv(recoveries),
        "failure_answer_length_counts.csv": render_csv(lengths),
        "answer_change_by_transition.csv": render_csv(changes),
    }
    outputs.update(figures(patterns, first_failure, first_cw, trans, recovery, overlap, lengths))
    outputs["PHASE2B_EVENT_SUMMARY.md"] = render_summary(
        digests, patterns, first_failure, first_cw, presence, trans, recovery, unique_clean, clean_registry,
        pairs, overlap, failures, recoveries, lengths, changes, disagreements, list(outputs) + ["PHASE2B_EVENT_SUMMARY.md"])

    out_dir = REPO_ROOT / OUTPUT_DIR
    if args.check:
        existing = {p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()}
        require(existing == set(outputs), f"Output file set differs: {sorted(existing ^ set(outputs))}.")
        for name, data in outputs.items():
            on_disk = (out_dir / name).read_bytes()
            if not name.endswith(".png"):
                on_disk = on_disk.replace(b"\r\n", b"\n")
            require(on_disk == data, f"{OUTPUT_DIR / name} differs from a fresh run.")
        print(f"CHECK OK: {len(outputs)} outputs equal a fresh run.")
    else:
        for name, data in outputs.items():
            path = out_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"Wrote {len(outputs)} files to {OUTPUT_DIR.as_posix()}/")


def get_total(trans: list, ttype: str) -> int:
    return next(r[ttype] for r in trans if (r["model"], r["family"], r["adjacent_pair"]) == ("all", "all", "all"))


if __name__ == "__main__":
    try:
        main()
    except EventError as exc:
        print(f"EVENT ANALYSIS FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
