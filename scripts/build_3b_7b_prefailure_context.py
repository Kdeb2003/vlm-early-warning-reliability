"""Phase 2C: build the 3B <-> 7B pre-failure and warning-opportunity datasets.

Reads only the committed Phase-2A trajectory layer
    results/3b_7b_comparison/trajectories/{trajectory_long, trajectory_summary,
        correctness_transitions, metric_transition_deltas}.csv
(tracked, unmodified, SHA-256 as recorded in TRAJECTORY_VALIDATION.md) and
writes results/3b_7b_comparison/phase2c_prefailure/:

    prefailure_events.csv            one row per exact-match C->W event (36)
    prefailure_stages.csv            each correct stage of the contiguous correct
                                     run immediately before a C->W (72)
    one_step_opportunities.csv       correct FROM stage -> next stage (C->C / C->W);
                                     primary later target (360)
    future_failure_opportunities.csv correct clean/mild/medium stage -> any later
                                     C->W; secondary later target (360)
    PHASE2C_VALIDATION.md

Dataset construction only: no AUROC, AUPRC, threshold, precision, recall,
specificity, false-alarm, missed-warning, risk-coverage, lead-time performance,
EWMA or CUSUM quantity is computed.

Opportunity tables use explicit column roles:
    pred_    current-stage uncertainty only (raw, delta from own clean,
             delta from own previous stage; null at clean, never imputed)
    ctx_     current-stage metadata (identity, stage, current answer length)
    target_  label
    event_   future outcome metadata
Predictor and context values are computed from the trajectory prefix up to
the current stage only; validation replaces every later stage with garbage and
requires identical pred_/ctx_ values. Metrics keep their literal sign and are
never standardized across models. Exact-match correctness defines the eligible
population and the labels; it is never a predictor.

Run from the repository root:
    python scripts/build_3b_7b_prefailure_context.py [--check]
"""

import argparse
import copy
import csv
import hashlib
import io
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAJ_DIR = Path("results/3b_7b_comparison/trajectories")
INPUTS = ["trajectory_long.csv", "trajectory_summary.csv", "correctness_transitions.csv",
          "metric_transition_deltas.csv"]
TRAJ_REPORT = TRAJ_DIR / "TRAJECTORY_VALIDATION.md"
PHASE2B_FAILURES = Path("results/3b_7b_comparison/phase2b_events/failure_transition_registry.csv")
OUTPUT_DIR = Path("results/3b_7b_comparison/phase2c_prefailure")

MODELS = ["3b", "7b"]
STAGES = ["clean", "mild", "medium", "severe"]
METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]
EXPECTED = {
    "events": {"3b": 17, "7b": 19},
    "baseline_only": {"3b": 2, "7b": 4},
    "degraded_prefailure_available": {"3b": 15, "7b": 15},
    "prefailure_stages": {"3b": 36, "7b": 36},
    "one_step": {"3b": (198, 17, 181), "7b": (162, 19, 143)},
    "future": {"3b": (198, 36, 162), "7b": (162, 36, 126)},
    "failure_5plus": {"3b": 0, "7b": 15},
}
RECOVERED_RUNS = {"WCWW": ("mild",), "WCWC": ("mild",), "WCCW": ("mild", "medium")}
FORBIDDEN_COLUMN_TERMS = ["auroc", "auprc", "precision", "recall", "specificity", "threshold", "alarm",
                          "missed", "risk", "coverage", "performance", "ewma", "cusum", "score"]

PRED_COLUMNS = [f"pred_{m}{suffix}" for m in METRICS for suffix in ("", "_delta_from_clean", "_delta_from_previous")]
CTX_COMMON = [
    "ctx_model", "ctx_family", "ctx_trajectory_key", "ctx_image_id", "ctx_question_id", "ctx_sample_group_key",
    "ctx_current_stage", "ctx_current_severity_index", "ctx_is_clean_stage", "ctx_has_previous_stage",
    "ctx_num_non_special_answer_tokens", "ctx_answer_length_bucket",
]
ONE_STEP_COLUMNS = ["opportunity_key", *CTX_COMMON, *PRED_COLUMNS,
                    "target_next_stage_failure", "event_next_stage", "event_transition_type"]
FUTURE_COLUMNS = ["opportunity_key", *CTX_COMMON, "ctx_remaining_steps", *PRED_COLUMNS,
                  "target_future_c_to_w", "event_next_failure_stage", "event_lead_steps_to_failure"]
EVENT_COLUMNS = [
    "event_key", "model", "model_id", "model_revision", "trajectory_key", "image_id", "question_id",
    "sample_group_key", "family",
    "correctness_pattern", "clean_correct", "pre_failure_stage", "pre_failure_severity_index", "failure_stage",
    "failure_severity_index", "first_c_to_w_severity", "is_first_c_to_w_in_trajectory", "opportunity_type",
    "pre_failure_correct_run", "pre_failure_run_length",
    "pre_failure_normalized_prediction", "failure_normalized_prediction",
    "pre_failure_num_non_special_answer_tokens", "failure_num_non_special_answer_tokens",
    "pre_failure_answer_length_bucket", "failure_answer_length_bucket", "failure_is_5plus_tokens",
    *[f"{p}{m}{s}" for m in METRICS for p, s in (("pre_", ""), ("pre_", "_delta_from_clean"),
                                                   ("pre_", "_delta_from_previous"), ("failure_", ""),
                                                   ("change_", "_pre_to_failure"))],
]
STAGE_COLUMNS = [
    "row_key", "event_key", "model", "trajectory_key", "image_id", "question_id", "sample_group_key", "family",
    "current_stage", "current_severity_index", "is_clean_stage", "is_corrupted_stage", "has_previous_stage",
    "clean_correct", "opportunity_type", "failure_stage", "failure_severity_index", "lead_steps_to_failure",
    "normalized_prediction", "num_non_special_answer_tokens", "answer_length_bucket",
    *[f"{m}{s}" for m in METRICS for s in ("", "_delta_from_clean", "_delta_from_previous")],
]
BOOL_COLUMNS = {"is_correct", "is_shared_clean_baseline", "is_5plus_tokens", "clean_correct", "mild_correct",
                "medium_correct", "severe_correct", "from_correct", "to_correct", "answer_changed",
                "length_bucket_changed", "is_5plus_to"}


class PrefailureError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PrefailureError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="Rebuild in memory and require the existing outputs to be identical; write nothing.")
    return parser.parse_args()


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    require(proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def committed_text(path: Path) -> str:
    require(bool(git("ls-files", "--", path.as_posix()).strip()), f"{path} is not tracked.")
    require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")
    return (REPO_ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def load_inputs() -> tuple:
    recorded = dict(re.findall(r"^\| `([a-z_]+\.csv)` \| \d+ \| `([0-9a-f]{64})` \|$",
                               committed_text(TRAJ_REPORT), flags=re.M))
    tables, digests = {}, {}
    for name in INPUTS:
        text = committed_text(TRAJ_DIR / name)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        require(recorded.get(name) == digest, f"{name} SHA-256 {digest} != recorded {recorded.get(name)}.")
        rows = list(csv.DictReader(io.StringIO(text)))  # every cell a str: IDs keep leading zeros
        for r in rows:
            for key in BOOL_COLUMNS & set(r):
                require(r[key] in ("True", "False"), f"{name}: {key} = {r[key]!r}.")
                r[key] = r[key] == "True"
        tables[name], digests[name] = rows, digest
    phase2b = list(csv.DictReader(io.StringIO(committed_text(PHASE2B_FAILURES))))
    return tables, digests, phase2b


def parse_float(value: str) -> float:
    number = float(value)
    require(math.isfinite(number), f"Non-finite metric {value!r}.")
    require(repr(number) == value, f"Metric {value!r} does not round-trip.")
    return number


def trajectories(long_rows: list) -> dict:
    """trajectory_key -> list of 4 typed stage dicts in clean..severe order."""
    out = {}
    for r in long_rows:
        require(r["image_id"].isdigit() and r["question_id"].isdigit(), "IDs must be digit strings.")
        stage = {
            "trajectory_key": r["trajectory_key"], "model": r["model"], "model_id": r["model_id"],
            "model_revision": r["model_revision"], "image_id": r["image_id"], "question_id": r["question_id"],
            "family": r["family"], "stage": r["stage"], "severity_index": int(r["severity_index"]),
            "is_correct": r["is_correct"], "normalized_prediction": r["normalized_prediction"],
            "tokens": int(r["num_non_special_answer_tokens"]), "bucket": r["answer_length_bucket"],
            "source": r,
        }
        for m in METRICS:
            stage[m] = parse_float(r[m])
        out.setdefault(r["trajectory_key"], []).append(stage)
    for key, stages in out.items():
        require([s["stage"] for s in stages] == STAGES, f"{key}: stages out of order.")
        require([s["severity_index"] for s in stages] == [0, 1, 2, 3], f"{key}: severity_index.")
    return out


# --------------------------------------------------------------------------
# Derivations
# --------------------------------------------------------------------------

def contiguous_correct_run(correct: list, failure_index: int) -> list:
    """Maximal run of correct stages immediately before failure_index (walk back)."""
    run = []
    i = failure_index - 1
    while i >= 0 and correct[i]:
        run.insert(0, STAGES[i])
        i -= 1
    return run


def run_from_pattern(pattern: str, failure_index: int) -> list:
    """Independent derivation: stages after the last W before the failure."""
    start = pattern.rfind("W", 0, failure_index) + 1
    return STAGES[start:failure_index]


def current_state(prefix: list) -> dict:
    """pred_/ctx_ values computed ONLY from the stages up to and including the current one."""
    cur, clean = prefix[-1], prefix[0]
    prev = prefix[-2] if len(prefix) > 1 else None
    values = {}
    for m in METRICS:
        values[f"pred_{m}"] = cur[m]
        values[f"pred_{m}_delta_from_clean"] = cur[m] - clean[m]
        values[f"pred_{m}_delta_from_previous"] = None if prev is None else cur[m] - prev[m]
    values.update({
        "ctx_model": cur["model"], "ctx_family": cur["family"], "ctx_trajectory_key": cur["trajectory_key"],
        "ctx_image_id": cur["image_id"], "ctx_question_id": cur["question_id"],
        "ctx_sample_group_key": f"{cur['image_id']}/{cur['question_id']}",
        "ctx_current_stage": cur["stage"], "ctx_current_severity_index": cur["severity_index"],
        "ctx_is_clean_stage": cur["stage"] == "clean", "ctx_has_previous_stage": prev is not None,
        "ctx_num_non_special_answer_tokens": cur["tokens"], "ctx_answer_length_bucket": cur["bucket"],
    })
    return values


def build(tables: dict, trajs: dict) -> dict:
    summary = {s["trajectory_key"]: s for s in tables["trajectory_summary.csv"]}
    transitions = tables["correctness_transitions.csv"]
    mdeltas = {(d["transition_key"], d["metric"]): d for d in tables["metric_transition_deltas.csv"]}

    events, stage_rows = [], []
    for t in transitions:
        if t["transition_type"] != "C->W":
            continue
        stages = trajs[t["trajectory_key"]]
        s = summary[t["trajectory_key"]]
        f = STAGES.index(t["to_stage"])
        pre, fail = stages[f - 1], stages[f]
        require(pre["stage"] == t["from_stage"], f"{t['transition_key']}: from_stage.")
        correct = [x["is_correct"] for x in stages]
        run = contiguous_correct_run(correct, f)
        corrupted_correct_before = [x for x in run if x != "clean"]
        if t["to_stage"] == "mild":
            opportunity = "baseline_only"
        else:
            require(bool(corrupted_correct_before), f"{t['transition_key']}: no corrupted-correct stage before failure.")
            opportunity = "degraded_prefailure_available"
        sample_group = f"{pre['image_id']}/{pre['question_id']}"
        event = {
            "event_key": t["transition_key"], "model": t["model"], "model_id": pre["model_id"],
            "model_revision": pre["model_revision"], "trajectory_key": t["trajectory_key"],
            "image_id": pre["image_id"], "question_id": pre["question_id"], "sample_group_key": sample_group,
            "family": pre["family"], "correctness_pattern": s["correctness_pattern"],
            "clean_correct": stages[0]["is_correct"], "pre_failure_stage": pre["stage"],
            "pre_failure_severity_index": pre["severity_index"], "failure_stage": fail["stage"],
            "failure_severity_index": fail["severity_index"], "first_c_to_w_severity": s["first_c_to_w_severity"],
            "is_first_c_to_w_in_trajectory": s["first_c_to_w_severity"] == fail["stage"],
            "opportunity_type": opportunity, "pre_failure_correct_run": "|".join(run),
            "pre_failure_run_length": len(run),
            "pre_failure_normalized_prediction": pre["normalized_prediction"],
            "failure_normalized_prediction": fail["normalized_prediction"],
            "pre_failure_num_non_special_answer_tokens": pre["tokens"],
            "failure_num_non_special_answer_tokens": fail["tokens"],
            "pre_failure_answer_length_bucket": pre["bucket"], "failure_answer_length_bucket": fail["bucket"],
            "failure_is_5plus_tokens": fail["tokens"] >= 5,
        }
        pre_state = current_state(stages[:f])
        for m in METRICS:
            event[f"pre_{m}"] = pre[m]
            event[f"pre_{m}_delta_from_clean"] = pre_state[f"pred_{m}_delta_from_clean"]
            event[f"pre_{m}_delta_from_previous"] = pre_state[f"pred_{m}_delta_from_previous"]
            event[f"failure_{m}"] = fail[m]
            event[f"change_{m}_pre_to_failure"] = parse_float(mdeltas[(t["transition_key"], m)]["delta"])
        events.append({c: event[c] for c in EVENT_COLUMNS})

        for stage_name in run:
            i = STAGES.index(stage_name)
            state = current_state(stages[:i + 1])
            cur = stages[i]
            row = {
                "row_key": f"{t['trajectory_key']}/{stage_name}", "event_key": t["transition_key"],
                "model": t["model"], "trajectory_key": t["trajectory_key"], "image_id": cur["image_id"],
                "question_id": cur["question_id"], "sample_group_key": sample_group, "family": cur["family"],
                "current_stage": stage_name, "current_severity_index": i, "is_clean_stage": i == 0,
                "is_corrupted_stage": i > 0, "has_previous_stage": i > 0, "clean_correct": stages[0]["is_correct"],
                "opportunity_type": opportunity, "failure_stage": fail["stage"], "failure_severity_index": f,
                "lead_steps_to_failure": f - i, "normalized_prediction": cur["normalized_prediction"],
                "num_non_special_answer_tokens": cur["tokens"], "answer_length_bucket": cur["bucket"],
            }
            for m in METRICS:
                row[m] = state[f"pred_{m}"]
                row[f"{m}_delta_from_clean"] = state[f"pred_{m}_delta_from_clean"]
                row[f"{m}_delta_from_previous"] = state[f"pred_{m}_delta_from_previous"]
            stage_rows.append({c: row[c] for c in STAGE_COLUMNS})

    one_step = []
    for t in transitions:
        if not t["from_correct"]:
            continue
        stages = trajs[t["trajectory_key"]]
        i = STAGES.index(t["from_stage"])
        row = {"opportunity_key": t["transition_key"], **current_state(stages[:i + 1]),
               "target_next_stage_failure": t["transition_type"] == "C->W",
               "event_next_stage": t["to_stage"], "event_transition_type": t["transition_type"]}
        one_step.append({c: row[c] for c in ONE_STEP_COLUMNS})

    future = []
    later_cw = {}
    for t in transitions:
        if t["transition_type"] == "C->W":
            later_cw.setdefault(t["trajectory_key"], []).append(STAGES.index(t["to_stage"]))
    for key, stages in trajs.items():
        for i in range(3):
            if not stages[i]["is_correct"]:
                continue
            after = sorted(j for j in later_cw.get(key, []) if j > i)
            row = {"opportunity_key": f"{key}/{STAGES[i]}", **current_state(stages[:i + 1]),
                   "ctx_remaining_steps": 3 - i, "target_future_c_to_w": bool(after),
                   "event_next_failure_stage": STAGES[after[0]] if after else "none",
                   "event_lead_steps_to_failure": (after[0] - i) if after else None}
            future.append({c: row[c] for c in FUTURE_COLUMNS})
    return {"events": events, "stages": stage_rows, "one_step": one_step, "future": future}


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def unit_tests() -> None:
    cases = {("CCWW", 2): ["clean", "mild"], ("CCCW", 3): ["clean", "mild", "medium"], ("CWWW", 1): ["clean"],
             ("WCWW", 2): ["mild"], ("WCWC", 2): ["mild"], ("WCCW", 3): ["mild", "medium"]}
    for (pattern, f), expected in cases.items():
        correct = [ch == "C" for ch in pattern]
        require(contiguous_correct_run(correct, f) == expected, f"contiguous run unit test {pattern}.")
        require(run_from_pattern(pattern, f) == expected, f"pattern-run unit test {pattern}.")


def validate(out: dict, tables: dict, trajs: dict, phase2b: list, stats: Counter) -> None:
    events, stage_rows, one_step, future = out["events"], out["stages"], out["one_step"], out["future"]
    transitions = tables["correctness_transitions.csv"]
    summary = {s["trajectory_key"]: s for s in tables["trajectory_summary.csv"]}
    cw_keys = [t["transition_key"] for t in transitions if t["transition_type"] == "C->W"]

    # Events
    require(len(cw_keys) == 36 and len(events) == 36, f"{len(events)} events; expected 36.")
    require([e["event_key"] for e in events] == cw_keys and len(set(cw_keys)) == 36, "Each C->W exactly once.")
    for m in MODELS:
        me = [e for e in events if e["model"] == m]
        require(len(me) == EXPECTED["events"][m], f"{m}: event count.")
        for kind in ("baseline_only", "degraded_prefailure_available"):
            require(sum(e["opportunity_type"] == kind for e in me) == EXPECTED[kind][m], f"{m}: {kind} count.")
        require(sum(e["failure_is_5plus_tokens"] for e in me) == EXPECTED["failure_5plus"][m], f"{m}: 5+ failures.")
    for e in events:
        stages = trajs[e["trajectory_key"]]
        pattern = "".join("C" if s["is_correct"] else "W" for s in stages)
        f = e["failure_severity_index"]
        require(e["correctness_pattern"] == pattern and pattern[f - 1:f + 1] == "CW", f"{e['event_key']}: not a C->W.")
        run = run_from_pattern(pattern, f)
        require(e["pre_failure_correct_run"] == "|".join(run) and e["pre_failure_run_length"] == len(run),
                f"{e['event_key']}: contiguous run not reproduced.")
        require(e["opportunity_type"] == ("baseline_only" if f == 1 else "degraded_prefailure_available"),
                f"{e['event_key']}: opportunity type.")
        if pattern in RECOVERED_RUNS:
            require(tuple(run) == RECOVERED_RUNS[pattern], f"{e['event_key']}: recovered run {run}.")
            stats[f"recovered_{pattern}"] += 1
        require("clean" not in run or pattern[0] == "C", f"{e['event_key']}: incorrect clean in run.")
        require(e["is_first_c_to_w_in_trajectory"] and e["first_c_to_w_severity"] == e["failure_stage"],
                f"{e['event_key']}: first C->W flag.")
        pre, fail = stages[f - 1], stages[f]
        require(e["failure_is_5plus_tokens"] == (fail["tokens"] >= 5), "failure 5+ flag.")
        for m in METRICS:
            require(e[f"pre_{m}"] == pre[m] and e[f"failure_{m}"] == fail[m], f"{e['event_key']}: {m} values.")
            require(e[f"change_{m}_pre_to_failure"] == fail[m] - pre[m], f"{e['event_key']}: change {m} not literal.")
    for kind in ("WCWW", "WCWC", "WCCW"):
        require(stats[f"recovered_{kind}"] > 0, f"Recovered pattern {kind} not exercised by the data.")
    # Phase-2B registry cross-check
    require(sorted(r["transition_key"] for r in phase2b) == sorted(cw_keys), "Phase-2B failure registry keys differ.")
    p2b = {r["transition_key"]: r for r in phase2b}
    for e in events:
        r = p2b[e["event_key"]]
        require(int(r["tokens_to"]) == e["failure_num_non_special_answer_tokens"]
                and (r["is_5plus_to"] == "True") == e["failure_is_5plus_tokens"]
                and r["normalized_prediction_to"] == e["failure_normalized_prediction"], "Phase-2B event context differs.")

    # Pre-failure stages
    require(len(stage_rows) == 72, f"{len(stage_rows)} pre-failure stage rows; expected 72.")
    for m in MODELS:
        require(sum(r["model"] == m for r in stage_rows) == EXPECTED["prefailure_stages"][m], f"{m}: stage rows.")
    require(len({r["row_key"] for r in stage_rows}) == 72, "Duplicate pre-failure stage keys.")
    expected_keys = sorted(f"{e['trajectory_key']}/{s}" for e in events for s in e["pre_failure_correct_run"].split("|"))
    require(sorted(r["row_key"] for r in stage_rows) == expected_keys, "Pre-failure rows differ from the runs.")
    for r in stage_rows:
        cur = trajs[r["trajectory_key"]][r["current_severity_index"]]
        require(cur["is_correct"], f"{r['row_key']}: pre-failure stage is not correct.")
        require(r["lead_steps_to_failure"] == r["failure_severity_index"] - r["current_severity_index"] >= 1,
                f"{r['row_key']}: lead_steps_to_failure.")
        for col in r:
            require(not col.startswith("failure_") or col in ("failure_stage", "failure_severity_index"),
                    f"Failure-stage field {col} in prefailure_stages.")

    # One-step
    require({r["event_transition_type"] for r in one_step} == {"C->C", "C->W"}, "One-step types.")
    for m in MODELS:
        rows = [r for r in one_step if r["ctx_model"] == m]
        pos = sum(r["target_next_stage_failure"] for r in rows)
        require((len(rows), pos, len(rows) - pos) == EXPECTED["one_step"][m], f"{m}: one-step counts.")
    for r in one_step:
        require(r["target_next_stage_failure"] == (r["event_transition_type"] == "C->W"), "one-step target.")
        require(trajs[r["ctx_trajectory_key"]][r["ctx_current_severity_index"]]["is_correct"], "one-step FROM not correct.")
    lead1 = sorted(f"{r['trajectory_key']}/{r['current_stage']}" for r in stage_rows if r["lead_steps_to_failure"] == 1)
    pos1 = sorted(r["opportunity_key"].rsplit("->", 1)[0].rsplit("/", 1)[0] + "/" +
                  r["ctx_current_stage"] for r in one_step if r["target_next_stage_failure"])
    require(pos1 == lead1, "One-step positives differ from the lead-1 pre-failure rows.")

    # Future
    for m in MODELS:
        rows = [r for r in future if r["ctx_model"] == m]
        pos = sum(r["target_future_c_to_w"] for r in rows)
        require((len(rows), pos, len(rows) - pos) == EXPECTED["future"][m], f"{m}: future counts.")
    for r in future:
        stages = trajs[r["ctx_trajectory_key"]]
        i = r["ctx_current_severity_index"]
        pattern = "".join("C" if s["is_correct"] else "W" for s in stages)
        require(i <= 2 and pattern[i] == "C", "future row not a correct clean/mild/medium stage.")
        later = [j for j in range(i + 1, 4) if pattern[j - 1:j + 1] == "CW"]
        require(r["target_future_c_to_w"] == bool(later), "future label not derived from later C->W.")
        require(r["event_next_failure_stage"] == (STAGES[later[0]] if later else "none")
                and r["event_lead_steps_to_failure"] == ((later[0] - i) if later else None), "future event metadata.")
        require(r["ctx_remaining_steps"] == 3 - i, "ctx_remaining_steps.")
    require(sorted(r["opportunity_key"] for r in future if r["target_future_c_to_w"]) == sorted(r["row_key"] for r in stage_rows),
            "Future positives differ from the pre-failure stage rows.")

    # Predictor/context integrity and leakage
    for table, columns in ((one_step, ONE_STEP_COLUMNS), (future, FUTURE_COLUMNS)):
        for col in columns:
            require(col == "opportunity_key" or col.split("_", 1)[0] in ("pred", "ctx", "target", "event"),
                    f"Column {col} has no role prefix.")
        require([c for c in columns if c.startswith("pred_")] == PRED_COLUMNS, "pred_ columns are not the whitelist.")
        require(not any(("correct" in c or "pattern" in c or "failure" in c or "lead" in c)
                        for c in columns if c.startswith(("pred_", "ctx_"))), "Label information in pred_/ctx_.")
        for r in table:
            stages = trajs[r["ctx_trajectory_key"]]
            i = r["ctx_current_severity_index"]
            src = stages[i]["source"]
            for m in METRICS:
                require(math.isfinite(r[f"pred_{m}"]) and math.isfinite(r[f"pred_{m}_delta_from_clean"]), "non-finite pred.")
                require(r[f"pred_{m}"] == stages[i][m], "pred raw differs from source (sign flip?).")
                require(r[f"pred_{m}_delta_from_clean"] == parse_float(src[f"delta_{m}_from_clean"]),
                        "pred delta_from_clean differs from the Phase-2A literal delta.")
                if i == 0:
                    require(r[f"pred_{m}_delta_from_clean"] == 0.0 and r[f"pred_{m}_delta_from_previous"] is None,
                            "clean-stage delta conventions.")
                else:
                    require(r[f"pred_{m}_delta_from_previous"] == parse_float(src[f"delta_{m}_from_previous"]),
                            "pred delta_from_previous differs from the Phase-2A literal delta.")
                    stats["delta_previous_non_null"] += 1
            require(r["ctx_has_previous_stage"] == (i > 0) and r["ctx_is_clean_stage"] == (i == 0), "ctx stage flags.")
            # Leakage test: replace every later stage with garbage; pred_/ctx_ must not change.
            garbage = copy.deepcopy(stages)
            for later in garbage[i + 1:]:
                later.update({m: -1e9 for m in METRICS})
                later.update({"is_correct": not later["is_correct"], "normalized_prediction": "<future>",
                              "tokens": 999, "bucket": "5+"})
            recomputed = current_state(garbage[:i + 1])
            full_view = current_state(garbage)  # sanity: the function really reads the last stage it is given
            require(all(recomputed[c] == r[c] for c in recomputed), f"{r['opportunity_key']}: pred_/ctx_ leak.")
            if i < 3:
                require(full_view["ctx_current_stage"] == "severe", "leakage test harness is not effective.")
            stats["leakage_rows_checked"] += 1

    for rows, columns in ((events, EVENT_COLUMNS), (stage_rows, STAGE_COLUMNS), (one_step, ONE_STEP_COLUMNS),
                          (future, FUTURE_COLUMNS)):
        for col in columns:
            require(not any(term in col.lower() for term in FORBIDDEN_COLUMN_TERMS), f"Forbidden column {col}.")
    for r in stage_rows:
        for m in METRICS:
            require(math.isfinite(r[m]) and math.isfinite(r[f"{m}_delta_from_clean"]), "non-finite stage metric.")
            require((r[f"{m}_delta_from_previous"] is None) == (r["current_stage"] == "clean"), "stage delta null rule.")
    groups = Counter(r["ctx_sample_group_key"] for r in one_step)
    stats["sample_groups"] = len(groups)
    stats["event_sample_groups"] = len({e["sample_group_key"] for e in events})


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_csv(columns: list, rows: list) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([cell(row[c]) for c in columns])
    return buffer.getvalue()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_report(digests: dict, texts: dict, out: dict, stats: Counter) -> str:
    events, stage_rows, one_step, future = out["events"], out["stages"], out["one_step"], out["future"]

    def count(rows, **kw):
        return sum(all(r[k] == v for k, v in kw.items()) for r in rows)

    L = [
        "# Phase 2C: pre-failure and warning-opportunity datasets",
        "",
        "Generated by `scripts/build_3b_7b_prefailure_context.py`. Dataset construction and validation",
        "record only. **No warning-performance analysis occurred**: no AUROC, AUPRC, threshold,",
        "precision, recall, specificity, false-alarm, missed-warning, risk-coverage, lead-time",
        "performance, EWMA or CUSUM quantity was computed, and no metric summary before failures is",
        "reported.",
        "",
        "## Sources",
        "",
        "Committed Phase-2A trajectory layer (tracked, unmodified, SHA-256 equal to",
        "`TRAJECTORY_VALIDATION.md`); IDs read as strings:",
        "",
    ]
    L += [f"- `{TRAJ_DIR.as_posix()}/{n}`: `{d}`" for n, d in digests.items()]
    L += [f"- `{PHASE2B_FAILURES.as_posix()}` (tracked, unmodified): event-integrity cross-check only.", "",
          "## Outputs", "", "| File | Rows | SHA-256 (LF bytes) |", "|---|---|---|"]
    for name, n in (("prefailure_events.csv", len(events)), ("prefailure_stages.csv", len(stage_rows)),
                    ("one_step_opportunities.csv", len(one_step)),
                    ("future_failure_opportunities.csv", len(future))):
        L.append(f"| `{name}` | {n} | `{sha256_text(texts[name])}` |")
    L += ["", "## Counts", "",
          "| | 3B | 7B | total |", "|---|---|---|---|"]

    def line(label, fn):
        a, b = fn("3b"), fn("7b")
        L.append(f"| {label} | {a} | {b} | {a + b} |")

    line("exact-match C->W events", lambda m: count(events, model=m))
    line("baseline_only events", lambda m: count(events, model=m, opportunity_type="baseline_only"))
    line("degraded_prefailure_available events",
         lambda m: count(events, model=m, opportunity_type="degraded_prefailure_available"))
    line("pre-failure stage rows", lambda m: count(stage_rows, model=m))
    line("one-step opportunities", lambda m: count(one_step, ctx_model=m))
    line("one-step positive (C->W)", lambda m: count(one_step, ctx_model=m, target_next_stage_failure=True))
    line("one-step negative (C->C)", lambda m: count(one_step, ctx_model=m, target_next_stage_failure=False))
    line("future-failure opportunities", lambda m: count(future, ctx_model=m))
    line("future positive (later C->W)", lambda m: count(future, ctx_model=m, target_future_c_to_w=True))
    line("future negative", lambda m: count(future, ctx_model=m, target_future_c_to_w=False))
    line("C->W ending in a 5+ token exact-match failure", lambda m: count(events, model=m, failure_is_5plus_tokens=True))
    L += [
        "",
        "## Definitions",
        "",
        "- Exact-match correctness (frozen protocol) is primary and unchanged. \"Failure\" means an",
        "  exact-match C->W transition.",
        "- `prefailure_events`: one row per C->W; `event_key` = canonical transition key.",
        "  `opportunity_type` = `baseline_only` iff the failure is at mild (only the clean baseline is",
        "  correct before it, so no non-zero corruption delta exists); otherwise",
        "  `degraded_prefailure_available` (at least one corrupted-but-correct stage precedes it).",
        "- `pre_failure_correct_run`: the maximal contiguous run of correct stages immediately before the",
        "  failure. `prefailure_stages` has one row per stage of that run, with",
        "  `lead_steps_to_failure` = failure severity index - current severity index (>= 1). This is",
        "  structural distance, not lead-time performance.",
        "- `one_step_opportunities` (primary later target): every adjacent transition whose FROM stage is",
        "  correct; `target_next_stage_failure` = (transition is C->W); C->C is negative; W->W and W->C are",
        "  excluded.",
        "- `future_failure_opportunities` (secondary later target): every correct clean/mild/medium",
        "  stage; `target_future_c_to_w` = a later C->W exists in the same trajectory, with",
        "  `event_next_failure_stage` and `event_lead_steps_to_failure` (empty when none);",
        "  `ctx_remaining_steps` = 3 - severity index because the horizon differs by stage.",
        "",
        "## Leakage boundary (opportunity tables)",
        "",
        "| Role | Contents |",
        "|---|---|",
        "| `pred_` | exactly 15 columns: the five current raw metrics, their delta from the model's own clean value and from its own previous stage (empty at clean, never imputed) |",
        "| `ctx_` | current-stage metadata: model, family, trajectory, image/question, `ctx_sample_group_key`, stage, severity index, clean/previous-stage flags, current answer token count and length bucket |",
        "| `target_` | the label |",
        "| `event_` | future outcome metadata (next stage / transition type, next failure stage, lead steps) |",
        "",
        "- pred_/ctx_ values are computed from the trajectory prefix up to the current stage only. For",
        f"  all {stats['leakage_rows_checked']} opportunity rows, replacing every later stage with garbage (metrics,",
        "  correctness, answer, token count) leaves every pred_/ctx_ value unchanged.",
        "- No pred_/ctx_ column carries correctness, pattern, failure or lead information. Correctness",
        "  defines the eligible population and the labels only; `clean_correct` appears only in the",
        "  pre-failure tables as stratification metadata.",
        "- Failure-stage uncertainty, failure answers and failure answer length appear only in",
        "  `prefailure_events` as descriptive event context, never as predictors.",
        "- Current answer length is context, not one of the canonical uncertainty signals.",
        "",
        "## Recovered trajectories",
        "",
        "C->W after a W->C recovery is a genuine event; its run starts after the last incorrect stage,",
        "so an incorrect clean stage is never a valid still-correct state. Verified on the data and in",
        "unit tests: W-C-W-W -> mild; W-C-W-C -> mild; W-C-C-W -> mild, medium "
        f"({stats['recovered_WCWW']}, {stats['recovered_WCWC']}, {stats['recovered_WCCW']} events). The contiguous run is reproduced for",
        "every event by an independent derivation from the correctness pattern.",
        "",
        "## Dependence and grouping",
        "",
        "- The clean observation of a model/sample is reused by its four family trajectories, so clean",
        "  opportunity rows repeat identical predictor values across families.",
        "- Several stages of one trajectory appear in the future table; one-step positives are the",
        "  lead-1 subset of the pre-failure rows, and future positives equal the 72 pre-failure rows.",
        f"- `sample_group_key` / `ctx_sample_group_key` = `image_id/question_id` ({stats['sample_groups']} groups;",
        f"  C->W events fall in {stats['event_sample_groups']} of them) is the recommended clustering unit for later",
        "  resampling or cross-validation, within each model and for paired 3B/7B comparisons. Rows are",
        "  not independent; no bootstrap or cross-validation was run here.",
        "",
        "## Caveats",
        "",
        "- 7B long answers: 15 of the 19 7B C->W events end in a 5+ token exact-match failure (3B: 0 of",
        "  17), reproducing Phase 2B. For 7B, many next-stage exact-match failures coincide with a switch",
        "  from a short correct answer to a long answer. Labels are unchanged; failure answer length is",
        "  event context only.",
        "- Within-model uncertainty: metrics keep their literal values and signs (probabilities not",
        "  flipped); nothing is standardized across models and no pooled raw threshold exists. Later",
        "  evaluation starts model by model; cross-model comparisons compare patterns, not raw scales.",
        "- Clean-stage rows: delta_from_clean = 0.0 by construction and delta_from_previous is empty;",
        "  delta signals are informative only at mild/medium rows.",
        "- Few positives (17 and 19 one-step positives) and a 20-sample design.",
        "",
        "## Validation (all hard gates passed)",
        "",
        "- Source hashes, string IDs, stage order; 36 events, each C->W exactly once, keys equal to the",
        "  Phase-2B failure registry, event context equal to Phase 2B.",
        "- Opportunity-type, pre-failure, one-step and future counts equal the frozen expectations above.",
        "- Every pre-failure stage is correct and precedes its failure; lead >= 1; contiguous runs and",
        "  future labels re-derived independently; one-step positives = lead-1 pre-failure rows; future",
        "  positives = pre-failure rows (by key).",
        "- One-step rows only C->C / C->W, target equal to the transition type.",
        f"- pred_ values equal the source metrics and the Phase-2A literal deltas (no sign flip); delta",
        f"  from previous non-empty for {stats['delta_previous_non_null']} metric cells and empty only at clean; delta from",
        "  clean = 0.0 at clean; all predictor values finite.",
        "- Column roles whitelisted; no warning-performance or risk column in any output.",
        "- `python scripts/build_3b_7b_prefailure_context.py --check` reproduces every output byte-identically.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    args = parse_args()
    require(Path.cwd().samefile(REPO_ROOT), f"Run from the repository root ({REPO_ROOT}).")
    unit_tests()
    tables, digests, phase2b = load_inputs()
    trajs = trajectories(tables["trajectory_long.csv"])
    require(len(trajs) == 160, "Expected 160 trajectories.")
    out = build(tables, trajs)
    stats = Counter()
    validate(out, tables, trajs, phase2b, stats)
    texts = {
        "prefailure_events.csv": render_csv(EVENT_COLUMNS, out["events"]),
        "prefailure_stages.csv": render_csv(STAGE_COLUMNS, out["stages"]),
        "one_step_opportunities.csv": render_csv(ONE_STEP_COLUMNS, out["one_step"]),
        "future_failure_opportunities.csv": render_csv(FUTURE_COLUMNS, out["future"]),
    }
    texts["PHASE2C_VALIDATION.md"] = render_report(digests, texts, out, stats)

    out_dir = REPO_ROOT / OUTPUT_DIR
    if args.check:
        existing = {p.name for p in out_dir.iterdir() if p.is_file()} if out_dir.is_dir() else set()
        require(existing == set(texts), f"Output file set differs: {sorted(existing ^ set(texts))}.")
        for name, text in texts.items():
            on_disk = (out_dir / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            require(on_disk == text, f"{OUTPUT_DIR / name} differs from a fresh build.")
        print(f"CHECK OK: {len(texts)} outputs equal a fresh build.")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            with open(out_dir / name, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        print(f"Wrote {len(texts)} files to {OUTPUT_DIR.as_posix()}/")
    print("events={} stages={} one_step={} future={} leakage_rows={}".format(
        len(out["events"]), len(out["stages"]), len(out["one_step"]), len(out["future"]),
        stats["leakage_rows_checked"]))


if __name__ == "__main__":
    try:
        main()
    except PrefailureError as exc:
        print(f"PHASE 2C BUILD FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
