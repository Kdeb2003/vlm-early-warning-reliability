"""Phase 2D thresholds: pre-registered raw clean-reference threshold evaluation (3B / 7B).

Implements the protocol pre-registered in commit 4cd57e2 (Checkpoint 16B):
    results/3b_7b_comparison/phase2d_thresholds/threshold_config.json   (machine-readable spec)
    results/3b_7b_comparison/phase2d_thresholds/THRESHOLD_METHODS.md    (human-readable protocol)
Both must be tracked, unmodified and byte-identical to the 16B versions, and must agree.

For each model x raw metric x quantile (q90, q95): the threshold is the type-7 ("linear") quantile of
the model's unique clean exact-match-correct reference risk scores; warning = risk_score > threshold
(strict). Evaluated on the primary one-step target only (C->W vs C->C). Cluster-bootstrap intervals
reuse the frozen Phase-2D draw matrix and re-estimate the threshold inside every replicate.

Writes to results/3b_7b_comparison/phase2d_thresholds/:
    clean_reference_support.csv, threshold_values.csv, threshold_performance.csv,
    threshold_stage_counts.csv, cluster_alarm_summary.csv, threshold_bootstrap_intervals.csv,
    THRESHOLD_RESULTS.md

No optimized threshold, other quantile, delta or future-target threshold, risk coverage, EWMA,
CUSUM, persistence rule, semantic relabeling or paired cross-model difference.

Run from the repository root:
    python scripts/evaluate_3b_7b_threshold_rules.py [--check]
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path("results/3b_7b_comparison/phase2d_thresholds")
PROTOCOL_COMMIT = "4cd57e2b367028a346bdb4e9486c4d44fa67638f"
PROTOCOL_SHA256 = {
    "THRESHOLD_METHODS.md": "e9a359d3888af8a9a26aa79063f7da47570b3ed77a5367ea06371bb27afd6884",
    "threshold_config.json": "7c64d5b15f1d03c9e338d704e066d733fffc5802fce1aa7472499707eaba4dd4",
}
P2C_DIR = Path("results/3b_7b_comparison/phase2c_prefailure")
P2D_DIR = Path("results/3b_7b_comparison/phase2d_warning")
TRAJ_DIR = Path("results/3b_7b_comparison/trajectories")
STAGES = ["clean", "mild", "medium"]
CAVEAT = ("Under the frozen exact-match protocol, most 7B failure events coincide with a transition to a "
          "5+ token response.")
FORBIDDEN_COLUMN_TERMS = ["best", "optimal", "optimi", "youden", "f1", "auroc", "auprc", "coverage", "ewma", "cusum",
                          "delta", "future", "difference", "persistence"]
FORBIDDEN_RESULT_WORDS = [r"\bbest\b", r"\boptimal\b", r"\bpreferred\b", r"\bbetter\b", r"\bsuperior\b", r"\bworse\b",
                          r"\boutperform", r"\bsafe\b", r"\bunsafe\b", r"formatting error", r"semantically correct",
                          r"\bproves?\b", r"\bguarantee", r"\bsignifican"]
OUTPUT_FILES = ["clean_reference_support.csv", "threshold_values.csv", "threshold_performance.csv",
                "threshold_stage_counts.csv", "cluster_alarm_summary.csv", "threshold_bootstrap_intervals.csv",
                "THRESHOLD_RESULTS.md"]
N_LITERAL_CHECK = 400  # replicates per operating point re-computed by literal duplication


class ThresholdError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ThresholdError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="Re-evaluate in memory and require the existing outputs to be identical; write nothing.")
    return parser.parse_args()


# --------------------------------------------------------------------------
# Input and protocol integrity
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    require(proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def committed_text(path: Path) -> str:
    require(bool(git("ls-files", "--", path.as_posix()).strip()), f"{path} is not tracked.")
    require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")
    return (REPO_ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recorded_hashes(report: str) -> dict:
    return dict(re.findall(r"^\| `([a-z_]+\.csv)` \| \d+ \| `([0-9a-f]{64})` \|$", report, flags=re.M))


def load_protocol() -> tuple:
    proc = subprocess.run(["git", "merge-base", "--is-ancestor", PROTOCOL_COMMIT, "HEAD"], capture_output=True)
    require(proc.returncode == 0, f"Protocol commit {PROTOCOL_COMMIT[:7]} is not an ancestor of HEAD.")
    texts = {}
    for name, pinned in PROTOCOL_SHA256.items():
        text = committed_text(OUT_DIR / name)
        require(sha256_text(text) == pinned, f"{name} SHA-256 differs from the Checkpoint-16B protocol.")
        require(git("show", f"{PROTOCOL_COMMIT}:{(OUT_DIR / name).as_posix()}") == text,
                f"{name} differs from its version in protocol commit {PROTOCOL_COMMIT[:7]}.")
        texts[name] = text
    cfg = json.loads(texts["threshold_config.json"])
    require(json.dumps(cfg, indent=2, ensure_ascii=True) + "\n" == texts["threshold_config.json"],
            "threshold_config.json is not in canonical form.")
    return cfg, texts["THRESHOLD_METHODS.md"]


def check_protocol_agreement(cfg: dict, md: str) -> None:
    """THRESHOLD_METHODS.md and threshold_config.json must state the same frozen protocol."""
    require(cfg["quantiles"] == [0.9, 0.95] and cfg["quantile_labels"] == {"q90": 0.9, "q95": 0.95}
            and cfg["quantile_method"] == "linear" and cfg["warning_operator"] == ">"
            and cfg["threshold_bootstrap_rule"] == "reestimate_per_replicate" and cfg["minimum_reference_draws"] == 5
            and cfg["no_delta_thresholds"] is True and cfg["no_future_target_thresholds"] is True
            and cfg["no_optimization"] is True and cfg["target_labels_used_for_threshold_selection"] is False
            and cfg["pooled_thresholds"] is False and cfg["model_specific_thresholds"] is True
            and cfg["target"]["name"] == "target_next_stage_failure", "Frozen threshold parameters differ.")
    require(cfg["long_answer_counts"]["caveat_wording"] == CAVEAT and f'> "{CAVEAT}"' in md, "Caveat wording.")
    phrases = ["**q90 = 0.90**", "**q95 = 0.95**", 'method="linear")', "h = (n - 1) * q", "j = floor(h)",
               "threshold = x[j] + (h - j) * (x[j+1] - x[j])",
               "`warning = risk_score > threshold` (**strictly greater than**)", "`reestimate_per_replicate`",
               "at least **5** clean-reference draws", cfg["draw_matrix_hash"],
               f"**3B = {cfg['reference_n']['3b']}**", f"**7B = {cfg['reference_n']['7b']}**"]
    missing = [p for p in phrases if p not in md]
    require(not missing, f"Methods/config disagree on: {missing}.")
    ref = re.findall(r"^\| (3B|7B) \| (\d+) \| `(\d+/\d+)` \|$", md, flags=re.M)
    require([(m.lower(), k) for m, _, k in ref] == [(m, k) for m in cfg["models"] for k in cfg["reference_sample_keys"][m]],
            "Reference keys differ between methods and config.")
    ops = re.findall(r"^\| (\d+) \| (3B|7B) \| `([a-z_]+)` \| (q90|q95) \|$", md, flags=re.M)
    require([(int(o), m.lower(), x, q) for o, m, x, q in ops]
            == [(o["order"], o["model"], o["metric"], o["quantile"]) for o in cfg["operating_points"]]
            == [(i + 1, m, x, q) for i, (m, x, q) in enumerate((m, x, q) for m in cfg["models"]
                                                               for x in cfg["metric_order"] for q in cfg["quantile_labels"])],
            "Operating points differ between methods and config (or from the frozen order).")
    orient = re.findall(r"^\| `([a-z_]+)` \| `pred_([a-z_]+)` \| ([+-])value \|$", md, flags=re.M)
    require([(a, s) for a, b, s in orient if a == b]
            == [(m, "-" if cfg["risk_orientation"]["signs"][m] < 0 else "+") for m in cfg["metric_order"]],
            "Risk orientation differs between methods and config.")
    pins = re.findall(r"^\| ([a-z0-9_]+) \| `([^`]+)` \| `([0-9a-f]{64})` \|$", md, flags=re.M)
    require({(g, n): s for g, n, s in pins}
            == {(g, n): s for g, d in cfg["pinned_hashes_sha256_lf_bytes"].items() for n, s in d.items()},
            "Pinned hashes differ between methods and config.")


def load_inputs(cfg: dict) -> dict:
    pins = cfg["pinned_hashes_sha256_lf_bytes"]
    recorded = recorded_hashes(committed_text(P2C_DIR / "PHASE2C_VALIDATION.md"))
    texts = {}
    for name, pinned in pins["phase2c_inputs"].items():
        text = committed_text(P2C_DIR / name)
        require(sha256_text(text) == pinned == recorded.get(name), f"{name} SHA-256 differs from the pinned value.")
        texts[name] = text
    for group, directory in (("phase2d_protocol", P2D_DIR), ("phase2d_results", P2D_DIR)):
        for name, pinned in pins[group].items():
            require(sha256_text(committed_text(directory / name)) == pinned, f"Phase-2D {name} differs from its pin.")
    for path, pinned in pins["phase2d_evaluator"].items():
        require(sha256_text(committed_text(Path(path))) == pinned, f"{path} differs from its pin.")
    long_text = committed_text(TRAJ_DIR / "trajectory_long.csv")
    require(recorded_hashes(committed_text(TRAJ_DIR / "TRAJECTORY_VALIDATION.md")).get("trajectory_long.csv")
            == sha256_text(long_text), "trajectory_long.csv SHA-256 != TRAJECTORY_VALIDATION.md.")
    return {"one_step": list(csv.DictReader(io.StringIO(texts["one_step_opportunities.csv"]))),
            "events": list(csv.DictReader(io.StringIO(texts["prefailure_events.csv"]))),
            "long": list(csv.DictReader(io.StringIO(long_text))),
            "bootstrap_validity": list(csv.DictReader(io.StringIO(committed_text(P2D_DIR / "bootstrap_validity.csv"))))}


def parse_float(value: str) -> float:
    number = float(value)
    require(math.isfinite(number) and repr(number) == value, f"Metric {value!r} is non-finite or does not round-trip.")
    return number


# --------------------------------------------------------------------------
# Reference and evaluation population
# --------------------------------------------------------------------------

def evaluation_rows(cfg: dict, one_step: list) -> dict:
    """model -> list of typed one-step rows (raw metrics only; no delta, no future-target column read)."""
    label = cfg["target"]["name"]
    columns = cfg["signals"]["source_columns"]
    header = set(one_step[0])
    require(label in header and "event_transition_type" in header and "target_future_c_to_w" not in header
            and set(columns.values()) <= header, "Evaluation table is not the frozen one-step opportunity table.")
    require(all(c == f"pred_{m}" for m, c in columns.items()) and list(columns) == cfg["metric_order"],
            "Signals must be the five raw current-stage metrics.")
    out = {}
    for m in cfg["models"]:
        rows = []
        for r in one_step:
            if r["ctx_model"] != m:
                continue
            require(r[label] in ("True", "False") and r["ctx_current_stage"] in STAGES
                    and r["event_transition_type"] == ("C->W" if r[label] == "True" else "C->C"),
                    f"{m}: one-step label / stage / transition type.")
            require(r["ctx_image_id"].isdigit() and r["ctx_question_id"].isdigit()
                    and r["ctx_sample_group_key"] == f"{r['ctx_image_id']}/{r['ctx_question_id']}", "ID / key.")
            rows.append({"key": r["opportunity_key"], "cluster": r["ctx_sample_group_key"], "family": r["ctx_family"],
                         "stage": r["ctx_current_stage"], "positive": r[label] == "True",
                         "tokens": r["ctx_num_non_special_answer_tokens"],
                         "values": {x: parse_float(r[columns[x]]) for x in cfg["metric_order"]}})
        out[m] = rows
        s = cfg["support_counts"][m]
        pos = sum(r["positive"] for r in rows)
        require([len(rows), pos, len(rows) - pos, len({r["cluster"] for r in rows}),
                 sum(r["stage"] == "clean" for r in rows), sum(r["stage"] != "clean" for r in rows)]
                == [s["n"], s["positive"], s["negative"], s["eligible_clusters"], s["clean_rows"], s["mild_medium_rows"]],
                f"{m}: evaluation support differs from the frozen support counts.")
    return out


def build_reference(cfg: dict, rows_by_model: dict) -> dict:
    """model -> {cluster: {metric: raw value}} from UNIQUE clean exact-match-correct observations.

    Clean one-step rows exist only for clean-correct model/samples (eligibility = currently correct), one per
    family; the four copies must be identical and contribute once. Target labels are never read here.
    """
    out = {}
    for m, rows in rows_by_model.items():
        copies = {}
        for r in rows:
            if r["stage"] == "clean":
                copies.setdefault(r["cluster"], []).append(r)
        ref = {}
        for cluster, group in sorted(copies.items()):
            require(len(group) == 4 and len({r["family"] for r in group}) == 4
                    and len({(r["tokens"], *r["values"].values()) for r in group}) == 1,
                    f"{m}/{cluster}: clean family copies are not four identical observations.")
            ref[cluster] = dict(group[0]["values"])
        out[m] = ref
    return out


def verify_reference(cfg: dict, ref: dict, rows_by_model: dict, long_rows: list) -> None:
    clean = {}
    for r in long_rows:
        if r["stage"] == "clean":
            clean.setdefault((r["model"], f"{r['image_id']}/{r['question_id']}"), []).append(r)
    for m in cfg["models"]:
        keys = sorted(k for (mm, k), v in clean.items() if mm == m and v[0]["is_correct"] == "True")
        require(sorted(ref[m]) == keys == cfg["reference_sample_keys"][m] and len(keys) == cfg["reference_n"][m],
                f"{m}: reference keys differ from the frozen reference.")
        for k in keys:
            group = clean[(m, k)]
            require(len(group) == 4 and all(g["is_shared_clean_baseline"] == "True" for g in group)
                    and len({(g["generated_answer"], g["normalized_prediction"], g["is_correct"],
                              g["num_non_special_answer_tokens"], *[g[x] for x in cfg["metric_order"]])
                             for g in group}) == 1, f"{m}/{k}: Phase-2A clean family copies differ.")
            require(all(ref[m][k][x] == parse_float(group[0][x]) for x in cfg["metric_order"]),
                    f"{m}/{k}: reference value differs from Phase-2A.")
        for x in cfg["metric_order"]:
            require(len({v[x] for v in ref[m].values()}) == len(ref[m]), f"{m}/{x}: tied reference values.")
        no_ref = sorted({r["cluster"] for r in rows_by_model[m]} - set(ref[m]))
        require(no_ref == cfg["evaluation_clusters_without_clean_reference"]["keys"][m],
                f"{m}: evaluation clusters without reference differ.")
        require(all(v[0]["is_correct"] != "True" for (mm, k), v in clean.items() if mm == m and k in no_ref),
                f"{m}: a cluster without reference is clean-correct.")


# --------------------------------------------------------------------------
# Threshold rule
# --------------------------------------------------------------------------

def risk(cfg: dict, metric: str, values):
    return cfg["risk_orientation"]["signs"][metric] * np.asarray(values, dtype=np.float64)


def thresholds(cfg: dict, reference_scores) -> np.ndarray:
    """Frozen rule: type-7 quantiles of the risk-oriented reference scores (no label is an argument)."""
    return np.quantile(np.asarray(reference_scores, dtype=np.float64), cfg["quantiles"], method=cfg["quantile_method"])


def warn(scores: np.ndarray, threshold) -> np.ndarray:
    return scores > threshold  # frozen strict rule; equality is not a warning


def rates(tp: int, fp: int, tn: int, fn: int) -> dict:
    pos, neg, warnings, n = tp + fn, tn + fp, tp + fp, tp + fp + tn + fn
    return {"recall": tp / pos if pos else None, "precision": tp / warnings if warnings else None,
            "specificity": tn / neg if neg else None, "false_positive_rate": fp / neg if neg else None,
            "false_negative_rate": fn / pos if pos else None, "warning_rate": warnings / n if n else None,
            "prevalence": pos / n if n else None}


def type7(sorted_values: list, q: Fraction) -> tuple:
    """Manual Hyndman-Fan type 7 with exact position arithmetic; returns (threshold, h, j, weight)."""
    h = (len(sorted_values) - 1) * q
    j = h.numerator // h.denominator
    w = h - j
    upper = sorted_values[min(j + 1, len(sorted_values) - 1)]
    return sorted_values[j] + float(w) * (upper - sorted_values[j]), h, j, w


QFRAC = {"q90": Fraction(9, 10), "q95": Fraction(19, 20)}


def full_thresholds(cfg: dict, ref: dict) -> dict:
    out = {}
    for m in cfg["models"]:
        keys = cfg["reference_sample_keys"][m]
        for x in cfg["metric_order"]:
            scores = risk(cfg, x, [ref[m][k][x] for k in keys])
            values = thresholds(cfg, scores)
            ordered = sorted(float(v) for v in scores)
            for (qname, qv), thr in zip(cfg["quantile_labels"].items(), values):
                manual, h, j, w = type7(ordered, QFRAC[qname])
                pos = cfg["reference_order_statistic_positions"][m][qname]
                require(float(QFRAC[qname]) == qv and abs(manual - float(thr)) <= 1e-12,
                        f"{m}/{x}/{qname}: NumPy linear quantile differs from the order-statistic formula.")
                require(float(h) == pos["h"] and j == pos["j"] and float(w) == pos["weight_on_x_j_plus_1"],
                        f"{m}/{x}/{qname}: interpolation position differs from the frozen position.")
                exceed = int(np.sum(warn(scores, thr)))
                require(exceed == pos["full_reference_exceedance_count"],
                        f"{m}/{x}/{qname}: reference exceedance {exceed} != frozen {pos['full_reference_exceedance_count']}.")
                out[(m, x, qname)] = {"threshold": float(thr), "h": float(h), "j": j, "weight": float(w),
                                      "lower": ordered[j], "upper": ordered[j + 1], "exceed": exceed,
                                      "reference_n": len(ordered)}
    return out


# --------------------------------------------------------------------------
# Point evaluation
# --------------------------------------------------------------------------

def point_evaluation(cfg: dict, rows_by_model: dict, thr: dict, ref: dict) -> dict:
    perf, stage, cluster, ties = [], [], [], {}
    for op in cfg["operating_points"]:
        m, x, q = op["model"], op["metric"], op["quantile"]
        rows = rows_by_model[m]
        t = thr[(m, x, q)]["threshold"]
        scores = risk(cfg, x, [r["values"][x] for r in rows])
        w = warn(scores, t)
        y = np.array([r["positive"] for r in rows])
        equal = int(np.sum(scores == t))
        near = int(np.sum(np.abs(scores - t) <= 1e-12)) - equal
        require(near == 0, f"{m}/{x}/{q}: a score lies within 1e-12 of the threshold without equality.")
        ties[(m, x, q)] = equal
        tp, fp = int(np.sum(w & y)), int(np.sum(w & ~y))
        tn, fn = int(np.sum(~w & ~y)), int(np.sum(~w & y))
        perf.append({"operating_point_order": op["order"], "model": m, "metric": x, "quantile": q,
                     "quantile_value": cfg["quantile_labels"][q], "threshold": t,
                     "reference_n": thr[(m, x, q)]["reference_n"], "n": len(rows), "positives": int(y.sum()),
                     "negatives": int((~y).sum()), "warnings": tp + fp, "rows_equal_threshold": equal,
                     "TP": tp, "FP": fp, "TN": tn, "FN": fn, **rates(tp, fp, tn, fn)})
        perf[-1]["precision_status"] = "defined" if tp + fp else "undefined (no warnings)"
        for st in STAGES:
            idx = [i for i, r in enumerate(rows) if r["stage"] == st]
            ws, ys = w[idx], y[idx]
            stage.append({"model": m, "metric": x, "quantile": q, "stage": st,
                          "stage_role": ("clean: reference observations are also evaluated here" if st == "clean"
                                         else "corrupted: not used to construct the clean reference"),
                          "n": len(idx), "positives": int(ys.sum()), "negatives": int((~ys).sum()),
                          "warnings": int(ws.sum()), "TP": int(np.sum(ws & ys)), "FP": int(np.sum(ws & ~ys)),
                          "TN": int(np.sum(~ws & ~ys)), "FN": int(np.sum(~ws & ys)),
                          "rows_equal_threshold": int(np.sum(scores[idx] == t))})
        for c in sorted({r["cluster"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["cluster"] == c]
            ws, ys = w[idx], y[idx]
            cluster.append({"model": m, "metric": x, "quantile": q, "sample_group_key": c,
                            "has_clean_reference": c in ref[m], "row_count": len(idx),
                            "warning_row_count": int(ws.sum()), "any_warning": bool(ws.any()),
                            "c_to_w_row_count": int(ys.sum()), "any_c_to_w": bool(ys.any()),
                            "warnings_on_c_to_w_rows": int(np.sum(ws & ys)),
                            "warnings_on_c_to_c_rows": int(np.sum(ws & ~ys))})
    return {"perf": perf, "stage": stage, "cluster": cluster, "ties": ties}


# --------------------------------------------------------------------------
# Bootstrap (frozen matrix; threshold re-estimated per replicate)
# --------------------------------------------------------------------------

def draw_matrix(cfg: dict) -> np.ndarray:
    n = len(cfg["original_cluster_universe"])
    rng = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"]))
    draws = rng.integers(0, n, size=(cfg["bootstrap_replicates"], n))
    digest = hashlib.sha256(np.ascontiguousarray(draws, dtype="<i8").tobytes()).hexdigest()
    require(cfg["draw_matrix_generation"] == f"numpy.random.Generator(numpy.random.PCG64({cfg['bootstrap_seed']}))"
            f".integers(0, {n}, size=({cfg['bootstrap_replicates']}, {n}))", "Draw-matrix generation string.")
    require(digest == cfg["draw_matrix_hash"], "Bootstrap draw matrix differs from the frozen matrix hash.")
    return draws


def bootstrap(cfg: dict, rows_by_model: dict, ref: dict, draws: np.ndarray) -> dict:
    index = {k: i for i, k in enumerate(cfg["original_cluster_universe"])}
    B = draws.shape[0]
    counts = np.zeros((B, len(index)), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(B), draws.shape[1]), draws.ravel()), 1)
    out = {}
    for m in cfg["models"]:
        rows = rows_by_model[m]
        keys = cfg["reference_sample_keys"][m]
        ref_k = counts[:, [index[k] for k in keys]]            # reference multiplicity = cluster multiplicity
        weights = counts[:, [index[r["cluster"]] for r in rows]]  # evaluation rows duplicated k times
        y = np.array([r["positive"] for r in rows])
        ref_draws = ref_k.sum(axis=1)
        for x in cfg["metric_order"]:
            ref_scores = risk(cfg, x, [ref[m][k][x] for k in keys])
            thr = np.full((B, len(cfg["quantiles"])), np.nan)
            for b in range(B):
                if ref_draws[b] > 0:
                    thr[b] = thresholds(cfg, np.repeat(ref_scores, ref_k[b]))
            scores = risk(cfg, x, [r["values"][x] for r in rows])
            for qi, q in enumerate(cfg["quantile_labels"]):
                w = warn(scores[None, :], thr[:, qi][:, None])
                out[(m, x, q)] = {"threshold": thr[:, qi], "ref_draws": ref_draws,
                                  "TP": (weights * (w & y)).sum(axis=1), "FP": (weights * (w & ~y)).sum(axis=1),
                                  "TN": (weights * (~w & ~y)).sum(axis=1), "FN": (weights * (~w & y)).sum(axis=1),
                                  "ties": (weights * (scores[None, :] == thr[:, qi][:, None])).sum(axis=1)}
    return out


def bootstrap_statistics(cfg: dict, arrays: dict) -> dict:
    """statistic -> (values, valid) following the frozen validity rules."""
    ref_ok = arrays["ref_draws"] >= cfg["minimum_reference_draws"]
    tp, fp, tn, fn = (arrays[k].astype(np.float64) for k in ("TP", "FP", "TN", "FN"))
    pos, neg, warnings, n = tp + fn, tn + fp, tp + fp, tp + fp + tn + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = {"threshold": (arrays["threshold"], ref_ok),
                 "recall": (tp / pos, ref_ok & (pos > 0)),
                 "precision": (tp / warnings, ref_ok & (warnings > 0)),
                 "specificity": (tn / neg, ref_ok & (neg > 0)),
                 "false_positive_rate": (fp / neg, ref_ok & (neg > 0)),
                 "false_negative_rate": (fn / pos, ref_ok & (pos > 0)),
                 "warning_rate": (warnings / n, ref_ok & (n > 0))}
    require(list(stats) == cfg["threshold_bootstrap"]["statistics"], "Bootstrap statistics differ from the protocol.")
    return stats


def interval(values: np.ndarray, valid: np.ndarray, cfg: dict) -> dict:
    B = cfg["bootstrap_replicates"]
    n_valid = int(valid.sum())
    out = {"valid_replicates": n_valid, "invalid_replicates": B - n_valid, "valid_fraction": n_valid / B,
           "ci_lower": None, "ci_upper": None, "ci_estimable": n_valid / B >= cfg["minimum_valid_fraction"]}
    if out["ci_estimable"]:
        lo, hi = np.percentile(values[valid], cfg["interval"]["percentiles"], method="linear")
        out["ci_lower"], out["ci_upper"] = float(lo), float(hi)
    return out


# --------------------------------------------------------------------------
# Independent checks (plain-Python path: explicit loops, Fractions, literal duplication)
# --------------------------------------------------------------------------

def independent_checks(cfg: dict, rows_by_model: dict, ref: dict, thr: dict, point: dict, boot: dict,
                       draws: np.ndarray, intervals: list) -> dict:
    stats = {"points": 0, "literal_replicates": 0, "validity_rows": 0, "intervals": 0}
    fresh = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"])).integers(
        0, len(cfg["original_cluster_universe"]), size=(cfg["bootstrap_replicates"], len(cfg["original_cluster_universe"])))
    require(np.array_equal(fresh, draws), "Draw matrix used differs from an independent regeneration.")
    universe = cfg["original_cluster_universe"]
    sign = {x: (-1.0 if "probability" in x else 1.0) for x in cfg["metric_order"]}
    perf = {(r["model"], r["metric"], r["quantile"]): r for r in point["perf"]}
    for (m, x, q), p in perf.items():
        rows = rows_by_model[m]
        keys = sorted(k for k in ref[m])
        xs = sorted(sign[x] * ref[m][k][x] for k in keys)
        manual, _, j, _ = type7(xs, QFRAC[q])
        t = thr[(m, x, q)]["threshold"]
        require(abs(manual - t) <= 1e-12 and sum(v > t for v in xs) == len(xs) - 1 - j, f"{m}/{x}/{q}: threshold.")
        c = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
        for r in rows:
            s = sign[x] * r["values"][x]
            c[("T" if (s > t) == r["positive"] else "F") + ("P" if s > t else "N")] += 1
        require(all(p[k] == v for k, v in c.items()) and p["warnings"] == c["TP"] + c["FP"]
                and c["TP"] + c["FN"] == p["positives"] and c["TN"] + c["FP"] == p["negatives"]
                and sum(c.values()) == p["n"], f"{m}/{x}/{q}: confusion counts.")
        for name, num, den in (("recall", c["TP"], c["TP"] + c["FN"]), ("precision", c["TP"], c["TP"] + c["FP"]),
                               ("specificity", c["TN"], c["TN"] + c["FP"]), ("false_positive_rate", c["FP"], c["FP"] + c["TN"]),
                               ("false_negative_rate", c["FN"], c["TP"] + c["FN"]), ("warning_rate", c["TP"] + c["FP"], p["n"])):
            require((p[name] is None) if den == 0 else (p[name] is not None and abs(p[name] - float(Fraction(num, den))) <= 1e-15),
                    f"{m}/{x}/{q}: {name}.")
        st = [s for s in point["stage"] if (s["model"], s["metric"], s["quantile"]) == (m, x, q)]
        cl = [s for s in point["cluster"] if (s["model"], s["metric"], s["quantile"]) == (m, x, q)]
        require(all(sum(s[k] for s in st) == p[k] for k in ("n", "positives", "negatives", "warnings", "TP", "FP", "TN", "FN",
                                                           "rows_equal_threshold")), f"{m}/{x}/{q}: stage counts.")
        require(sum(s["row_count"] for s in cl) == p["n"] and sum(s["warning_row_count"] for s in cl) == p["warnings"]
                and sum(s["c_to_w_row_count"] for s in cl) == p["positives"]
                and sum(s["warnings_on_c_to_w_rows"] for s in cl) == p["TP"]
                and sum(s["warnings_on_c_to_c_rows"] for s in cl) == p["FP"]
                and all(s["any_warning"] == (s["warning_row_count"] > 0) and s["any_c_to_w"] == (s["c_to_w_row_count"] > 0)
                        for s in cl), f"{m}/{x}/{q}: cluster summary.")
        stats["points"] += 1

        # literal duplication: first N_LITERAL_CHECK replicates, threshold re-estimated from the drawn references
        a = boot[(m, x, q)]
        by_cluster = {}
        for r in rows:
            by_cluster.setdefault(r["cluster"], []).append(r)
        for b in range(N_LITERAL_CHECK):
            drawn = [universe[i] for i in draws[b]]
            reference = sorted(sign[x] * ref[m][k][x] for k in drawn if k in ref[m])
            require(int(a["ref_draws"][b]) == len(reference), f"{m}/{x}/{q}: replicate {b} reference draws.")
            if not reference:
                continue
            tb, _, _, _ = type7(reference, QFRAC[q])
            require(abs(tb - a["threshold"][b]) <= 1e-12, f"{m}/{x}/{q}: replicate {b} threshold not re-estimated.")
            c = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
            for k in drawn:
                for r in by_cluster.get(k, []):
                    s = sign[x] * r["values"][x]
                    c[("T" if (s > tb) == r["positive"] else "F") + ("P" if s > tb else "N")] += 1
            require(all(int(a[k][b]) == v for k, v in c.items()), f"{m}/{x}/{q}: replicate {b} counts.")
            stats["literal_replicates"] += 1
        # reference-draw validity for all replicates from cluster membership alone
        ref_idx = {universe.index(k) for k in ref[m]}
        require([sum(1 for i in d if i in ref_idx) for d in draws.tolist()] == a["ref_draws"].tolist(),
                f"{m}/{x}/{q}: reference draws per replicate.")
        stats["validity_rows"] += 1

    # every interval re-derived from the replicate counts with its own validity rules and explicit interpolation
    minimum = cfg["minimum_reference_draws"]
    for row in intervals:
        a = boot[(row["model"], row["metric"], row["quantile"])]
        kept = []
        for b in range(cfg["bootstrap_replicates"]):
            if int(a["ref_draws"][b]) < minimum:
                continue
            tp, fp, tn, fn = (int(a[k][b]) for k in ("TP", "FP", "TN", "FN"))
            num, den = {"threshold": (float(a["threshold"][b]), 1), "recall": (tp, tp + fn), "precision": (tp, tp + fp),
                        "specificity": (tn, tn + fp), "false_positive_rate": (fp, fp + tn),
                        "false_negative_rate": (fn, tp + fn), "warning_rate": (tp + fp, tp + fp + tn + fn)}[row["statistic"]]
            if den > 0:
                kept.append(num / den)
        kept.sort()
        require(all(math.isfinite(v) for v in kept) and row["valid_replicates"] == len(kept), f"{row}: validity.")
        if len(kept) / cfg["bootstrap_replicates"] < cfg["minimum_valid_fraction"]:
            require(not row["ci_estimable"] and row["ci_lower"] is None, f"{row}: must be not estimable.")
        else:
            lo, _, _, _ = type7(kept, Fraction(1, 40))
            hi, _, _, _ = type7(kept, Fraction(39, 40))
            require(row["ci_estimable"] and abs(row["ci_lower"] - lo) <= 1e-12 and abs(row["ci_upper"] - hi) <= 1e-12,
                    f"{row['model']}/{row['metric']}/{row['quantile']}/{row['statistic']}: interval.")
        stats["intervals"] += 1
    return stats


def label_invariance(cfg: dict, rows_by_model: dict, thr: dict) -> None:
    """Thresholds must not depend on target labels: rebuild with every label inverted."""
    flipped = {m: [{**r, "positive": not r["positive"]} for r in rows] for m, rows in rows_by_model.items()}
    again = full_thresholds(cfg, build_reference(cfg, flipped))
    require(all(again[k]["threshold"] == v["threshold"] for k, v in thr.items()), "Thresholds depend on target labels.")


def unit_tests() -> None:
    require(warn(np.array([1.0, 2.0, 0.5]), 1.0).tolist() == [False, True, False], "unit: strict > rule.")
    r = rates(0, 0, 5, 2)
    require(r["precision"] is None and r["recall"] == 0.0 and r["warning_rate"] == 0.0, "unit: undefined precision.")
    require(rates(3, 1, 4, 2) == {"recall": 0.6, "precision": 0.75, "specificity": 0.8, "false_positive_rate": 0.2,
                                  "false_negative_rate": 0.4, "warning_rate": 0.4, "prevalence": 0.5}, "unit: rates.")
    xs = [float(v) for v in range(1, 18)]
    for q in (Fraction(9, 10), Fraction(19, 20)):
        require(abs(type7(xs, q)[0] - float(np.quantile(xs, float(q), method="linear"))) <= 1e-12, "unit: type 7.")


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_csv(columns: list, rows: list) -> str:
    bad = [c for c in columns if any(t in c.lower() for t in FORBIDDEN_COLUMN_TERMS)]
    require(not bad, f"Forbidden output column(s): {bad}.")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([cell(row[c]) for c in columns])
    return buffer.getvalue()


COLUMNS = {
    "clean_reference_support.csv": ["model", "scope", "sample_group_key", "family_copies", "copies_identical",
                                    "answer_tokens", "mean_generated_token_probability", "min_generated_token_probability",
                                    "mean_predictive_entropy", "max_predictive_entropy", "mean_token_nll",
                                    "evaluation_rows"],
    "threshold_values.csv": ["operating_point_order", "model", "metric", "quantile", "quantile_value", "risk_orientation",
                             "reference_n", "threshold", "interpolation_h", "interpolation_j", "interpolation_weight",
                             "lower_order_statistic", "upper_order_statistic", "lower_order_statistic_rank_from_top",
                             "upper_order_statistic_rank_from_top", "reference_exceedance_count",
                             "reference_exceedance_fraction", "rows_equal_threshold"],
    "threshold_performance.csv": ["operating_point_order", "model", "metric", "quantile", "quantile_value", "threshold",
                                  "reference_n", "n", "positives", "negatives", "prevalence", "warnings",
                                  "rows_equal_threshold", "TP", "FP", "TN", "FN", "recall", "precision",
                                  "precision_status", "specificity", "false_positive_rate", "false_negative_rate",
                                  "warning_rate"],
    "threshold_stage_counts.csv": ["model", "metric", "quantile", "stage", "stage_role", "n", "positives", "negatives",
                                   "warnings", "TP", "FP", "TN", "FN", "rows_equal_threshold"],
    "cluster_alarm_summary.csv": ["model", "metric", "quantile", "sample_group_key", "has_clean_reference", "row_count",
                                  "warning_row_count", "any_warning", "c_to_w_row_count", "any_c_to_w",
                                  "warnings_on_c_to_w_rows", "warnings_on_c_to_c_rows"],
    "threshold_bootstrap_intervals.csv": ["operating_point_order", "model", "metric", "quantile", "statistic",
                                          "point_estimate", "bootstrap_replicates", "valid_replicates",
                                          "invalid_replicates", "valid_fraction", "ci_lower", "ci_upper", "ci_estimable",
                                          "ci_status", "validity_rule", "replicates_with_rows_equal_threshold"],
}
VALIDITY_TEXT = {"threshold": ">= 5 reference draws", "recall": ">= 5 reference draws and >= 1 positive row",
                 "precision": ">= 5 reference draws and >= 1 warning",
                 "specificity": ">= 5 reference draws and >= 1 negative row",
                 "false_positive_rate": ">= 5 reference draws and >= 1 negative row",
                 "false_negative_rate": ">= 5 reference draws and >= 1 positive row",
                 "warning_rate": ">= 5 reference draws and >= 1 evaluation row"}


def build_tables(cfg: dict, rows_by_model: dict, ref: dict, thr: dict, point: dict, boot: dict) -> dict:
    support = []
    for m in cfg["models"]:
        rows = rows_by_model[m]
        for k in cfg["reference_sample_keys"][m]:
            clean = [r for r in rows if r["cluster"] == k and r["stage"] == "clean"]
            support.append({"model": m, "scope": "reference", "sample_group_key": k, "family_copies": len(clean),
                            "copies_identical": True, "answer_tokens": clean[0]["tokens"], **ref[m][k],
                            "evaluation_rows": sum(r["cluster"] == k for r in rows)})
        for k in cfg["evaluation_clusters_without_clean_reference"]["keys"][m]:
            support.append({"model": m, "scope": "evaluation_cluster_without_clean_reference", "sample_group_key": k,
                            "family_copies": 0, "copies_identical": None, "answer_tokens": None,
                            **{x: None for x in cfg["metric_order"]},
                            "evaluation_rows": sum(r["cluster"] == k for r in rows)})
    values = []
    for op in cfg["operating_points"]:
        key = (op["model"], op["metric"], op["quantile"])
        t = thr[key]
        n = t["reference_n"]
        values.append({"operating_point_order": op["order"], "model": op["model"], "metric": op["metric"],
                       "quantile": op["quantile"], "quantile_value": cfg["quantile_labels"][op["quantile"]],
                       "risk_orientation": ("-" if cfg["risk_orientation"]["signs"][op["metric"]] < 0 else "+") + "value",
                       "reference_n": n, "threshold": t["threshold"], "interpolation_h": t["h"],
                       "interpolation_j": t["j"], "interpolation_weight": t["weight"], "lower_order_statistic": t["lower"],
                       "upper_order_statistic": t["upper"], "lower_order_statistic_rank_from_top": n - t["j"],
                       "upper_order_statistic_rank_from_top": n - t["j"] - 1, "reference_exceedance_count": t["exceed"],
                       "reference_exceedance_fraction": t["exceed"] / n, "rows_equal_threshold": point["ties"][key]})
    perf = {(r["model"], r["metric"], r["quantile"]): r for r in point["perf"]}
    intervals = []
    for op in cfg["operating_points"]:
        key = (op["model"], op["metric"], op["quantile"])
        stats = bootstrap_statistics(cfg, boot[key])
        ties = int(np.sum(boot[key]["ties"] > 0))
        for name, (vals, valid) in stats.items():
            iv = interval(vals, valid, cfg)
            point_value = thr[key]["threshold"] if name == "threshold" else perf[key][name]
            intervals.append({"operating_point_order": op["order"], "model": op["model"], "metric": op["metric"],
                              "quantile": op["quantile"], "statistic": name, "point_estimate": point_value,
                              "bootstrap_replicates": cfg["bootstrap_replicates"], **iv,
                              "ci_status": "estimated" if iv["ci_estimable"] else "not estimable",
                              "validity_rule": VALIDITY_TEXT[name], "replicates_with_rows_equal_threshold": ties})
    return {"support": support, "values": values, "intervals": intervals}


def f3(v) -> str:
    return "undefined" if v is None else f"{v:.3f}"


def ci(row: dict) -> str:
    return f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]" if row["ci_estimable"] else "not estimable"


def render_results(cfg: dict, tables: dict, point: dict, events: list, checks: dict) -> str:
    M = cfg["metric_order"]
    iv = {(r["model"], r["metric"], r["quantile"], r["statistic"]): r for r in tables["intervals"]}
    val = {(r["model"], r["metric"], r["quantile"]): r for r in tables["values"]}
    perf = {(r["model"], r["metric"], r["quantile"]): r for r in point["perf"]}
    Q = list(cfg["quantile_labels"])
    L = [
        "# Phase 2D thresholds: pre-registered raw clean-reference threshold evaluation (3B / 7B)",
        "",
        "Generated by `scripts/evaluate_3b_7b_threshold_rules.py`. Exact-match based; markdown shows 3 decimals,",
        "the CSV files carry full precision.",
        "",
        "## A. Frozen methods",
        "",
        f"- Protocol commit `{PROTOCOL_COMMIT}` (Checkpoint 16B): `THRESHOLD_METHODS.md` and",
        f"  `threshold_config.json` (`{cfg['methods_version']}`), verified tracked, unmodified, identical to that commit",
        "  and in agreement with each other before any threshold was computed. Pinned Phase-2C inputs, Phase-2D",
        "  protocol, results and evaluator verified by SHA-256.",
        "- Primary one-step target only (`target_next_stage_failure`: C->W positive, C->C negative); the five raw",
        "  current-stage metrics only, risk-oriented as frozen (probabilities negated; entropy and NLL as stored).",
        "- Threshold per model x metric x quantile: `numpy.quantile(reference_risk_scores, [0.90, 0.95],",
        "  method=\"linear\")` on the model's unique clean exact-match-correct reference observations; reproduced",
        "  independently by the order-statistic formula. Warning = risk_score > threshold (strict).",
        f"- Cluster bootstrap: the frozen Phase-2D draw matrix (hash `{cfg['draw_matrix_hash']}`), B =",
        f"  {cfg['bootstrap_replicates']}; the threshold is re-estimated inside every replicate from the drawn clusters'",
        "  clean references (a cluster drawn k times contributes its reference and its evaluation rows k times).",
        "  95% percentile intervals over valid replicates; \"not estimable\" if the valid fraction is below 0.95.",
        "- Thresholds were checked to be unchanged when every target label is inverted (no label enters the rule).",
        "",
        "## B. Clean reference support",
        "",
        "| model | reference n | evaluation clusters without clean reference | evaluation rows (clean / mild + medium) |",
        "|---|---|---|---|",
    ]
    for m in cfg["models"]:
        s = cfg["support_counts"][m]
        nr = cfg["evaluation_clusters_without_clean_reference"]["keys"][m]
        L.append(f"| {m.upper()} | {cfg['reference_n'][m]} | {len(nr)} ({', '.join(f'`{k}`' for k in nr)}) | "
                 f"{s['n']} ({s['clean_rows']} / {s['mild_medium_rows']}) |")
    L += [
        "",
        "Each reference is one clean model/sample observation; its four family copies were verified identical",
        "(answer, normalized answer, correctness, token count, all five metrics) and contribute once. Clusters",
        "without a clean reference become currently correct only after a W->C recovery; their rows are",
        "evaluated. Reference keys and values: `clean_reference_support.csv`.",
        "",
        "## C. Threshold values (20 operating points)",
        "",
        "| # | model | metric | quantile | risk | threshold | 95% CI | h | x[j] (rank from top) | x[j+1] | reference exceedance | rows = threshold |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for op in cfg["operating_points"]:
        k = (op["model"], op["metric"], op["quantile"])
        v = val[k]
        L.append(f"| {op['order']} | {op['model'].upper()} | `{op['metric']}` | {op['quantile']} | {v['risk_orientation']} | "
                 f"{v['threshold']:.4f} | {ci(iv[(*k, 'threshold')])} | {v['interpolation_h']:g} | "
                 f"{v['lower_order_statistic']:.4f} ({v['lower_order_statistic_rank_from_top']}) | "
                 f"{v['upper_order_statistic']:.4f} | {v['reference_exceedance_count']}/{v['reference_n']} | "
                 f"{v['rows_equal_threshold']} |")
    L += [
        "",
        "Thresholds are on the risk scale (probability thresholds are negated probabilities). Reference",
        "exceedance matches the frozen structural expectation for every operating point (3B 2/17 and 1/17;",
        f"7B 2/14 and 1/14). Evaluation rows exactly equal to their threshold, summed over all 20 operating",
        f"points: {sum(v['rows_equal_threshold'] for v in tables['values'])}.",
        "",
        "## D. Row-level performance (primary one-step target)",
        "",
        "Recall = TP/(TP+FN); precision = TP/(TP+FP) (undefined with no warnings); specificity = TN/(TN+FP);",
        "FPR = FP/(FP+TN); FNR = FN/(TP+FN); warning rate = (TP+FP)/n. A false alarm is a warning on a C->C row.",
        "",
        "| # | model | metric | quantile | n / pos / neg | warnings | TP | FP | TN | FN | recall [95% CI] | precision [95% CI] | specificity | FPR [95% CI] | FNR | warning rate [95% CI] | prevalence |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for op in cfg["operating_points"]:
        k = (op["model"], op["metric"], op["quantile"])
        p = perf[k]
        L.append(f"| {op['order']} | {op['model'].upper()} | `{op['metric']}` | {op['quantile']} | "
                 f"{p['n']} / {p['positives']} / {p['negatives']} | {p['warnings']} | {p['TP']} | {p['FP']} | {p['TN']} | "
                 f"{p['FN']} | {f3(p['recall'])} {ci(iv[(*k, 'recall')])} | {f3(p['precision'])} {ci(iv[(*k, 'precision')])} | "
                 f"{f3(p['specificity'])} | {f3(p['false_positive_rate'])} {ci(iv[(*k, 'false_positive_rate')])} | "
                 f"{f3(p['false_negative_rate'])} | {f3(p['warning_rate'])} {ci(iv[(*k, 'warning_rate')])} | "
                 f"{f3(p['prevalence'])} |")
    L += ["", "OBSERVATION (all 20 pre-specified operating points reported; neither quantile is singled out):", ""]
    for m in cfg["models"]:
        for q in Q:
            ps = [perf[(m, x, q)] for x in M]
            L.append(f"- {m.upper()} {q}: TP {min(p['TP'] for p in ps)}-{max(p['TP'] for p in ps)} of "
                     f"{ps[0]['positives']} C->W rows (recall {min(p['recall'] for p in ps):.3f}-"
                     f"{max(p['recall'] for p in ps):.3f}); FP {min(p['FP'] for p in ps)}-{max(p['FP'] for p in ps)} of "
                     f"{ps[0]['negatives']} C->C rows (FPR {min(p['false_positive_rate'] for p in ps):.3f}-"
                     f"{max(p['false_positive_rate'] for p in ps):.3f}); warnings {min(p['warnings'] for p in ps)}-"
                     f"{max(p['warnings'] for p in ps)} of {ps[0]['n']} rows.")
    L += [
        "",
        "Known redundancy: for single-token answers mean probability = min probability and mean entropy = max",
        "entropy, so agreement between these paired metrics is not independent confirmation.",
        "",
        "## E. Stage-specific descriptive counts",
        "",
        "Same model-level threshold at every stage. CLEAN: the reference observations are also evaluated here",
        "(each four times, once per family), so clean-stage warnings are partly determined by the reference",
        "construction. MILD + MEDIUM: corrupted-stage rows not used to construct the clean reference.",
        "",
        "Clean versus corrupted (mild + medium) summary, TP / FP / TN / FN:",
        "",
        "| model | metric | quantile | clean | mild + medium |",
        "|---|---|---|---|---|",
    ]
    for op in cfg["operating_points"]:
        st = [s for s in point["stage"] if (s["model"], s["metric"], s["quantile"]) == (op["model"], op["metric"], op["quantile"])]
        part = lambda stages: " / ".join(str(sum(s[f] for s in st if s["stage"] in stages)) for f in ("TP", "FP", "TN", "FN"))
        L.append(f"| {op['model'].upper()} | `{op['metric']}` | {op['quantile']} | {part(['clean'])} | "
                 f"{part(['mild', 'medium'])} |")
    L += [
        "",
        "Per stage:",
        "",
        "| model | metric | quantile | stage | n / pos / neg | warnings | TP | FP | TN | FN |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in point["stage"]:
        L.append(f"| {s['model'].upper()} | `{s['metric']}` | {s['quantile']} | {s['stage']} | {s['n']} / {s['positives']} / "
                 f"{s['negatives']} | {s['warnings']} | {s['TP']} | {s['FP']} | {s['TN']} | {s['FN']} |")
    L += [
        "",
        "## F. Sample-cluster alarm co-occurrence",
        "",
        "Clusters = `sample_group_key` values with eligible rows (3B 18, 7B 17). Descriptive co-occurrence only: a",
        "warning and a C->W in the same cluster need not be in the same row. No cluster-level precision or",
        "recall is defined. Per-cluster detail: `cluster_alarm_summary.csv`.",
        "",
        "| model | metric | quantile | warning & C->W | warning & no C->W | no warning & C->W | no warning & no C->W |",
        "|---|---|---|---|---|---|---|",
    ]
    for op in cfg["operating_points"]:
        cl = [c for c in point["cluster"] if (c["model"], c["metric"], c["quantile"]) == (op["model"], op["metric"], op["quantile"])]
        cnt = lambda a, b: sum(c["any_warning"] == a and c["any_c_to_w"] == b for c in cl)
        L.append(f"| {op['model'].upper()} | `{op['metric']}` | {op['quantile']} | {cnt(True, True)} | {cnt(True, False)} | "
                 f"{cnt(False, True)} | {cnt(False, False)} |")
    lowest = min(tables["intervals"], key=lambda r: r["valid_fraction"])
    L += [
        "",
        "## G. Bootstrap intervals and validity",
        "",
        f"All {len(tables['intervals'])} intervals (20 operating points x 7 statistics) with valid / invalid replicate counts",
        "are in `threshold_bootstrap_intervals.csv`. Validity: every statistic needs >= 5 reference draws; recall",
        "and FNR >= 1 positive; specificity and FPR >= 1 negative; precision >= 1 warning.",
        "",
        f"- Lowest valid fraction: {lowest['valid_fraction']:.4f} ({lowest['model'].upper()} `{lowest['metric']}` "
        f"{lowest['quantile']} {lowest['statistic']}); intervals not estimable: "
        f"{sum(not r['ci_estimable'] for r in tables['intervals'])}.",
        "- Because the threshold is re-estimated from as few as 5 reference draws, the intervals include threshold",
        "  estimation uncertainty and are wide. With 20 clusters, percentile intervals may have less than nominal",
        "  coverage.",
        "- In replicates where a reference cluster is drawn more than once, the replicate threshold can coincide",
        "  with a reference value; the strict > rule then leaves those rows without a warning",
        "  (`replicates_with_rows_equal_threshold`).",
        "",
        "## H. 7B long-answer exact-match caveat",
        "",
        f"\"{CAVEAT}\"",
        "",
    ]
    for m in ("7b", "3b"):
        e = [x for x in events if x["model"] == m]
        L.append(f"- {m.upper()}: {sum(int(x['failure_num_non_special_answer_tokens']) >= 5 for x in e)} / {len(e)} C->W "
                 "events have 5+ token destination responses.")
    L += [
        "",
        "No events were removed or relabelled and no short-answer-only threshold result was computed. The 7B",
        "clean references are short correct answers, whereas most 7B failures are transitions to long responses.",
        "",
        "## I. Limitations",
        "",
        "- Tiny clean reference sets (3B 17, 7B 14): q90 lies between the third- and second-largest reference",
        "  values and q95 between the second-largest value and the maximum, so q95 depends heavily on the upper",
        "  extremes; nominal 90% / 95% do not correspond to 10% / 5% reference exceedance (2/17, 1/17, 2/14, 1/14).",
        "- Clean-stage evaluation is partly in-sample: the reference observations are among the clean rows.",
        "- Mild + medium rows are the corrupted-stage portion not used to construct the reference distribution.",
        "- Few positive failures (3B 17, 7B 19; each in 9 sample clusters) and 20 clustered samples.",
        "- The models have different eligible rows, prevalence (3B 17/198, 7B 19/162), reference sets and actual",
        "  exceedance levels; results are shown side by side only, with no paired differences and no ranking.",
        "- Exact-match target; 7B failure composition as in Section H.",
        "",
        "## J. Interpretation boundary",
        "",
        "This is a sensitivity analysis at two pre-specified clean-reference operating points, not an optimized",
        "or deployed warning system. No threshold was tuned against target labels, no other quantile or `>=`",
        "rule was evaluated, and no delta, future-target, EWMA, CUSUM or persistence rule was computed. These",
        "results do not establish an operational detector and do not rank the models.",
        "",
        "## Validation",
        "",
        "- Protocol, pins, draw-matrix hash, reference keys (re-derived from Phase-2A with identical family",
        "  copies), supports, frozen interpolation positions and reference exceedances verified before evaluation.",
        f"- Independent path: {checks['points']} operating points re-computed by explicit loops (thresholds by the",
        "  order-statistic formula, confusion counts, exact-fraction rates, stage and cluster reconciliation);",
        f"  {checks['literal_replicates']} bootstrap replicates re-computed by literal cluster duplication with the",
        f"  threshold re-estimated from the drawn references; reference draws re-derived for all replicates;",
        f"  {checks['intervals']} intervals re-derived by explicit order-statistic interpolation.",
        "- `python scripts/evaluate_3b_7b_threshold_rules.py --check` reproduces every output byte-identically.",
        "",
    ]
    text = "\n".join(L)
    require(CAVEAT in text, "Results document lacks the frozen long-answer caveat.")
    hits = [w for w in FORBIDDEN_RESULT_WORDS if re.search(w, text, flags=re.I)]
    require(not hits, f"Forbidden wording in results document: {hits}.")
    return text


def main() -> None:
    args = parse_args()
    require(Path.cwd().samefile(REPO_ROOT), f"Run from the repository root ({REPO_ROOT}).")
    unit_tests()
    cfg, methods = load_protocol()
    check_protocol_agreement(cfg, methods)
    inputs = load_inputs(cfg)
    rows_by_model = evaluation_rows(cfg, inputs["one_step"])
    ref = build_reference(cfg, rows_by_model)
    verify_reference(cfg, ref, rows_by_model, inputs["long"])
    draws = draw_matrix(cfg)
    require({r["draw_matrix_sha256"] for r in inputs["bootstrap_validity"]} == {cfg["draw_matrix_hash"]},
            "Draw-matrix hash differs from the Phase-2D evaluator's recorded hash.")
    la = cfg["long_answer_counts"]
    for m in cfg["models"]:
        e = [x for x in inputs["events"] if x["model"] == m]
        require([len(e), sum(int(x["failure_num_non_special_answer_tokens"]) >= 5 for x in e)]
                == [la[m]["c_to_w_events"], la[m]["with_5plus_token_failure_response"]], f"{m}: long-answer counts.")
    # ---- all integrity gates passed; thresholds are computed only below this line ----
    thr = full_thresholds(cfg, ref)
    label_invariance(cfg, rows_by_model, thr)
    point = point_evaluation(cfg, rows_by_model, thr, ref)
    boot = bootstrap(cfg, rows_by_model, ref, draws)
    tables = build_tables(cfg, rows_by_model, ref, thr, point, boot)
    checks = independent_checks(cfg, rows_by_model, ref, thr, point, boot, draws, tables["intervals"])
    texts = {
        "clean_reference_support.csv": render_csv(COLUMNS["clean_reference_support.csv"], tables["support"]),
        "threshold_values.csv": render_csv(COLUMNS["threshold_values.csv"], tables["values"]),
        "threshold_performance.csv": render_csv(COLUMNS["threshold_performance.csv"], point["perf"]),
        "threshold_stage_counts.csv": render_csv(COLUMNS["threshold_stage_counts.csv"], point["stage"]),
        "cluster_alarm_summary.csv": render_csv(COLUMNS["cluster_alarm_summary.csv"], point["cluster"]),
        "threshold_bootstrap_intervals.csv": render_csv(COLUMNS["threshold_bootstrap_intervals.csv"], tables["intervals"]),
    }
    texts["THRESHOLD_RESULTS.md"] = render_results(cfg, tables, point, inputs["events"], checks)
    require(sorted(texts) == sorted(OUTPUT_FILES) == sorted(cfg["planned_outputs"]["files"]), "Output set.")

    out_dir = REPO_ROOT / OUT_DIR
    allowed = set(OUTPUT_FILES) | set(PROTOCOL_SHA256)
    existing = {p.name for p in out_dir.iterdir()}
    if args.check:
        require(existing == allowed, f"Output file set differs: {sorted(existing ^ allowed)}.")
        for name, text in texts.items():
            on_disk = (out_dir / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            require(on_disk == text, f"{OUT_DIR / name} differs from a fresh evaluation.")
        print(f"CHECK OK: {len(texts)} outputs equal a fresh evaluation.")
    else:
        require(existing <= allowed, f"Unexpected files in {OUT_DIR}: {sorted(existing - allowed)}.")
        for name, text in texts.items():
            with open(out_dir / name, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        print(f"Wrote {len(texts)} files to {OUT_DIR.as_posix()}/")
    print("operating_points={} literal_replicates={} intervals={}".format(
        checks["points"], checks["literal_replicates"], checks["intervals"]))


if __name__ == "__main__":
    try:
        main()
    except ThresholdError as exc:
        print(f"THRESHOLD EVALUATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
