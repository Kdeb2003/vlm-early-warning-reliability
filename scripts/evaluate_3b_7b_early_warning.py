"""Phase 2D: threshold-free early-warning evaluation of 3B / 7B uncertainty signals.

Implements the protocol pre-registered in commit 67e77e9 (Checkpoint 15B):
    results/3b_7b_comparison/phase2d_warning/evaluation_config.json   (machine-readable spec)
    results/3b_7b_comparison/phase2d_warning/PHASE2D_METHODS.md       (human-readable protocol)
Both must be tracked, unmodified and byte-identical to the 15B versions, and must agree.

Reads the committed Phase-2C opportunity tables (SHA-256 as recorded in PHASE2C_VALIDATION.md)
and, for independent re-derivation of targets and predictors, the Phase-2A trajectory_long.csv.
Writes to results/3b_7b_comparison/phase2d_warning/:

    stage_support.csv                         support + stage-support decision per analysis/model
    signal_performance.csv                    AUROC / AUPRC point estimates per analysis/model/metric
    cluster_bootstrap_intervals.csv           95% cluster-bootstrap percentile intervals
    bootstrap_validity.csv                    valid / invalid replicate counts
    cross_model_performance_differences.csv   paired 7B - 3B differences (same draws)
    long_answer_composition.csv               5+ token failure-response composition
    PHASE2D_RESULTS.md

Every rule (targets, populations, orientation, support rule, seed, B, interval) is read from the
config; nothing is chosen from observed performance. AUROC is never flipped. Threshold-free only:
no threshold, precision/recall at a threshold, false-alarm rate, risk coverage, EWMA or CUSUM.

Run from the repository root:
    python scripts/evaluate_3b_7b_early_warning.py [--check]
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path("results/3b_7b_comparison/phase2d_warning")
CONFIG = OUT_DIR / "evaluation_config.json"
METHODS = OUT_DIR / "PHASE2D_METHODS.md"
PROTOCOL_COMMIT = "67e77e93eb1fe80a8fa5010f0af9910cf9fcbd28"
PROTOCOL_SHA256 = {
    "PHASE2D_METHODS.md": "b54314fcad9e0a32460eb3f869c69b0939a06741fc6145e3599f5455dee0db3f",
    "evaluation_config.json": "96309abd5f500386c35389c2044e0ae15bb747c6c5d449004f2b15115f246427",
}
TRAJ_DIR = Path("results/3b_7b_comparison/trajectories")
TABLES = {"one_step": "one_step_opportunities.csv", "future": "future_failure_opportunities.csv"}
LABELS = {"one_step": "target_next_stage_failure", "future": "target_future_c_to_w"}
STAGES = ["clean", "mild", "medium", "severe"]
STATISTICS = ["AUROC", "AUPRC"]
CAVEAT = ("Under the frozen exact-match protocol, most 7B failure events coincide with a transition to a "
          "5+ token response.")
FORBIDDEN_COLUMN_TERMS = ["threshold", "precision", "recall", "specificity", "sensitivity", "alarm", "missed",
                          "youden", "coverage", "ewma", "cusum", "p_value", "pvalue"]
FORBIDDEN_RESULT_WORDS = [r"\bbetter\b", r"\bsuperior\b", r"\bbest\b", r"\bworse\b", r"\boutperform", r"\bsafe\b",
                          r"\bunsafe\b", r"formatting error", r"semantically correct", r"\bproves?\b", r"\bguarantee",
                          r"\bp\s*[<=]\s*0?\.\d", r"\bsignifican"]
N_LITERAL_CHECK = 40  # replicates per estimate re-computed by literal row duplication

OUTPUT_FILES = ["stage_support.csv", "signal_performance.csv", "cluster_bootstrap_intervals.csv",
                "bootstrap_validity.csv", "cross_model_performance_differences.csv",
                "long_answer_composition.csv", "PHASE2D_RESULTS.md"]


class EvaluationError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EvaluationError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="Re-evaluate in memory and require the existing outputs to be identical; write nothing.")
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recorded_hashes(report: str) -> dict:
    return dict(re.findall(r"^\| `([a-z_]+\.csv)` \| \d+ \| `([0-9a-f]{64})` \|$", report, flags=re.M))


def load_protocol() -> tuple:
    texts = {}
    for name, pinned in PROTOCOL_SHA256.items():
        text = committed_text(OUT_DIR / name)
        require(sha256_text(text) == pinned, f"{name} SHA-256 differs from the Checkpoint-15B protocol.")
        frozen = git("show", f"{PROTOCOL_COMMIT}:{(OUT_DIR / name).as_posix()}")
        require(frozen == text, f"{name} differs from its version in protocol commit {PROTOCOL_COMMIT[:7]}.")
        texts[name] = text
    cfg = json.loads(texts["evaluation_config.json"])
    require(json.dumps(cfg, indent=2, ensure_ascii=True) + "\n" == texts["evaluation_config.json"],
            "evaluation_config.json is not in canonical form.")
    return cfg, texts["PHASE2D_METHODS.md"]


def check_protocol_agreement(cfg: dict, md: str) -> None:
    """The methods document and the config must state the same frozen protocol."""
    phrases = [f"Seed **{cfg['bootstrap_seed']}**", f"**B = {cfg['bootstrap_replicates']}**",
               f"confidence level {cfg['confidence_level']}",
               f"valid_replicates / {cfg['bootstrap_replicates']} < {cfg['minimum_valid_fraction']}",
               f"`numpy.random.Generator(numpy.random.PCG64({cfg['bootstrap_seed']})).integers(0, "
               f"{cfg['cluster_universe_size']}, size=({cfg['bootstrap_replicates']}, {cfg['cluster_universe_size']}))`",
               "**7B - 3B**", f'> "{cfg["long_answer_counts"]["caveat_wording"]}"',
               "positive rows >= {min_positive_rows}, negative rows >= {min_negative_rows},\npositive sample clusters "
               ">= {min_positive_clusters}".format(**cfg["stage_support_rule"])]
    missing = [p for p in phrases if p not in md]
    require(not missing, f"Methods/config disagree on: {missing}.")
    require(cfg["long_answer_counts"]["caveat_wording"] == CAVEAT, "Caveat wording differs from the frozen text.")
    require(cfg["paired_difference_orientation"] == "7B_minus_3B" and cfg["threshold_free_first"] is True,
            "Config paired orientation / threshold-free flag.")
    order = [md.index(f"{i}. `{m}`") for i, m in enumerate(cfg["metric_order"], 1)]
    require(order == sorted(order), "Metric order differs between methods and config.")

    rows = re.findall(r"^\| (raw|delta_from_clean|delta_from_previous) \| `(pred_[a-z_]+)` \| ([+-])(value|delta) \|$",
                      md, flags=re.M)
    table = {(f, c): (1 if s == "+" else -1) for f, c, s, _ in rows}
    spec = {(f, v["source_column"]): v["sign"] for f in ("raw", "delta_from_clean", "delta_from_previous")
            for v in cfg["risk_orientation"][f].values()}
    require(len(rows) == 15 and table == spec, "Risk-orientation table differs between methods and config.")

    plan = re.findall(r"^\| ([A-Z]\d[\w-]*) \| (primary|secondary) \| (one_step|future) \| ([a-z_]+) \| ([a-z_]+) \(",
                      md, flags=re.M)
    require(plan == [(p["id"], p["tier"], p["target"], p["signal_family"], p["population"]) for p in cfg["analysis_plan"]],
            "Analysis plan differs between methods and config.")

    sup = re.findall(r"^\| ([a-z_]+) \| [a-z+]+ \| (3B|7B) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| "
                     r"(met|NOT met: support only) \|$", md, flags=re.M)
    require(len(sup) == 20, "Methods support tables incomplete.")
    for i, (pop, model, *vals, rule) in enumerate(sup):
        s = cfg["structural_support"]["one_step" if i < 10 else "future"][pop][model.lower()]
        require([int(v) for v in vals] == [s[k] for k in ("n", "positive", "negative", "eligible_clusters",
                                                           "positive_clusters",
                                                           "positives_with_5plus_token_failure_response")]
                and (rule == "met") == s["support_rule_met"], f"Methods support row {pop}/{model} differs from config.")
    uni = re.findall(r"^\| (\d+) \| `([0-9]+/[0-9]+)` \| (?:yes|no) \| (?:yes|no) \|$", md, flags=re.M)
    require([(int(i), k) for i, k in uni] == list(enumerate(cfg["cluster_universe"])),
            "Cluster universe differs between methods and config.")


def load_inputs(cfg: dict) -> tuple:
    p2c = Path(cfg["inputs"]["directory"])
    recorded = recorded_hashes(committed_text(Path(cfg["inputs"]["hash_source"])))
    tables = {}
    for name, spec in cfg["inputs"]["files"].items():
        text = committed_text(p2c / name)
        digest = sha256_text(text)
        require(recorded.get(name) == digest == spec["sha256_lf_bytes"],
                f"{name} SHA-256 {digest} != PHASE2C_VALIDATION.md / config.")
        rows = list(csv.DictReader(io.StringIO(text)))  # every cell a str: IDs keep leading zeros
        require(len(rows) == spec["rows"], f"{name}: {len(rows)} rows != {spec['rows']}.")
        tables[name] = rows
    long_text = committed_text(TRAJ_DIR / "trajectory_long.csv")
    require(recorded_hashes(committed_text(TRAJ_DIR / "TRAJECTORY_VALIDATION.md")).get("trajectory_long.csv")
            == sha256_text(long_text), "trajectory_long.csv SHA-256 != TRAJECTORY_VALIDATION.md.")
    return tables, list(csv.DictReader(io.StringIO(long_text)))


def parse_float(value: str) -> float:
    number = float(value)
    require(math.isfinite(number) and repr(number) == value, f"Metric {value!r} is non-finite or does not round-trip.")
    return number


# --------------------------------------------------------------------------
# Integrity gates (before any performance is computed)
# --------------------------------------------------------------------------

def pred_columns(cfg: dict) -> dict:
    """(family, metric) -> source column, from the config orientation block."""
    return {(f, m): v["source_column"] for f in ("raw", "delta_from_clean", "delta_from_previous")
            for m, v in cfg["risk_orientation"][f].items()}


def verify_inputs(cfg: dict, tables: dict, long_rows: list) -> None:
    metrics = cfg["metric_order"]
    whitelist = sorted(pred_columns(cfg).values())
    stages = {}
    for r in long_rows:
        stages.setdefault(r["trajectory_key"], {})[r["stage"]] = r
    require(len(stages) == 160 and all(list(s) == STAGES for s in stages.values()), "Phase-2A trajectories.")

    derived = {"one_step": {}, "future": {}}
    for key, st in stages.items():
        ok = [st[s]["is_correct"] == "True" for s in STAGES]
        for i in range(3):
            if not ok[i]:
                continue
            derived["one_step"][f"{key}/{STAGES[i]}->{STAGES[i + 1]}"] = (key, STAGES[i], not ok[i + 1])
            later = [j for j in range(i + 1, 4) if ok[j - 1] and not ok[j]]
            derived["future"][f"{key}/{STAGES[i]}"] = (key, STAGES[i], bool(later))

    for target, name in TABLES.items():
        rows = tables[name]
        require(sorted(c for c in rows[0] if c.startswith("pred_")) == whitelist,
                f"{name}: predictor columns differ from the 15-column whitelist.")
        require(not any(c.startswith("pred_") and any(t in c for t in ("correct", "target", "event", "failure"))
                        for c in rows[0]), f"{name}: label-derived predictor column.")
        got = {}
        for r in rows:
            require(r["ctx_image_id"].isdigit() and r["ctx_question_id"].isdigit()
                    and r["ctx_sample_group_key"] == f"{r['ctx_image_id']}/{r['ctx_question_id']}",
                    f"{name}: ID / sample_group_key.")
            require(r[LABELS[target]] in ("True", "False"), f"{name}: label {r[LABELS[target]]!r}.")
            got[r["opportunity_key"]] = (r["ctx_trajectory_key"], r["ctx_current_stage"], r[LABELS[target]] == "True")
            if target == "one_step":
                require(r["event_transition_type"] == ("C->W" if r[LABELS[target]] == "True" else "C->C"),
                        f"{name}: label / transition type.")
            # prefix-only predictors: equal to the Phase-2A value at the current stage and to arithmetic on the
            # current and earlier stages only
            st = stages[r["ctx_trajectory_key"]]
            i = STAGES.index(r["ctx_current_stage"])
            cur, clean = st[STAGES[i]], st["clean"]
            for m in metrics:
                raw = parse_float(r[f"pred_{m}"])
                require(raw == parse_float(cur[m]), f"{name}: pred_{m} is not the current-stage value.")
                dc = parse_float(r[f"pred_{m}_delta_from_clean"])
                require(dc == parse_float(cur[m]) - parse_float(clean[m]) == parse_float(cur[f"delta_{m}_from_clean"]),
                        f"{name}: pred_{m}_delta_from_clean is not current - clean.")
                if i == 0:
                    require(r[f"pred_{m}_delta_from_previous"] == "", f"{name}: clean delta_from_previous imputed.")
                else:
                    dp = parse_float(r[f"pred_{m}_delta_from_previous"])
                    require(dp == parse_float(cur[m]) - parse_float(st[STAGES[i - 1]][m])
                            == parse_float(cur[f"delta_{m}_from_previous"]),
                            f"{name}: pred_{m}_delta_from_previous is not current - previous.")
                    if i == 1:
                        require(dp == dc, f"{name}: mild delta_from_previous != delta_from_clean.")
        require(got == derived[target], f"{name}: population / labels differ from the Phase-2A re-derivation.")

    by_traj = {t: {(r["ctx_trajectory_key"]): r for r in tables[n] if r["ctx_current_stage"] == "medium"}
               for t, n in TABLES.items()}
    require(set(by_traj["one_step"]) == set(by_traj["future"]) and all(
        by_traj["one_step"][k][LABELS["one_step"]] == by_traj["future"][k][LABELS["future"]]
        and all(by_traj["one_step"][k][c] == by_traj["future"][k][c] for c in whitelist) for k in by_traj["one_step"]),
        "Future target at medium does not reproduce the one-step medium population/labels/predictors.")

    universe = sorted({f"{r['image_id']}/{r['question_id']}" for r in long_rows})
    require(cfg["cluster_universe"] == universe == sorted(cfg["cluster_universe"])
            and len(universe) == cfg["cluster_universe_size"], "Cluster universe differs from the frozen 20 samples.")
    for m in cfg["models"]:
        keys = {r["ctx_sample_group_key"] for r in tables[TABLES["one_step"]] if r["ctx_model"] == m}
        require(len(keys) == cfg["eligible_cluster_counts"][m]
                and sorted(set(universe) - keys) == cfg["clusters_without_eligible_rows"][m], f"{m}: eligible clusters.")

    for f in ("raw", "delta_from_clean", "delta_from_previous"):
        for m in metrics:
            require(cfg["risk_orientation"][f][m]["sign"] == (-1 if "probability" in m else 1),
                    f"Risk orientation {f}/{m} contradicts the pre-registered direction.")
    require(cfg["risk_orientation"]["raw_same_rows_comparator"] == "identical to raw"
            and cfg["risk_orientation"]["flip_auroc_after_calculation"] is False, "Comparator / flip rule.")


# --------------------------------------------------------------------------
# Populations
# --------------------------------------------------------------------------

def orientation(cfg: dict, family: str, metric: str) -> tuple:
    source = "raw" if family == "raw_same_rows_comparator" else family
    spec = cfg["risk_orientation"][source][metric]
    return spec["source_column"], spec["sign"]


def population(cfg: dict, tables: dict, events: list, plan: dict, model: str) -> dict:
    target = plan["target"]
    rows = [r for r in tables[target] if r["ctx_model"] == model and r["ctx_current_stage"] in plan["stages"]]
    family_stages = cfg["signal_families"]["raw" if plan["signal_family"] == "raw" else plan["signal_family"]]["eligible_stages"]
    require(set(plan["stages"]) <= set(family_stages), f"{plan['id']}: population outside the family's eligible stages.")
    labels = np.array([r[LABELS[target]] == "True" for r in rows])
    clusters = [r["ctx_sample_group_key"] for r in rows]
    five = {(e["trajectory_key"], e["failure_stage"]): e["failure_is_5plus_tokens"] == "True" for e in events}
    stage_col = "event_next_stage" if target == "one_step" else "event_next_failure_stage"
    pos_rows = [r for r, y in zip(rows, labels) if y]
    support = {"n": len(rows), "positive": int(labels.sum()), "negative": int((~labels).sum()),
               "eligible_clusters": len(set(clusters)),
               "positive_clusters": len({c for c, y in zip(clusters, labels) if y}),
               "positives_with_5plus_token_failure_response":
                   sum(five[(r["ctx_trajectory_key"], r[stage_col])] for r in pos_rows)}
    rule = cfg["stage_support_rule"]
    support["support_rule_met"] = (support["positive"] >= rule["min_positive_rows"]
                                   and support["negative"] >= rule["min_negative_rows"]
                                   and support["positive_clusters"] >= rule["min_positive_clusters"])
    require(support == cfg["structural_support"][target][plan["population"]][model],
            f"{plan['id']}/{model}: support differs from the frozen structural support.")
    scores = {}
    for m in cfg["metric_order"]:
        column, sign = orientation(cfg, plan["signal_family"], m)
        require(all(r[column] != "" for r in rows), f"{plan['id']}/{model}: missing {column} in population.")
        scores[m] = sign * np.array([float(r[column]) for r in rows])
    index = {k: i for i, k in enumerate(cfg["cluster_universe"])}
    return {"rows": rows, "labels": labels, "clusters": clusters,
            "cluster_index": np.array([index[c] for c in clusters], dtype=np.int64),
            "scores": scores, "support": support}


# --------------------------------------------------------------------------
# Statistics (weighted form: a cluster drawn k times = its rows with weight k)
# --------------------------------------------------------------------------

def auroc_auprc(score: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> tuple:
    """AUROC (Mann-Whitney, ties 0.5) and AP (step function, tied scores grouped) for each weight row.

    weights: (R, n) non-negative multiplicities. Returns (auroc, auprc, valid), each shape (R,).
    """
    order = np.argsort(score, kind="stable")
    s, y, w = score[order], labels[order], weights[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])          # tied scores grouped, ascending
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * ~y, starts, axis=1)
    wp, wn = pos.sum(axis=1), neg.sum(axis=1)
    valid = (wp > 0) & (wn > 0)
    neg_below = np.cumsum(neg, axis=1) - neg
    with np.errstate(invalid="ignore", divide="ignore"):
        auroc = (pos * (neg_below + 0.5 * neg)).sum(axis=1) / (wp * wn)
        tp = np.cumsum(pos[:, ::-1], axis=1)
        fp = np.cumsum(neg[:, ::-1], axis=1)
        precision_at = np.where(pos[:, ::-1] > 0, tp / np.maximum(tp + fp, 1e-300), 0.0)
        auprc = (pos[:, ::-1] * precision_at).sum(axis=1) / wp
    return np.where(valid, auroc, np.nan), np.where(valid, auprc, np.nan), valid


def draw_matrix(cfg: dict) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"]))
    return rng.integers(0, cfg["cluster_universe_size"], size=(cfg["bootstrap_replicates"], cfg["cluster_universe_size"]))


def matrix_sha256(draws: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(draws, dtype="<i8").tobytes()).hexdigest()


def interval(values: np.ndarray, valid: np.ndarray, cfg: dict) -> dict:
    n_valid = int(valid.sum())
    fraction = n_valid / cfg["bootstrap_replicates"]
    out = {"valid_replicates": n_valid, "invalid_replicates": cfg["bootstrap_replicates"] - n_valid,
           "valid_fraction": fraction, "ci_lower": None, "ci_upper": None,
           "ci_estimable": fraction >= cfg["minimum_valid_fraction"]}
    if out["ci_estimable"]:
        tail = 100 * (1 - cfg["confidence_level"]) / 2
        lo, hi = np.percentile(values[valid], [tail, 100 - tail], method="linear")
        out["ci_lower"], out["ci_upper"] = float(lo), float(hi)
    return out


def evaluate(cfg: dict, tables: dict, events: list, draws: np.ndarray) -> dict:
    counts = np.zeros((draws.shape[0], cfg["cluster_universe_size"]), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(draws.shape[0]), draws.shape[1]), draws.ravel()), 1.0)
    pops, results, boot, validity = {}, {}, {}, {}
    for plan in cfg["analysis_plan"]:
        for model in cfg["models"]:
            pop = population(cfg, tables, events, plan, model)
            pops[(plan["id"], model)] = pop
            weights = counts[:, pop["cluster_index"]]
            ones = np.ones((1, len(pop["labels"])))
            estimated = pop["support"]["support_rule_met"]
            per_metric_valid = []
            for m in cfg["metric_order"]:
                key = (plan["id"], model, m)
                boot[key] = {"draws_sha256": matrix_sha256(draws)}
                a_b, p_b, v_b = auroc_auprc(pop["scores"][m], pop["labels"], weights)
                per_metric_valid.append(v_b)
                if estimated:
                    a, p, _ = auroc_auprc(pop["scores"][m], pop["labels"], ones)
                    results[key] = {"AUROC": float(a[0]), "AUPRC": float(p[0])}
                    boot[key].update({"AUROC": (a_b, v_b), "AUPRC": (p_b, v_b)})
                else:
                    results[key] = None
            require(all(np.array_equal(v, per_metric_valid[0]) for v in per_metric_valid),
                    f"{plan['id']}/{model}: replicate validity differs across metrics.")
            validity[(plan["id"], model)] = per_metric_valid[0]
    return {"pops": pops, "results": results, "boot": boot, "validity": validity, "counts": counts}


# --------------------------------------------------------------------------
# Independent checks (separate code path: pairwise Mann-Whitney, threshold loop, literal row duplication)
# --------------------------------------------------------------------------

def mann_whitney(pos: list, neg: list) -> float:
    greater = sum(1 for p in pos for q in neg if p > q)
    ties = sum(1 for p in pos for q in neg if p == q)
    return (greater + 0.5 * ties) / (len(pos) * len(neg))


def average_precision_loop(scores: list, labels: list) -> float:
    total_pos = sum(labels)
    ap, tp, fp = 0.0, 0, 0
    for _, grp in itertools.groupby(sorted(zip(scores, labels), key=lambda x: -x[0]), key=lambda x: x[0]):
        hits = [y for _, y in grp]
        tp += sum(hits)
        fp += len(hits) - sum(hits)
        ap += (sum(hits) / total_pos) * (tp / (tp + fp))
    return ap


def independent_checks(cfg: dict, tables: dict, ev: dict, draws: np.ndarray) -> dict:
    stats = {"point_checked": 0, "replicates_checked": 0, "validity_checked": 0}
    rng = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"]))
    fresh = rng.integers(0, len(cfg["cluster_universe"]), size=(cfg["bootstrap_replicates"], len(cfg["cluster_universe"])))
    fresh_sha = hashlib.sha256(fresh.astype("<i8").tobytes()).hexdigest()
    require(np.array_equal(fresh, draws) and all(b["draws_sha256"] == fresh_sha for b in ev["boot"].values()),
            "A bootstrap draw matrix differs from the single frozen matrix.")
    rule = cfg["stage_support_rule"]
    for plan in cfg["analysis_plan"]:
        delta = plan["signal_family"].startswith("delta")
        for model in cfg["models"]:
            rows = [r for r in tables[plan["target"]]
                    if r["ctx_model"] == model and r["ctx_current_stage"] in plan["stages"]]
            require(not (delta or plan["signal_family"] == "raw_same_rows_comparator")
                    or all(r["ctx_current_stage"] in ("mild", "medium") for r in rows), "Clean row in a delta population.")
            y = [r[LABELS[plan["target"]]] == "True" for r in rows]
            groups = [r["ctx_sample_group_key"] for r in rows]
            n_pos, n_pos_cl = sum(y), len({g for g, t in zip(groups, y) if t})
            supported = n_pos >= rule["min_positive_rows"] and len(y) - n_pos >= rule["min_negative_rows"] \
                and n_pos_cl >= rule["min_positive_clusters"]
            if plan["target"] == "one_step" and plan["stages"] == ["clean"]:
                require(not supported, "One-step clean must not meet the support rule.")
            # replicate validity from cluster membership alone
            pos_cl = {cfg["cluster_universe"].index(g) for g, t in zip(groups, y) if t}
            neg_cl = {cfg["cluster_universe"].index(g) for g, t in zip(groups, y) if not t}
            valid = np.array([bool(pos_cl & set(d)) and bool(neg_cl & set(d)) for d in draws.tolist()])
            require(np.array_equal(valid, ev["validity"][(plan["id"], model)]), f"{plan['id']}/{model}: validity.")
            stats["validity_checked"] += 1
            by_group = {}
            for i, g in enumerate(groups):
                by_group.setdefault(cfg["cluster_universe"].index(g), []).append(i)
            for m in cfg["metric_order"]:
                key = (plan["id"], model, m)
                require((ev["results"][key] is not None) == supported, f"{key}: support-rule decision.")
                if not supported:
                    continue
                column = {"raw": f"pred_{m}", "raw_same_rows_comparator": f"pred_{m}",
                          "delta_from_clean": f"pred_{m}_delta_from_clean",
                          "delta_from_previous": f"pred_{m}_delta_from_previous"}[plan["signal_family"]]
                s = [(-1.0 if "probability" in m else 1.0) * float(r[column]) for r in rows]
                auc = mann_whitney([v for v, t in zip(s, y) if t], [v for v, t in zip(s, y) if not t])
                ap = average_precision_loop(s, y)
                got = ev["results"][key]
                require(abs(got["AUROC"] - auc) <= 1e-12 and abs(got["AUPRC"] - ap) <= 1e-12,
                        f"{key}: point estimate differs from the independent calculation.")
                stats["point_checked"] += 1
                for b in range(N_LITERAL_CHECK):
                    idx = [i for c in draws[b] for i in by_group.get(int(c), [])]  # cluster k times -> rows k times
                    ys, ss = [y[i] for i in idx], [s[i] for i in idx]
                    a_b, _ = ev["boot"][key]["AUROC"]
                    p_b, v_b = ev["boot"][key]["AUPRC"]
                    if 0 < sum(ys) < len(ys):
                        require(v_b[b] and abs(a_b[b] - mann_whitney([v for v, t in zip(ss, ys) if t],
                                                                     [v for v, t in zip(ss, ys) if not t])) <= 1e-12
                                and abs(p_b[b] - average_precision_loop(ss, ys)) <= 1e-12,
                                f"{key}: bootstrap replicate {b} differs from literal cluster duplication.")
                    else:
                        require(not v_b[b], f"{key}: replicate {b} lacks a class but is marked valid.")
                    stats["replicates_checked"] += 1
    return stats


def check_intervals(cfg: dict, ev: dict, t: dict) -> int:
    """Re-derive every interval from the raw replicate arrays by explicit order-statistic interpolation."""
    B, q = cfg["bootstrap_replicates"], (1 - cfg["confidence_level"]) / 2

    def bounds(values: list) -> tuple:
        x = sorted(values)
        out = []
        for p in (q, 1 - q):
            h = (len(x) - 1) * p
            lo = int(math.floor(h))
            out.append(x[lo] + (h - lo) * (x[min(lo + 1, len(x) - 1)] - x[lo]))
        return out

    def same(row: dict, values: list) -> bool:
        if len(values) / B < cfg["minimum_valid_fraction"]:
            return not row["ci_estimable"] and row["ci_lower"] is None and row["ci_upper"] is None
        lo, hi = bounds(values)
        return row["ci_estimable"] and abs(row["ci_lower"] - lo) <= 1e-12 and abs(row["ci_upper"] - hi) <= 1e-12

    checked = 0
    for row in t["intervals"]:
        key = (row["analysis_id"], row["model"], row["metric"])
        if ev["results"][key] is None:
            continue
        values, valid = ev["boot"][key][row["statistic"]]
        kept = [float(v) for v, ok in zip(values, valid) if ok]
        require(all(math.isfinite(v) for v in kept) and row["valid_replicates"] == len(kept)
                and row["invalid_replicates"] == B - len(kept) and same(row, kept), f"{key}/{row['statistic']}: interval.")
        checked += 1
    for row in t["diffs"]:
        k3, k7 = (row["analysis_id"], "3b", row["metric"]), (row["analysis_id"], "7b", row["metric"])
        if row["estimate_3b"] is None:
            continue
        (a3, v3), (a7, v7) = ev["boot"][k3][row["statistic"]], ev["boot"][k7][row["statistic"]]
        kept = [float(y - x) for x, y, ok3, ok7 in zip(a3, a7, v3, v7) if ok3 and ok7]
        require(row["paired_valid_replicates"] == len(kept) and same(row, kept),
                f"{row['analysis_id']}/{row['metric']}/{row['statistic']}: paired interval.")
        checked += 1
    return checked


def unit_tests() -> None:
    def one(score, labels, weights=None):
        w = np.ones((1, len(score))) if weights is None else np.array([weights], dtype=float)
        a, p, v = auroc_auprc(np.array(score, dtype=float), np.array(labels, dtype=bool), w)
        return float(a[0]), float(p[0]), bool(v[0])
    a, p, v = one([3, 2, 2, 1], [1, 1, 0, 0])
    require(v and a == 0.875 and abs(p - (0.5 + 0.5 * 2 / 3)) < 1e-15, "unit: ties.")
    a, p, _ = one([1, 1, 1], [1, 0, 0])
    require(a == 0.5 and abs(p - 1 / 3) < 1e-15, "unit: all tied.")
    a, _, _ = one([1, 2], [1, 0])
    require(a == 0.0, "unit: AUROC below 0.5 must be kept, not flipped.")
    require(one([4, 3, 2, 1], [1, 0, 1, 0], [2, 1, 1, 1])[:2] == one([4, 4, 3, 2, 1], [1, 1, 0, 1, 0])[:2],
            "unit: weight k == row duplicated k times.")
    require(not one([1, 2], [1, 1])[2] and not one([1, 2], [0, 0])[2], "unit: single-class replicate invalid.")
    require(one([5, 1, 4, 2], [1, 0, 0, 1])[0] == mann_whitney([5, 2], [1, 4]), "unit: Mann-Whitney.")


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
    require(not any(t in c.lower() for c in columns for t in FORBIDDEN_COLUMN_TERMS), f"Forbidden column in {columns}.")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([cell(row[c]) for c in columns])
    return buffer.getvalue()


def horizon(plan: dict) -> str:
    if plan["target"] == "one_step":
        return "one_step"
    steps = sorted({3 - STAGES.index(s) for s in plan["stages"]}, reverse=True)
    return f"remaining_steps={steps[0]}" if len(steps) == 1 else "mixed:remaining_steps=" + "|".join(map(str, steps))


def orientation_label(cfg: dict, family: str, metric: str) -> str:
    _, sign = orientation(cfg, family, metric)
    return ("-" if sign < 0 else "+") + ("delta" if family.startswith("delta") else "value")


def build_tables(cfg: dict, ev: dict, events: list, draws: np.ndarray) -> dict:
    B, sha = cfg["bootstrap_replicates"], matrix_sha256(draws)
    common = lambda plan: {"analysis_id": plan["id"], "analysis_role": plan["tier"], "exploratory": plan["exploratory"],
                           "target": plan["target"], "target_horizon": horizon(plan),
                           "signal_family": plan["signal_family"], "population": plan["population"],
                           "current_stage": plan["population"] if plan["stage_specific"] else "pooled:" + "+".join(plan["stages"])}
    support, perf, intervals, validity, diffs = [], [], [], [], []
    for plan in cfg["analysis_plan"]:
        for model in cfg["models"]:
            s = ev["pops"][(plan["id"], model)]["support"]
            rule = cfg["stage_support_rule"]
            support.append({**common(plan), "model": model, "n": s["n"], "positives": s["positive"],
                            "negatives": s["negative"], "prevalence": s["positive"] / s["n"],
                            "eligible_clusters": s["eligible_clusters"], "positive_clusters": s["positive_clusters"],
                            "positives_with_5plus_token_failure_response": s["positives_with_5plus_token_failure_response"],
                            "min_positive_rows": rule["min_positive_rows"], "min_negative_rows": rule["min_negative_rows"],
                            "min_positive_clusters": rule["min_positive_clusters"],
                            "stage_support_passed": s["support_rule_met"], "performance_estimated": s["support_rule_met"]})
            v = ev["validity"][(plan["id"], model)]
            validity.append({**common(plan), "model": model, "bootstrap_seed": cfg["bootstrap_seed"],
                             "bootstrap_replicates": B, "draw_matrix_sha256": sha,
                             "valid_replicates": int(v.sum()), "invalid_replicates": int(B - v.sum()),
                             "valid_fraction": float(v.sum()) / B,
                             "meets_minimum_valid_fraction": float(v.sum()) / B >= cfg["minimum_valid_fraction"],
                             "performance_estimated": s["support_rule_met"]})
            for order, m in enumerate(cfg["metric_order"], 1):
                key = (plan["id"], model, m)
                res = ev["results"][key]
                column, _ = orientation(cfg, plan["signal_family"], m)
                perf.append({**common(plan), "model": model, "metric_order": order, "metric": m, "source_column": column,
                             "risk_orientation": orientation_label(cfg, plan["signal_family"], m), "n": s["n"],
                             "positives": s["positive"], "negatives": s["negative"], "prevalence": s["positive"] / s["n"],
                             "eligible_clusters": s["eligible_clusters"], "positive_clusters": s["positive_clusters"],
                             "stage_support_passed": s["support_rule_met"], "performance_estimated": res is not None,
                             "auroc": None if res is None else res["AUROC"], "auprc": None if res is None else res["AUPRC"],
                             "pr_baseline": s["positive"] / s["n"],
                             "status": "estimated" if res is not None else "not estimated (stage-support rule)"})
                for stat in STATISTICS:
                    row = {**common(plan), "model": model, "metric": m, "statistic": stat,
                           "point_estimate": None if res is None else res[stat], "bootstrap_replicates": B}
                    if res is None:
                        row.update({"valid_replicates": None, "invalid_replicates": None, "valid_fraction": None,
                                    "ci_lower": None, "ci_upper": None, "ci_estimable": False,
                                    "ci_status": "not estimated (stage-support rule)"})
                    else:
                        iv = interval(*ev["boot"][key][stat], cfg)
                        row.update({**iv, "ci_status": "estimated" if iv["ci_estimable"] else "not estimable"})
                    intervals.append(row)
        for order, m in enumerate(cfg["metric_order"], 1):
            k3, k7 = (plan["id"], "3b", m), (plan["id"], "7b", m)
            s3, s7 = ev["pops"][(plan["id"], "3b")]["support"], ev["pops"][(plan["id"], "7b")]["support"]
            for stat in STATISTICS:
                role = ("primary paired comparison" if plan["tier"] == "primary" else "secondary") if stat == "AUROC" \
                    else "descriptive only (prevalence differs)"
                row = {**common(plan), "metric_order": order, "metric": m, "statistic": stat, "comparison_role": role,
                       "orientation": cfg["paired_difference_orientation"],
                       "estimate_3b": None, "estimate_7b": None, "difference_7b_minus_3b": None,
                       "prevalence_3b": s3["positive"] / s3["n"], "prevalence_7b": s7["positive"] / s7["n"],
                       "n_3b": s3["n"], "n_7b": s7["n"], "identical_row_populations": False, "bootstrap_replicates": B}
                if ev["results"][k3] is None or ev["results"][k7] is None:
                    row.update({"paired_valid_replicates": None, "paired_invalid_replicates": None,
                                "paired_valid_fraction": None, "ci_lower": None, "ci_upper": None, "ci_estimable": False,
                                "ci_status": "not estimated (stage-support rule)"})
                else:
                    (a3, v3), (a7, v7) = ev["boot"][k3][stat], ev["boot"][k7][stat]
                    both = v3 & v7
                    iv = interval(a7 - a3, both, cfg)
                    row.update({"estimate_3b": ev["results"][k3][stat], "estimate_7b": ev["results"][k7][stat],
                                "difference_7b_minus_3b": ev["results"][k7][stat] - ev["results"][k3][stat],
                                "paired_valid_replicates": iv["valid_replicates"],
                                "paired_invalid_replicates": iv["invalid_replicates"],
                                "paired_valid_fraction": iv["valid_fraction"], "ci_lower": iv["ci_lower"],
                                "ci_upper": iv["ci_upper"], "ci_estimable": iv["ci_estimable"],
                                "ci_status": "estimated" if iv["ci_estimable"] else "not estimable"})
                diffs.append(row)
        both = ev["validity"][(plan["id"], "3b")] & ev["validity"][(plan["id"], "7b")]
        validity.append({**common(plan), "model": "paired_7b_minus_3b", "bootstrap_seed": cfg["bootstrap_seed"],
                         "bootstrap_replicates": B, "draw_matrix_sha256": sha, "valid_replicates": int(both.sum()),
                         "invalid_replicates": int(B - both.sum()), "valid_fraction": float(both.sum()) / B,
                         "meets_minimum_valid_fraction": float(both.sum()) / B >= cfg["minimum_valid_fraction"],
                         "performance_estimated": all(ev["pops"][(plan["id"], m)]["support"]["support_rule_met"]
                                                      for m in cfg["models"])})

    long_rows = []
    for m in cfg["models"]:
        for st in ("mild", "medium", "severe", "all"):
            sub = [e for e in events if e["model"] == m and st in (e["failure_stage"], "all")]
            five = sum(int(e["failure_num_non_special_answer_tokens"]) >= 5 for e in sub)
            long_rows.append({"scope": "c_to_w_events", "analysis_id": "", "model": m, "stage": st,
                              "rows_or_events": len(sub), "with_5plus_token_failure_response": five,
                              "without_5plus_token_failure_response": len(sub) - five})
    for plan in cfg["analysis_plan"]:
        for m in cfg["models"]:
            s = ev["pops"][(plan["id"], m)]["support"]
            long_rows.append({"scope": "analysis_positive_rows", "analysis_id": plan["id"], "model": m,
                              "stage": "+".join(plan["stages"]), "rows_or_events": s["positive"],
                              "with_5plus_token_failure_response": s["positives_with_5plus_token_failure_response"],
                              "without_5plus_token_failure_response":
                                  s["positive"] - s["positives_with_5plus_token_failure_response"]})
    la = cfg["long_answer_counts"]
    for m in cfg["models"]:
        tot = next((r for r in long_rows if r["scope"] == "c_to_w_events" and r["model"] == m and r["stage"] == "all"), None)
        require(tot is not None and tot["rows_or_events"] == la[m]["c_to_w_events"]
                and tot["with_5plus_token_failure_response"] == la[m]["with_5plus_token_failure_response"],
                f"{m}: long-answer composition differs from the frozen counts.")
        for st, spec in la["by_failure_stage"][m].items():
            r = next((r for r in long_rows if r["scope"] == "c_to_w_events" and r["model"] == m and r["stage"] == st), None)
            require(r is not None and [r["rows_or_events"], r["with_5plus_token_failure_response"]]
                    == [spec["c_to_w_events"], spec["with_5plus_token_failure_response"]], f"{m}/{st}: long answers.")
    return {"support": support, "perf": perf, "intervals": intervals, "validity": validity, "diffs": diffs,
            "long": long_rows}


COLUMNS = {
    "stage_support.csv": ["analysis_id", "analysis_role", "exploratory", "target", "target_horizon", "signal_family",
                          "population", "current_stage", "model", "n", "positives", "negatives", "prevalence",
                          "eligible_clusters", "positive_clusters", "positives_with_5plus_token_failure_response",
                          "min_positive_rows", "min_negative_rows", "min_positive_clusters", "stage_support_passed",
                          "performance_estimated"],
    "signal_performance.csv": ["analysis_id", "analysis_role", "exploratory", "target", "target_horizon", "model",
                               "signal_family", "metric_order", "metric", "source_column", "risk_orientation",
                               "population", "current_stage", "n", "positives", "negatives", "prevalence",
                               "eligible_clusters", "positive_clusters", "stage_support_passed",
                               "performance_estimated", "auroc", "auprc", "pr_baseline", "status"],
    "cluster_bootstrap_intervals.csv": ["analysis_id", "analysis_role", "exploratory", "target", "target_horizon",
                                        "model", "signal_family", "metric", "population", "current_stage", "statistic",
                                        "point_estimate", "bootstrap_replicates", "valid_replicates",
                                        "invalid_replicates", "valid_fraction", "ci_lower", "ci_upper", "ci_estimable",
                                        "ci_status"],
    "bootstrap_validity.csv": ["analysis_id", "analysis_role", "exploratory", "target", "target_horizon",
                               "signal_family", "population", "current_stage", "model", "bootstrap_seed",
                               "bootstrap_replicates", "draw_matrix_sha256", "valid_replicates", "invalid_replicates",
                               "valid_fraction", "meets_minimum_valid_fraction", "performance_estimated"],
    "cross_model_performance_differences.csv": ["analysis_id", "analysis_role", "exploratory", "target",
                                                "target_horizon", "signal_family", "population", "current_stage",
                                                "metric_order", "metric", "statistic", "comparison_role", "orientation",
                                                "estimate_3b", "estimate_7b", "difference_7b_minus_3b", "prevalence_3b",
                                                "prevalence_7b", "n_3b", "n_7b", "identical_row_populations",
                                                "bootstrap_replicates", "paired_valid_replicates",
                                                "paired_invalid_replicates", "paired_valid_fraction", "ci_lower",
                                                "ci_upper", "ci_estimable", "ci_status"],
    "long_answer_composition.csv": ["scope", "analysis_id", "model", "stage", "rows_or_events",
                                    "with_5plus_token_failure_response", "without_5plus_token_failure_response"],
}


# --------------------------------------------------------------------------
# Results document
# --------------------------------------------------------------------------

def f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def ci_text(row: dict) -> str:
    if row["ci_status"] == "estimated":
        return f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"
    return row["ci_status"]


def position(row: dict, ref: float) -> str:
    if row["ci_status"] != "estimated":
        return "-"
    if row["ci_lower"] > ref:
        return "above"
    if row["ci_upper"] < ref:
        return "below"
    return "includes"


def render_results(cfg: dict, t: dict, draws: np.ndarray, checks: dict) -> str:
    iv = {(r["analysis_id"], r["model"], r["metric"], r["statistic"]): r for r in t["intervals"]}
    sup = {(r["analysis_id"], r["model"]): r for r in t["support"]}
    dif = {(r["analysis_id"], r["metric"], r["statistic"]): r for r in t["diffs"]}
    val = {(r["analysis_id"], r["model"]): r for r in t["validity"]}
    plans = {p["id"]: p for p in cfg["analysis_plan"]}
    M = cfg["metric_order"]
    B = cfg["bootstrap_replicates"]

    def perf_table(ids: list) -> list:
        L = ["| analysis | stage(s) | model | metric | n / pos / neg | pos clusters | AUROC | AUROC 95% CI | "
             "CI vs 0.5 | AUPRC | AUPRC 95% CI | PR baseline |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for pid in ids:
            for model in cfg["models"]:
                s = sup[(pid, model)]
                for m in M:
                    a, p = iv[(pid, model, m, "AUROC")], iv[(pid, model, m, "AUPRC")]
                    L.append(f"| {pid} | {'+'.join(plans[pid]['stages'])} | {model.upper()} | `{m}` | "
                             f"{s['n']} / {s['positives']} / {s['negatives']} | {s['positive_clusters']} | "
                             f"{f3(a['point_estimate']) if a['point_estimate'] is not None else 'not estimated'} | "
                             f"{ci_text(a)} | {position(a, 0.5)} | "
                             f"{f3(p['point_estimate']) if p['point_estimate'] is not None else 'not estimated'} | "
                             f"{ci_text(p)} | {s['prevalence']:.3f} |")
        return L

    def summary_line(pid: str, model: str) -> str:
        rows = [iv[(pid, model, m, "AUROC")] for m in M]
        if rows[0]["point_estimate"] is None:
            return f"- {model.upper()}: not estimated (stage-support rule)."
        pts = [r["point_estimate"] for r in rows]
        pos = [position(r, 0.5) for r in rows]
        return (f"- {model.upper()}: AUROC point estimates {min(pts):.3f} to {max(pts):.3f} across the five "
                f"pre-specified metrics; intervals entirely above 0.5: {pos.count('above')} of 5; including 0.5: "
                f"{pos.count('includes')}; entirely below 0.5: {pos.count('below')}; point estimates below 0.5: "
                f"{sum(p < 0.5 for p in pts)}.")

    def diff_table(ids: list) -> list:
        L = ["| analysis | stage(s) | metric | statistic | role | 3B | 7B | 7B - 3B | 95% CI | CI vs 0 | paired valid | "
             "prevalence 3B / 7B |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for pid in ids:
            for m in M:
                for stat in STATISTICS:
                    d = dif[(pid, m, stat)]
                    if d["estimate_3b"] is None:
                        L.append(f"| {pid} | {'+'.join(plans[pid]['stages'])} | `{m}` | {stat} | {d['comparison_role']} | "
                                 f"- | - | not estimated | - | - | - | {d['prevalence_3b']:.3f} / {d['prevalence_7b']:.3f} |")
                        continue
                    L.append(f"| {pid} | {'+'.join(plans[pid]['stages'])} | `{m}` | {stat} | {d['comparison_role']} | "
                             f"{f3(d['estimate_3b'])} | {f3(d['estimate_7b'])} | {d['difference_7b_minus_3b']:+.3f} | "
                             f"{ci_text(d)} | {position(d, 0.0)} | {d['paired_valid_replicates']} | "
                             f"{d['prevalence_3b']:.3f} / {d['prevalence_7b']:.3f} |")
        return L

    ids = [p["id"] for p in cfg["analysis_plan"]]
    s1 = [i for i in ids if i.startswith("S1-")]
    s5c = [i for i in ids if i.startswith("S5-delta_from_clean")]
    s5p = [i for i in ids if i.startswith("S5-delta_from_previous")]
    f1 = [i for i in ids if i.startswith("F1-")]
    f6 = [i for i in ids if i.startswith("F6-")]
    min_valid = min((r for r in t["validity"] if r["performance_estimated"]), key=lambda r: r["valid_fraction"])
    not_estimable = [r for r in t["intervals"] + t["diffs"] if r["ci_status"] == "not estimable"]
    p1 = {m: sup[("P1", m)] for m in cfg["models"]}

    L = [
        "# Phase 2D: threshold-free early-warning evaluation (3B / 7B)",
        "",
        "Generated by `scripts/evaluate_3b_7b_early_warning.py`. Every value below follows the protocol",
        "frozen before any performance was calculated. All numbers are exact-match based; markdown shows 3",
        "decimals, the CSV files carry full precision.",
        "",
        "## A. Frozen protocol",
        "",
        f"- Protocol commit `{PROTOCOL_COMMIT}` (Checkpoint 15B): `PHASE2D_METHODS.md` and",
        f"  `evaluation_config.json` (`{cfg['methods_version']}`), verified tracked, unmodified and byte-identical",
        "  to that commit, and in agreement with each other, before evaluation.",
        f"- Inputs: committed Phase-2C tables (SHA-256 equal to `PHASE2C_VALIDATION.md` and the config).",
        "  Target populations and labels were re-derived from the Phase-2A `trajectory_long.csv`; every",
        "  predictor equals the current-stage value or current-minus-earlier-stage arithmetic (prefix only).",
        f"- Cluster bootstrap: seed {cfg['bootstrap_seed']}, B = {B}, one draw matrix",
        f"  `numpy.random.Generator(PCG64({cfg['bootstrap_seed']})).integers(0, {cfg['cluster_universe_size']}, "
        f"size=({B}, {cfg['cluster_universe_size']}))`",
        f"  over the 20 `sample_group_key` values in sorted text order (matrix SHA-256 `{matrix_sha256(draws)}`),",
        "  shared by every metric, signal family, statistic, target, model and paired difference. A cluster",
        "  drawn k times contributes its eligible rows k times; rows are never resampled individually.",
        f"- 95% percentile intervals over valid replicates; a replicate lacking either class is invalid; CI",
        f"  reported as \"not estimable\" if valid replicates / {B} < {cfg['minimum_valid_fraction']}. Point",
        "  estimates use the full observed data.",
        "- Risk scores (higher = greater hypothesized risk): probabilities and probability deltas negated;",
        "  entropy, NLL and their deltas as stored. Orientation fixed in advance; AUROC never flipped.",
        "- AUROC: Mann-Whitney, ties 0.5. AUPRC: average precision, step function, tied scores grouped, shown",
        "  with its prevalence (no-skill PR) baseline.",
        "- The support file is named `stage_support.csv` as requested for this checkpoint; the protocol's",
        "  planned name `support_counts.csv` refers to the same content. No figures were produced (the",
        "  protocol plans none for the first evaluator block).",
        "- `CI vs 0.5` / `CI vs 0` columns only describe where the percentile interval lies; they are not",
        "  hypothesis tests (no p-values are computed), and with 20 clusters the intervals may under-cover.",
        "",
        "## B. Primary results: one-step target, raw current-stage metrics",
        "",
        f"FACT: population P1, 3B n = {p1['3b']['n']} ({p1['3b']['positives']} C->W / {p1['3b']['negatives']} C->C,",
        f"{p1['3b']['positive_clusters']} positive clusters); 7B n = {p1['7b']['n']} ({p1['7b']['positives']} / "
        f"{p1['7b']['negatives']}, {p1['7b']['positive_clusters']} positive clusters). All five pre-specified",
        "metrics are reported in the frozen order; none is selected.",
        "",
        *perf_table(["P1"]),
        "",
        "OBSERVATION (within the pre-specified family):",
        "",
        summary_line("P1", "3b"),
        summary_line("P1", "7b"),
        "",
        "AUROC above 0.5 indicates that higher pre-specified risk scores tended to rank next-stage failures",
        "above next-stage non-failures in these data; AUROC below 0.5 indicates the opposite ordering.",
        "Known redundancy: for single-token answers mean probability = min probability and mean entropy =",
        "max entropy, so agreement between these paired metrics is not independent confirmation.",
        "",
        "### B.2 Stage-specific one-step raw results (secondary, exploratory)",
        "",
        "One-step clean does not meet the stage-support rule for either model (3B: 2 positives in 1",
        "cluster; 7B: 4 positives in 3 clusters) and is reported as support only.",
        "",
        *perf_table(s1),
        "",
        "## C. Secondary same-row raw comparator (S4)",
        "",
        "Raw metrics on exactly the mild + medium rows used by the delta analyses (3B 130 / 15 / 115;",
        "7B 106 / 15 / 91). Raw-versus-delta comparisons should use this table, not P1.",
        "",
        *perf_table(["S4"]),
        "",
        summary_line("S4", "3b"),
        summary_line("S4", "7b"),
        "",
        "## D. Delta-from-clean results (secondary A)",
        "",
        "Mild + medium rows only; clean rows never used.",
        "",
        *perf_table(["S2"]),
        "",
        summary_line("S2", "3b"),
        summary_line("S2", "7b"),
        "",
        "Stage-specific (exploratory):",
        "",
        *perf_table(s5c),
        "",
        "## E. Delta-from-previous results (secondary B)",
        "",
        "Validated: at mild, `delta_from_previous` == `delta_from_clean` for all five metrics in every row,",
        "so the mild stage-specific results below are identical to Section D by construction; the two delta",
        "families add distinct information only at medium.",
        "",
        *perf_table(["S3"]),
        "",
        summary_line("S3", "3b"),
        summary_line("S3", "7b"),
        "",
        "Stage-specific (exploratory):",
        "",
        *perf_table(s5p),
        "",
        "## F. Secondary future-failure target (`target_future_c_to_w`)",
        "",
        "### F.1 Stage-specific (preferred reporting)",
        "",
        "Horizon: clean = 3, mild = 2, medium = 1 remaining steps. Verified: the medium future-target",
        "population, labels and predictors reproduce the one-step medium population exactly, so F1-medium",
        "equals S1-medium and F6 at medium equals S5 at medium (not independent evidence).",
        "",
        *perf_table(f1),
        "",
        "### F.2 Pooled future target (secondary; horizons mixed, remaining steps 1-3)",
        "",
        *perf_table(["F2"]),
        "",
        summary_line("F2", "3b"),
        summary_line("F2", "7b"),
        "",
        "### F.3 Future target, mild + medium (horizons mixed, remaining steps 1-2)",
        "",
        *perf_table(["F5", "F3", "F4"]),
        "",
        "### F.4 Future target, stage-specific deltas (exploratory)",
        "",
        *perf_table(f6),
        "",
        "## G. Paired cross-model performance differences (7B - 3B)",
        "",
        "The same bootstrap draw is applied to both models; a paired replicate is valid only when both",
        "model-specific statistics are valid. **The two models have different eligible row populations",
        "because eligibility depends on each model being currently exact-match correct. Therefore these",
        "differences do NOT compare discrimination on identical condition rows.** The AUROC difference for",
        "P1 is the primary paired comparison; AUPRC differences are descriptive only because prevalence",
        "differs (prevalences shown). A larger point estimate for one model is not a general ranking of",
        "the models.",
        "",
        "### G.1 Primary (P1)",
        "",
        *diff_table(["P1"]),
        "",
        "### G.2 Secondary",
        "",
        *diff_table([i for i in ids if i != "P1"]),
        "",
        "## H. Bootstrap and support limitations",
        "",
        f"- Positives: 3B {p1['3b']['positives']} and 7B {p1['7b']['positives']} one-step C->W events, each in only "
        f"{p1['3b']['positive_clusters']} / {p1['7b']['positive_clusters']} sample clusters;",
        "  intervals are correspondingly wide. With 20 clusters, percentile intervals may have less than",
        "  nominal coverage.",
        f"- Lowest valid-replicate fraction among estimated analyses: {min_valid['valid_fraction']:.4f}",
        f"  ({min_valid['analysis_id']}, {min_valid['model']}); estimates with CI not estimable: {len(not_estimable)}.",
        "  All counts are in `bootstrap_validity.csv` and `cluster_bootstrap_intervals.csv`.",
        "- Stage-specific estimates are exploratory; one-step clean is not estimated.",
        "- Clean-stage predictor values of a model/sample are repeated across its four family trajectories",
        "  (tied scores with possibly different labels); the cluster bootstrap keeps those rows together.",
        "- Eligibility is conditioned on current exact-match correctness (ground-truth dependent).",
        "",
        "## I. Long-answer exact-match caveat",
        "",
        f"\"{CAVEAT}\"",
        "",
        "| model | failure stage | C->W events | with 5+ token failure response |",
        "|---|---|---|---|",
    ]
    for r in t["long"]:
        if r["scope"] == "c_to_w_events":
            L.append(f"| {r['model'].upper()} | {r['stage']} | {r['rows_or_events']} | {r['with_5plus_token_failure_response']} |")
    L += [
        "",
        "Positive-row composition for every analysis population is in `long_answer_composition.csv`",
        "(for example P1: 7B 15 of 19 positives, 3B 0 of 17). Events are not removed or relabelled, and",
        "no semantic target is built. The 4 short-answer 7B C->W events are insufficient for a separate",
        "estimate, so none is reported. For 7B, the uncertainty signals are therefore evaluated mostly",
        "against exact-match failures that coincide with a change to a long response.",
        "",
        "## J. Interpretation boundaries",
        "",
        "- FACT: the tables above are the calculated threshold-free discrimination statistics, with",
        "  cluster-bootstrap intervals, for every pre-registered analysis.",
        "- OBSERVATION: descriptive patterns only (Sections B-G); no metric was selected after the fact.",
        "- LIMITATION: small positive counts, 20 clustered samples, exact-match target, eligibility",
        "  conditioned on correctness, different populations across models, 7B long-answer composition.",
        "- NOT YET TESTED: any operational warning threshold, precision/recall or false alarms at a",
        "  threshold, risk coverage, sequential rules (EWMA / CUSUM / persistence). None was computed here.",
        "- These results do not establish an operational warning system, do not show that uncertainty",
        "  determines future failure, and do not rank the models in general.",
        "",
        "## Validation",
        "",
        "- Protocol, inputs, target re-derivation, predictor whitelist / prefix-only rule, mild delta",
        "  identity, medium future = one-step identity, universe, supports and orientation verified before",
        "  any statistic was computed.",
        f"- Independent path: {checks['point_checked']} point estimates re-computed by pairwise Mann-Whitney",
        f"  counting and a threshold-loop average precision; {checks['replicates_checked']} bootstrap replicates",
        f"  re-computed by literal cluster-row duplication; replicate validity re-derived from cluster",
        f"  membership for {checks['validity_checked']} analysis/model populations; {checks['intervals_checked']} intervals",
        "  (single-model and paired) re-derived from the valid replicates by explicit order-statistic",
        "  interpolation; the draw matrix regenerated independently and matched for every estimate.",
        "- `python scripts/evaluate_3b_7b_early_warning.py --check` reproduces every output byte-identically.",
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
    raw_tables, long_rows = load_inputs(cfg)
    verify_inputs(cfg, raw_tables, long_rows)
    tables = {t: raw_tables[n] for t, n in TABLES.items()}
    events = raw_tables["prefailure_events.csv"]
    draws = draw_matrix(cfg)
    ev = evaluate(cfg, tables, events, draws)
    checks = independent_checks(cfg, tables, ev, draws)
    t = build_tables(cfg, ev, events, draws)
    checks["intervals_checked"] = check_intervals(cfg, ev, t)
    texts = {
        "stage_support.csv": render_csv(COLUMNS["stage_support.csv"], t["support"]),
        "signal_performance.csv": render_csv(COLUMNS["signal_performance.csv"], t["perf"]),
        "cluster_bootstrap_intervals.csv": render_csv(COLUMNS["cluster_bootstrap_intervals.csv"], t["intervals"]),
        "bootstrap_validity.csv": render_csv(COLUMNS["bootstrap_validity.csv"], t["validity"]),
        "cross_model_performance_differences.csv": render_csv(COLUMNS["cross_model_performance_differences.csv"],
                                                              t["diffs"]),
        "long_answer_composition.csv": render_csv(COLUMNS["long_answer_composition.csv"], t["long"]),
    }
    texts["PHASE2D_RESULTS.md"] = render_results(cfg, t, draws, checks)
    require(sorted(texts) == sorted(OUTPUT_FILES), "Output set.")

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
    print("estimates={} not_estimated={} points_checked={} replicates_checked={}".format(
        sum(r["performance_estimated"] for r in t["perf"]), sum(not r["performance_estimated"] for r in t["perf"]),
        checks["point_checked"], checks["replicates_checked"]))


if __name__ == "__main__":
    try:
        main()
    except EvaluationError as exc:
        print(f"PHASE 2D EVALUATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
