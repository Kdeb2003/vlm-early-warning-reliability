"""RQ2: static difficulty versus within-sample change (3B, one-step target).

Implements the protocol frozen in commit 8a62c4f (Checkpoint 17B):
    docs/research_freeze/RQ2_DIFFICULTY_VS_DEGRADATION_PROTOCOL.md   (rq2-difficulty-degradation-v1)

The protocol is the source of truth. Every population, predictor, statistic, bootstrap rule, support
rule and output named below is taken from it; nothing is chosen from observed results.

Modes (run from the repository root):
    --validate-only   structural / integrity gates only: protocol and input hashes, schema, frozen
                      population support, clean-copy identity, Delta_clean identity, draw-matrix hash,
                      and the S4 / S2 reproduction gate for Analyses B / C (already-observed values).
                      Never computes or prints Analysis A, D, E or F quantities, nor the number of
                      informative samples.
    --run             all gates, then Analyses A-F, independent re-computation, and an atomic write
                      of results/rq2_difficulty_degradation/. Refuses if that directory exists.
                      Requires this evaluator and the protocol to be committed and unmodified.
    --check           regenerates every output in memory and compares it byte-for-byte with the
                      existing outputs; never writes. Before the first --run it reports that no
                      frozen RQ2 outputs exist and computes nothing.

Statistics reuse `auroc_auprc` (AUROC Mann-Whitney with ties 0.5; AP with tied scores grouped) and
`interval` (95% percentile, numpy linear, 0.95 valid-fraction rule) from the pinned Phase-2D
evaluator `scripts/evaluate_3b_7b_early_warning.py`, as protocol section 5 requires.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Pinned protocol, documents and inputs
# --------------------------------------------------------------------------

PROTOCOL_PATH = Path("docs/research_freeze/RQ2_DIFFICULTY_VS_DEGRADATION_PROTOCOL.md")
PROTOCOL_COMMIT = "8a62c4f114c66534c24b997ce2ed4c69b4837e00"
PROTOCOL_VERSION = "rq2-difficulty-degradation-v1"
FROZEN_DOCS_SHA256 = {  # SHA-256 of LF bytes, as committed at PROTOCOL_COMMIT
    PROTOCOL_PATH: "a5be7f7e0726e89f7a2397c3d4246189cfcf8d34ef70d29b2b64bf4a47f6a573",
    Path("docs/research_freeze/RESEARCH_QUESTIONS_AND_ESTIMANDS.md"):
        "a885b481915e24440e24ab0d25844adf21a54394b55a3b62126f1536d9c3a9c9",
    Path("docs/research_freeze/INTERPRETATION_BOUNDARIES.md"):
        "c3c7585974ffb1e136e775729cfde39dfb86c75032dc44e51e7bd818aae1a057",
}

ONE_STEP = Path("results/3b_7b_comparison/phase2c_prefailure/one_step_opportunities.csv")
TRAJ_LONG = Path("results/3b_7b_comparison/trajectories/trajectory_long.csv")
P2D_PERF = Path("results/3b_7b_comparison/phase2d_warning/signal_performance.csv")
P2D_INTERVALS = Path("results/3b_7b_comparison/phase2d_warning/cluster_bootstrap_intervals.csv")
INPUT_SHA256 = {  # protocol section 2 (LF bytes)
    ONE_STEP: "62e2d507d9f59c73b75ddd6d3ed3ac9910c8e17bce643dd0c5138ba681707696",
    TRAJ_LONG: "fcb64c5e7f5e1ab7f120f53860d4d883fc4a1a6b686b385c1b712e63e439c227",
    P2D_PERF: "55134c8e1837869e8e9b55594c5bec0ea4977e1b42ef3af1dd5e99c2ae517f79",
    P2D_INTERVALS: "57ed57c38a071d485da9586de2be40c54b27010899eba28240176591ba97e9bf",
}
P2D_EVALUATOR = Path("scripts/evaluate_3b_7b_early_warning.py")
P2D_EVALUATOR_SHA256 = "086d1a4ef258d2c7c6821a2b0b9eeeaf25b67290944671166bdfa6436d5d5826"  # THRESHOLD_METHODS.md s.1
THIS_SCRIPT = Path("scripts/evaluate_rq2_difficulty_degradation.py")

OUT_DIR = Path("results/rq2_difficulty_degradation")

# --------------------------------------------------------------------------
# Frozen definitions (protocol sections 3-8)
# --------------------------------------------------------------------------

MODEL = "3b"
STAGES = ("mild", "medium")
STAGE_SCORE = {"mild": 1, "medium": 2}
FAMILIES = ("blur", "dark", "noise", "jpeg")
LABEL = "target_next_stage_failure"
METRICS = (
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
)
SIGN = {m: (-1.0 if "probability" in m else 1.0) for m in METRICS}
EXPECTED_SUPPORT = {"n": 130, "positive": 15, "negative": 115, "eligible_clusters": 18, "positive_clusters": 9}
UNIVERSE = (  # PHASE2D_METHODS.md section 2, sorted text order
    "2327964/17195070", "2332903/06318632", "2334989/11156376", "2340293/01575935", "2342823/12947933",
    "2349790/06838033", "2352009/05925312", "2352191/13664499", "2353402/0121906", "2353910/08771781",
    "2370567/16246462", "2372563/14618469", "2372873/0689015", "2384946/19834121", "2385984/12278988",
    "2400861/08223880", "2401001/14289605", "2406719/07490126", "2410522/05831963", "713470/141034863",
)
BOOT = {"bootstrap_seed": 20260929, "bootstrap_replicates": 10000, "confidence_level": 0.95,
        "minimum_valid_fraction": 0.95, "cluster_universe_size": 20}
DRAW_SHA256 = "df1ef55900d80f4f011dfbb2c499e2ce67b1173f5a9a17364f468de0dd717754"
MIN_INFORMATIVE_FOR_INTERVAL = 4  # protocol section 8 (conservative support rule, not a significance threshold)
PREDICTORS_ROW = ("clean", "current", "delta")  # R_clean, R_current, Delta_clean
PREDICTORS_WITHIN = ("R_current", "Delta_clean")
N_LITERAL_CHECK = 40
TOL = 1e-12
REPRODUCTION = {"current": "S4", "delta": "S2"}  # protocol section 9, gate 5
FORBIDDEN_REPORT = [r"\bbetter\b", r"\bsuperior\b", r"\bbest\b", r"\bworse\b", r"\boutperform", r"\bsafe\b",
                    r"\bp\s*[<=]\s*0?\.\d", r"\bp-value\s*[<=]", r"\bsignifican", r"tracks degradation",
                    r"\bcauses\b", r"\bcausal effect\b"]

OUTPUT_FILES = (
    "rq2_support.csv",
    "rq2_family_stage_support.csv",
    "rq2_signal_performance.csv",
    "rq2_paired_differences.csv",
    "rq2_within_sample_concordance.csv",
    "rq2_within_sample_sample_level.csv",
    "rq2_stage_baseline.csv",
    "RQ2_RESULTS.md",
)


class RQ2Error(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RQ2Error(message)


# --------------------------------------------------------------------------
# Git / file helpers
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT)
    require(proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], capture_output=True, cwd=REPO_ROOT).returncode == 0


def lf_text(path: Path) -> str:
    """Working-tree text with CRLF normalized to LF (Windows autocrlf checkouts)."""
    return (REPO_ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def committed_text(path: Path) -> str:
    require(bool(git("ls-files", "--", path.as_posix()).strip()), f"{path} is not tracked.")
    require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")
    return lf_text(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_float(value: str) -> float:
    number = float(value)
    require(math.isfinite(number) and repr(number) == value, f"Value {value!r} is non-finite or does not round-trip.")
    return number


READ_LOG = []  # every scientific input path read, for the no-token-diagnostics gate


def read_pinned(path: Path, pinned: str) -> str:
    text = committed_text(path)
    require(sha256_text(text) == pinned, f"{path} SHA-256 {sha256_text(text)} != pinned {pinned}.")
    READ_LOG.append(path.as_posix())
    return text


# --------------------------------------------------------------------------
# Gates: protocol, documents, Phase-2D statistics module
# --------------------------------------------------------------------------

def verify_protocol() -> None:
    require(git_ok("cat-file", "-e", f"{PROTOCOL_COMMIT}^{{commit}}"), f"Protocol commit {PROTOCOL_COMMIT} not found.")
    require(git_ok("merge-base", "--is-ancestor", PROTOCOL_COMMIT, "HEAD"),
            f"Protocol commit {PROTOCOL_COMMIT[:7]} is not an ancestor of HEAD.")
    for path, pinned in FROZEN_DOCS_SHA256.items():
        text = committed_text(path)
        require(sha256_text(text) == pinned, f"{path} SHA-256 differs from the frozen value.")
        require(git("show", f"{PROTOCOL_COMMIT}:{path.as_posix()}") == text,
                f"{path} differs from its version in protocol commit {PROTOCOL_COMMIT[:7]}.")
    require(f"Methods version: `{PROTOCOL_VERSION}`" in lf_text(PROTOCOL_PATH), "Protocol version string not found.")


def load_phase2d_statistics():
    text = committed_text(P2D_EVALUATOR)
    require(sha256_text(text) == P2D_EVALUATOR_SHA256, "Phase-2D evaluator SHA-256 differs from the pinned value.")
    spec = importlib.util.spec_from_file_location("phase2d_evaluator", REPO_ROOT / P2D_EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("auroc_auprc", "interval", "mann_whitney", "average_precision_loop"):
        require(callable(getattr(module, name, None)), f"Phase-2D evaluator lacks {name}.")
    return module


# --------------------------------------------------------------------------
# Population and predictors (protocol sections 3-4)
# --------------------------------------------------------------------------

def load_population() -> dict:
    one_step = list(csv.DictReader(io.StringIO(read_pinned(ONE_STEP, INPUT_SHA256[ONE_STEP]))))
    long_rows = list(csv.DictReader(io.StringIO(read_pinned(TRAJ_LONG, INPUT_SHA256[TRAJ_LONG]))))
    needed = ["ctx_model", "ctx_family", "ctx_trajectory_key", "ctx_sample_group_key", "ctx_image_id",
              "ctx_question_id", "ctx_current_stage", "ctx_current_severity_index", LABEL, "event_transition_type"]
    needed += [f"pred_{m}" for m in METRICS] + [f"pred_{m}_delta_from_clean" for m in METRICS]
    require(one_step and all(c in one_step[0] for c in needed), "one_step_opportunities.csv lacks required columns.")
    require(long_rows and all(c in long_rows[0] for c in ["model", "family", "image_id", "question_id", "stage",
                                                          "trajectory_key", *METRICS]),
            "trajectory_long.csv lacks required columns.")

    # Section 3: 3B, current stage mild or medium, file order preserved (identical to Phase-2D populations).
    rows = [r for r in one_step if r["ctx_model"] == MODEL and r["ctx_current_stage"] in STAGES]
    labels = np.array([r[LABEL] == "True" for r in rows])
    require(all(r[LABEL] in ("True", "False") for r in rows), "Unexpected target values.")
    require(all((r["event_transition_type"] == "C->W") == (r[LABEL] == "True") for r in rows)
            and all(r["event_transition_type"] in ("C->W", "C->C") for r in rows), "Target/transition mismatch.")
    groups = [r["ctx_sample_group_key"] for r in rows]
    require(all(g == f"{r['ctx_image_id']}/{r['ctx_question_id']}" for g, r in zip(groups, rows)), "Group keys.")
    support = {"n": len(rows), "positive": int(labels.sum()), "negative": int((~labels).sum()),
               "eligible_clusters": len(set(groups)),
               "positive_clusters": len({g for g, y in zip(groups, labels) if y})}
    require(support == EXPECTED_SUPPORT, f"Primary population support {support} != frozen {EXPECTED_SUPPORT}.")
    require({r["ctx_family"] for r in rows} <= set(FAMILIES), "Unexpected family.")
    require(all(r["ctx_current_severity_index"] == str(STAGE_SCORE[r["ctx_current_stage"]]) for r in rows),
            "Severity index does not match mild = 1 / medium = 2.")

    # Universe (protocol section 7).
    universe_from_data = sorted({f"{r['image_id']}/{r['question_id']}" for r in long_rows})
    require(tuple(universe_from_data) == UNIVERSE, "The 20-sample universe differs from PHASE2D_METHODS.md.")
    index = {k: i for i, k in enumerate(UNIVERSE)}

    # R_clean from the 3B clean-stage rows of trajectory_long.csv; four family copies must agree.
    clean_copies = {}
    for r in long_rows:
        if r["model"] == MODEL and r["stage"] == "clean":
            clean_copies.setdefault(f"{r['image_id']}/{r['question_id']}", []).append(r)
    require(sorted(clean_copies) == list(UNIVERSE), "3B clean rows do not cover the universe.")
    clean_value = {}
    for g, copies in clean_copies.items():
        require(sorted(c["family"] for c in copies) == sorted(FAMILIES), f"{g}: clean copies are not one per family.")
        for m in METRICS:
            values = {c[m] for c in copies}
            require(len(values) == 1, f"{g}: four clean copies disagree on {m}.")
            clean_value[(g, m)] = parse_float(values.pop())

    # Current-stage values must also equal trajectory_long (prefix-only source check).
    long_index = {(r["trajectory_key"], r["stage"]): r for r in long_rows}
    r_current, r_clean, delta = {}, {}, {}
    for m in METRICS:
        s = SIGN[m]
        cur = np.array([parse_float(r[f"pred_{m}"]) for r in rows])
        for r, v in zip(rows, cur):
            src = long_index.get((r["ctx_trajectory_key"], r["ctx_current_stage"]))
            require(src is not None and parse_float(src[m]) == v, f"{r['ctx_trajectory_key']}: current {m} source.")
        r_current[m] = s * cur
        r_clean[m] = s * np.array([clean_value[(g, m)] for g in groups])
        delta[m] = s * np.array([parse_float(r[f"pred_{m}_delta_from_clean"]) for r in rows])
        # Section 4 gate: Delta_clean == R_current - R_clean exactly, every cell.
        require(np.array_equal(delta[m], r_current[m] - r_clean[m]),
                f"Delta_clean identity fails for {m} in {int((delta[m] != r_current[m] - r_clean[m]).sum())} cells.")
    stage_score = np.array([float(STAGE_SCORE[r["ctx_current_stage"]]) for r in rows])
    return {"rows": rows, "labels": labels, "groups": groups,
            "cluster_index": np.array([index[g] for g in groups], dtype=np.int64),
            "families": [r["ctx_family"] for r in rows], "stages": [r["ctx_current_stage"] for r in rows],
            "scores": {"clean": r_clean, "current": r_current, "delta": delta}, "stage_score": stage_score,
            "support": support}


# --------------------------------------------------------------------------
# Bootstrap (protocol section 7)
# --------------------------------------------------------------------------

def draw_matrix() -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(BOOT["bootstrap_seed"]))
    draws = rng.integers(0, BOOT["cluster_universe_size"],
                         size=(BOOT["bootstrap_replicates"], BOOT["cluster_universe_size"]))
    digest = hashlib.sha256(np.ascontiguousarray(draws, dtype="<i8").tobytes()).hexdigest()
    require(digest == DRAW_SHA256, f"Draw-matrix SHA-256 {digest} != frozen {DRAW_SHA256}.")
    return draws


def multiplicities(draws: np.ndarray) -> np.ndarray:
    counts = np.zeros((draws.shape[0], BOOT["cluster_universe_size"]), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(draws.shape[0]), draws.shape[1]), draws.ravel()), 1.0)
    return counts


def row_statistic(p2d, score: np.ndarray, pop: dict, counts: np.ndarray) -> dict:
    """Point AUROC/AUPRC (unit weights) and per-replicate values (cluster multiplicities as row weights)."""
    a, p, _ = p2d.auroc_auprc(score, pop["labels"], np.ones((1, len(score))))
    a_b, p_b, v_b = p2d.auroc_auprc(score, pop["labels"], counts[:, pop["cluster_index"]])
    return {"AUROC": float(a[0]), "AUPRC": float(p[0]), "AUROC_boot": a_b, "AUPRC_boot": p_b, "valid": v_b}


# --------------------------------------------------------------------------
# Reproduction gate for Analyses B / C (protocol section 9, gate 5)
# --------------------------------------------------------------------------

def reproduction_gate(p2d, pop: dict, counts: np.ndarray) -> int:
    perf = list(csv.DictReader(io.StringIO(read_pinned(P2D_PERF, INPUT_SHA256[P2D_PERF]))))
    ints = list(csv.DictReader(io.StringIO(read_pinned(P2D_INTERVALS, INPUT_SHA256[P2D_INTERVALS]))))
    checked = 0
    for predictor, analysis_id in REPRODUCTION.items():
        for m in METRICS:
            stat = row_statistic(p2d, pop["scores"][predictor][m], pop, counts)
            p_rows = [r for r in perf if r["analysis_id"] == analysis_id and r["model"] == MODEL and r["metric"] == m]
            require(len(p_rows) == 1, f"{analysis_id}/{m}: expected one signal_performance row.")
            pr = p_rows[0]
            require(pr["population"] == "delta_eligible" and pr["performance_estimated"] == "True",
                    f"{analysis_id}/{m}: unexpected population or status.")
            require((int(pr["n"]), int(pr["positives"]), int(pr["negatives"]), int(pr["eligible_clusters"]),
                     int(pr["positive_clusters"])) == tuple(EXPECTED_SUPPORT.values()),
                    f"{analysis_id}/{m}: support differs.")
            for statistic in ("AUROC", "AUPRC"):
                require(parse_float(pr[statistic.lower()]) == stat[statistic],
                        f"{analysis_id}/{m}/{statistic}: point estimate does not reproduce exactly.")
                i_rows = [r for r in ints if r["analysis_id"] == analysis_id and r["model"] == MODEL
                          and r["metric"] == m and r["statistic"] == statistic]
                require(len(i_rows) == 1, f"{analysis_id}/{m}/{statistic}: expected one interval row.")
                ir = i_rows[0]
                iv = p2d.interval(stat[f"{statistic}_boot"], stat["valid"], BOOT)
                require(parse_float(ir["point_estimate"]) == stat[statistic]
                        and int(ir["bootstrap_replicates"]) == BOOT["bootstrap_replicates"]
                        and int(ir["valid_replicates"]) == iv["valid_replicates"]
                        and int(ir["invalid_replicates"]) == iv["invalid_replicates"]
                        and ir["ci_estimable"] == str(iv["ci_estimable"])
                        and iv["ci_estimable"]
                        and parse_float(ir["ci_lower"]) == iv["ci_lower"]
                        and parse_float(ir["ci_upper"]) == iv["ci_upper"],
                        f"{analysis_id}/{m}/{statistic}: interval does not reproduce exactly.")
                checked += 1
    return checked


# --------------------------------------------------------------------------
# Analysis E: within-sample concordance (protocol section 8)
# --------------------------------------------------------------------------

def pair_outcomes(xp: np.ndarray, xn: np.ndarray) -> np.ndarray:
    """Matrix of +1 (positive row higher), 0 (tie), -1 (negative row higher), by direct comparison."""
    above = xp[:, None] > xn[None, :]
    below = xp[:, None] < xn[None, :]
    return np.where(above, 1, np.where(below, -1, 0)).astype(np.int64)


def tie_only_changes(a: np.ndarray, b: np.ndarray, context: str) -> int:
    """Count pairs whose ordering differs between two predictors; any direct reversal is a hard failure."""
    require(a.shape == b.shape, f"{context}: pair-order matrices differ in shape.")
    changed = a != b
    reversed_pairs = changed & (a != 0) & (b != 0)
    require(not reversed_pairs.any(),
            f"{context}: {int(reversed_pairs.sum())} within-sample pair(s) reverse order between R_current and "
            "Delta_clean (+1 <-> -1); only tie-induced changes are admissible.")
    return int(changed.sum())


def concordance_vectorized(xp: np.ndarray, xn: np.ndarray) -> tuple:
    greater = int((xp[:, None] > xn[None, :]).sum())
    ties = int((xp[:, None] == xn[None, :]).sum())
    pairs = xp.size * xn.size
    return (greater + 0.5 * ties) / pairs, greater, ties, pairs - greater - ties


def concordance_enumerated(xp: list, xn: list) -> float:
    total = 0.0
    for p in xp:
        for q in xn:
            total += 1.0 if p > q else (0.5 if p == q else 0.0)
    return total / (len(xp) * len(xn))


def support_status(n_inf: int) -> str:
    if n_inf == 0:
        return "not_estimable"
    if n_inf < MIN_INFORMATIVE_FOR_INTERVAL:
        return "descriptive_point_only"
    return "interval_estimated"


def aggregate_diagnostics(per_sample_diag: list) -> tuple:
    """Metric-level equality flag (all samples identical) and total tie-affected pairs (sum over samples)."""
    return (all(d["identical_to_other_predictor"] for d in per_sample_diag),
            sum(d["float_tie_affected_pairs"] for d in per_sample_diag))


def verify_within_diagnostics(per_sample: list, summary: list) -> None:
    """Hard gate: every summary row equals the aggregation of its metric's per-sample diagnostics."""
    for entry in summary:
        rows = [r for r in per_sample if r["metric"] == entry["metric"]]
        for g in {r["sample_group_key"] for r in rows}:
            pair = [r for r in rows if r["sample_group_key"] == g]
            require(sorted(r["predictor_type"] for r in pair) == sorted(PREDICTORS_WITHIN)
                    and len({(r["identical_to_other_predictor"], r["float_tie_affected_pairs"]) for r in pair}) == 1,
                    f"{entry['metric']}/{g}: per-sample diagnostic differs between predictor rows.")
            c = {r["predictor_type"]: r["c_g"] for r in pair}
            require(pair[0]["identical_to_other_predictor"] == (c["R_current"] == c["Delta_clean"]),
                    f"{entry['metric']}/{g}: equality flag differs from the stored concordances.")
        per_metric = [r for r in rows if r["predictor_type"] == PREDICTORS_WITHIN[0]]
        identical, affected = aggregate_diagnostics(per_metric)
        require(entry["identical_to_other_predictor"] == identical,
                f"{entry['metric']}/{entry['predictor_type']}: summary equality flag != per-sample aggregation.")
        require(entry["float_tie_affected_pairs"] == affected,
                f"{entry['metric']}/{entry['predictor_type']}: summary affected pairs != per-sample sum.")


def within_sample(pop: dict, counts: np.ndarray, p2d) -> dict:
    labels, groups = pop["labels"], pop["groups"]
    rows_by_group = {}
    for i, g in enumerate(groups):
        rows_by_group.setdefault(g, []).append(i)
    informative = [g for g in UNIVERSE if g in rows_by_group
                   and any(labels[i] for i in rows_by_group[g]) and any(not labels[i] for i in rows_by_group[g])]
    n_inf = len(informative)
    status = support_status(n_inf)
    per_sample, summary = [], []
    predictor_scores = {"R_current": pop["scores"]["current"], "Delta_clean": pop["scores"]["delta"]}
    inf_index = np.array([UNIVERSE.index(g) for g in informative], dtype=np.int64)
    for m in METRICS:
        c_values = {}
        for ptype in PREDICTORS_WITHIN:
            x = predictor_scores[ptype][m]
            c = []
            for g in informative:
                pos = np.array([x[i] for i in rows_by_group[g] if labels[i]])
                neg = np.array([x[i] for i in rows_by_group[g] if not labels[i]])
                cg, greater, ties, lesser = concordance_vectorized(pos, neg)
                require(cg == concordance_enumerated(pos.tolist(), neg.tolist()),
                        f"{g}/{m}/{ptype}: concordance differs from explicit enumeration.")
                c.append(cg)
                idx_p = [i for i in rows_by_group[g] if labels[i]]
                idx_n = [i for i in rows_by_group[g] if not labels[i]]
                per_sample.append({"sample_group_key": g, "metric_order": METRICS.index(m) + 1, "metric": m,
                                   "predictor_type": ptype, "positive_rows": int(pos.size),
                                   "negative_rows": int(neg.size), "pairs": int(pos.size * neg.size),
                                   "pairs_sharing_family": sum(pop["families"][p] == pop["families"][q]
                                                               for p in idx_p for q in idx_n),
                                   "pairs_sharing_stage": sum(pop["stages"][p] == pop["stages"][q]
                                                              for p in idx_p for q in idx_n),
                                   "concordant_pairs": greater, "tied_pairs": ties, "discordant_pairs": lesser,
                                   "c_g": cg})
            c_values[ptype] = np.array(c, dtype=np.float64)
        # Per-sample diagnostic (protocol section 8): R_current and Delta_clean must order every within-sample pair
        # identically except for tie-induced changes; a direct reversal is a hard failure in tie_only_changes().
        diag = {}
        for k, g in enumerate(informative):
            idx_p = [i for i in rows_by_group[g] if labels[i]]
            idx_n = [i for i in rows_by_group[g] if not labels[i]]
            a = pair_outcomes(predictor_scores["R_current"][m][idx_p], predictor_scores["R_current"][m][idx_n])
            b = pair_outcomes(predictor_scores["Delta_clean"][m][idx_p], predictor_scores["Delta_clean"][m][idx_n])
            diag[g] = {"identical_to_other_predictor":
                       bool(c_values["R_current"][k] == c_values["Delta_clean"][k]),
                       "float_tie_affected_pairs": tie_only_changes(a, b, f"{m}/{g}")}
        for row in per_sample:
            if row["metric"] == m:
                row.update(diag[row["sample_group_key"]])
        identical, affected = aggregate_diagnostics(list(diag.values()))
        require(identical == bool(np.array_equal(c_values["R_current"], c_values["Delta_clean"])),
                f"{m}: metric-level equality flag differs from the per-sample concordance vectors.")
        for ptype in PREDICTORS_WITHIN:
            entry = {"metric_order": METRICS.index(m) + 1, "metric": m, "predictor_type": ptype,
                     "informative_samples": n_inf, "support_status": status, "macro_concordance": None,
                     "ci_lower": None, "ci_upper": None, "ci_status": None, "valid_bootstrap": None,
                     "invalid_bootstrap": None, "valid_fraction": None,
                     "identical_to_other_predictor": identical, "float_tie_affected_pairs": affected,
                     "boot": None}
            if status == "not_estimable":
                entry["ci_status"] = "not estimable (no informative sample)"
            else:
                entry["macro_concordance"] = float(np.mean(c_values[ptype]))
                if status == "descriptive_point_only":
                    entry["ci_status"] = "descriptive, no interval (support rule)"
                else:
                    weights = counts[:, inf_index]
                    denom = weights.sum(axis=1)
                    valid = denom > 0
                    with np.errstate(invalid="ignore", divide="ignore"):
                        boot = np.where(valid, (weights @ c_values[ptype]) / denom, np.nan)
                    iv = p2d.interval(boot, valid, BOOT)
                    entry.update({"valid_bootstrap": iv["valid_replicates"],
                                  "invalid_bootstrap": iv["invalid_replicates"],
                                  "valid_fraction": iv["valid_fraction"], "ci_lower": iv["ci_lower"],
                                  "ci_upper": iv["ci_upper"], "boot": (boot, valid),
                                  "ci_status": "estimated" if iv["ci_estimable"]
                                  else "not estimable (valid fraction < 0.95)"})
            summary.append(entry)
    verify_within_diagnostics(per_sample, summary)
    return {"informative": informative, "n_inf": n_inf, "status": status, "per_sample": per_sample,
            "summary": summary, "rows_by_group": rows_by_group}


# --------------------------------------------------------------------------
# Full evaluation (--run / --check)
# --------------------------------------------------------------------------

def ci_fields(p2d, values: np.ndarray, valid: np.ndarray) -> dict:
    iv = p2d.interval(values, valid, BOOT)
    return {"ci_lower": iv["ci_lower"], "ci_upper": iv["ci_upper"], "valid_replicates": iv["valid_replicates"],
            "invalid_replicates": iv["invalid_replicates"], "valid_fraction": iv["valid_fraction"],
            "ci_status": "estimated" if iv["ci_estimable"] else "not estimable (valid fraction < 0.95)"}


def evaluate(p2d, pop: dict, counts: np.ndarray) -> dict:
    stats = {}
    for predictor in PREDICTORS_ROW:  # Analyses A (clean), B (current), C (delta)
        for m in METRICS:
            s = row_statistic(p2d, pop["scores"][predictor][m], pop, counts)
            s["AUROC_ci"] = ci_fields(p2d, s["AUROC_boot"], s["valid"])
            s["AUPRC_ci"] = ci_fields(p2d, s["AUPRC_boot"], s["valid"])
            stats[(predictor, m)] = s
    validity = stats[("current", METRICS[0])]["valid"]
    require(all(np.array_equal(s["valid"], validity) for s in stats.values()), "Replicate validity differs.")
    paired = {}
    for m in METRICS:  # Analysis D: subtract inside each replicate, same weights
        cur, cln = stats[("current", m)], stats[("clean", m)]
        valid = cur["valid"] & cln["valid"]
        entry = {}
        for statistic in ("AUROC", "AUPRC"):
            diff_boot = np.where(valid, cur[f"{statistic}_boot"] - cln[f"{statistic}_boot"], np.nan)
            entry[statistic] = cur[statistic] - cln[statistic]
            entry[f"{statistic}_boot"] = diff_boot
            entry[f"{statistic}_ci"] = ci_fields(p2d, diff_boot, valid)
        entry["valid"] = valid
        paired[m] = entry
    stage = row_statistic(p2d, pop["stage_score"], pop, counts)  # Analysis F
    stage["AUROC_ci"] = ci_fields(p2d, stage["AUROC_boot"], stage["valid"])
    stage["AUPRC_ci"] = ci_fields(p2d, stage["AUPRC_boot"], stage["valid"])
    within = within_sample(pop, counts, p2d)  # Analysis E
    return {"stats": stats, "paired": paired, "stage": stage, "within": within}


def independent_checks(p2d, pop: dict, ev: dict, draws: np.ndarray) -> dict:
    """Separate code path: pairwise Mann-Whitney, threshold-loop AP, literal cluster-row duplication."""
    checks = {"points": 0, "replicates": 0, "validity": 0, "within_replicates": 0}
    labels = pop["labels"].tolist()
    by_cluster = {}
    for i, c in enumerate(pop["cluster_index"].tolist()):
        by_cluster.setdefault(c, []).append(i)
    pos_cl = {pop["cluster_index"][i] for i, y in enumerate(labels) if y}
    neg_cl = {pop["cluster_index"][i] for i, y in enumerate(labels) if not y}
    valid = np.array([bool(pos_cl & set(d)) and bool(neg_cl & set(d)) for d in draws.tolist()])
    for s in list(ev["stats"].values()) + [ev["stage"]]:
        require(np.array_equal(valid, s["valid"]), "Replicate validity differs from cluster membership.")
    checks["validity"] += 1

    def literal(score: list, b: int) -> tuple:
        idx = [i for c in draws[b] for i in by_cluster.get(int(c), [])]
        ys, ss = [labels[i] for i in idx], [score[i] for i in idx]
        if not 0 < sum(ys) < len(ys):
            return None
        return (p2d.mann_whitney([v for v, t in zip(ss, ys) if t], [v for v, t in zip(ss, ys) if not t]),
                p2d.average_precision_loop(ss, ys))

    series = {(p, m): (pop["scores"][p][m].tolist(), ev["stats"][(p, m)]) for p in PREDICTORS_ROW for m in METRICS}
    series[("stage", "stage_score")] = (pop["stage_score"].tolist(), ev["stage"])
    for (p, m), (score, s) in series.items():
        auc = p2d.mann_whitney([v for v, t in zip(score, labels) if t], [v for v, t in zip(score, labels) if not t])
        ap = p2d.average_precision_loop(score, labels)
        require(abs(s["AUROC"] - auc) <= TOL and abs(s["AUPRC"] - ap) <= TOL, f"{p}/{m}: point estimate check.")
        checks["points"] += 1
        for b in range(N_LITERAL_CHECK):
            lit = literal(score, b)
            if lit is None:
                require(not s["valid"][b], f"{p}/{m}: replicate {b} lacks a class but is valid.")
            else:
                require(s["valid"][b] and abs(s["AUROC_boot"][b] - lit[0]) <= TOL
                        and abs(s["AUPRC_boot"][b] - lit[1]) <= TOL, f"{p}/{m}: replicate {b} literal check.")
            checks["replicates"] += 1
    for m in METRICS:  # Analysis D from literal component values
        cur, cln = pop["scores"]["current"][m].tolist(), pop["scores"]["clean"][m].tolist()
        d = ev["paired"][m]
        require(abs(d["AUROC"] - (ev["stats"][("current", m)]["AUROC"] - ev["stats"][("clean", m)]["AUROC"])) == 0,
                f"{m}: paired point difference.")
        for b in range(N_LITERAL_CHECK):
            lc, ll = literal(cur, b), literal(cln, b)
            if lc is None:
                require(not d["valid"][b], f"{m}: paired replicate {b} validity.")
            else:
                require(abs(d["AUROC_boot"][b] - (lc[0] - ll[0])) <= TOL
                        and abs(d["AUPRC_boot"][b] - (lc[1] - ll[1])) <= TOL, f"{m}: paired replicate {b}.")
            checks["replicates"] += 1
    w = ev["within"]  # Analysis E: literal sample-instance macro average
    if w["status"] == "interval_estimated":
        c_enum = {}
        for e in w["per_sample"]:
            c_enum[(e["sample_group_key"], e["metric"], e["predictor_type"])] = e["c_g"]
        for entry in w["summary"]:
            boot, bvalid = entry["boot"]
            for b in range(N_LITERAL_CHECK):
                inst = [UNIVERSE[c] for c in draws[b] if UNIVERSE[c] in w["informative"]]
                if not inst:
                    require(not bvalid[b], "Within-sample replicate validity.")
                else:
                    lit = sum(c_enum[(g, entry["metric"], entry["predictor_type"])] for g in inst) / len(inst)
                    require(bvalid[b] and abs(boot[b] - lit) <= TOL, "Within-sample literal replicate check.")
                checks["within_replicates"] += 1
    return checks


# --------------------------------------------------------------------------
# Output tables
# --------------------------------------------------------------------------

def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        require(math.isfinite(float(value)), "Non-finite value in an output.")
        return repr(float(value))
    return str(value)


def render_csv(columns: list, rows: list) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for r in rows:
        require(set(r) >= set(columns), "Output row lacks columns.")
        writer.writerow([cell(r[c]) for c in columns])
    return buf.getvalue()


def location(lo, hi, ref: float) -> str:
    if lo is None or hi is None:
        return "-"
    if lo > ref:
        return "entirely above"
    if hi < ref:
        return "entirely below"
    return "includes"


def build_tables(pop: dict, ev: dict) -> dict:
    labels, groups, fams, stages = pop["labels"], pop["groups"], pop["families"], pop["stages"]
    w = ev["within"]
    support_rows = []
    for k, g in enumerate(UNIVERSE):
        idx = w["rows_by_group"].get(g, [])
        pos = [i for i in idx if labels[i]]
        neg = [i for i in idx if not labels[i]]
        row = {"universe_index": k, "sample_group_key": g, "eligible_rows": len(idx), "positive_rows": len(pos),
               "negative_rows": len(neg), "mild_rows": sum(stages[i] == "mild" for i in idx),
               "medium_rows": sum(stages[i] == "medium" for i in idx),
               "informative_for_within_sample": g in w["informative"],
               "within_sample_pairs": len(pos) * len(neg) if g in w["informative"] else 0,
               "pairs_sharing_family": sum(fams[p] == fams[q] for p in pos for q in neg) if g in w["informative"] else 0,
               "pairs_sharing_stage": sum(stages[p] == stages[q] for p in pos for q in neg) if g in w["informative"] else 0}
        for f in FAMILIES:
            row[f"{f}_rows"] = sum(fams[i] == f for i in idx)
        support_rows.append(row)
    require(sum(r["eligible_rows"] for r in support_rows) == pop["support"]["n"], "Support table total.")
    family_stage = []
    for f in FAMILIES:
        for st in STAGES:
            idx = [i for i in range(len(groups)) if fams[i] == f and stages[i] == st]
            family_stage.append({"family": f, "stage": st, "rows": len(idx),
                                 "positive": sum(bool(labels[i]) for i in idx),
                                 "negative": sum(not labels[i] for i in idx)})
    require(sum(r["rows"] for r in family_stage) == pop["support"]["n"], "Family x stage total.")

    sup = pop["support"]
    prevalence = sup["positive"] / sup["n"]
    perf = []
    for k, m in enumerate(METRICS, 1):
        row = {"metric_order": k, "metric": m, "risk_sign": int(SIGN[m]), "n": sup["n"], "positive": sup["positive"],
               "negative": sup["negative"], "clusters": sup["eligible_clusters"],
               "positive_clusters": sup["positive_clusters"], "prevalence": prevalence}
        for p in PREDICTORS_ROW:
            s = ev["stats"][(p, m)]
            for statistic in ("AUROC", "AUPRC"):
                ci = s[f"{statistic}_ci"]
                base = f"{p}_{statistic}"
                row.update({base: s[statistic], f"{base}_ci_lower": ci["ci_lower"], f"{base}_ci_upper": ci["ci_upper"],
                            f"{base}_ci_status": ci["ci_status"], f"{base}_valid_replicates": ci["valid_replicates"],
                            f"{base}_invalid_replicates": ci["invalid_replicates"]})
        perf.append(row)
    paired = []
    for k, m in enumerate(METRICS, 1):
        d = ev["paired"][m]
        row = {"metric_order": k, "metric": m}
        for statistic in ("AUROC", "AUPRC"):
            ci = d[f"{statistic}_ci"]
            base = f"current_minus_clean_{statistic}"
            row.update({base: d[statistic], f"{base}_ci_lower": ci["ci_lower"], f"{base}_ci_upper": ci["ci_upper"],
                        f"{base}_ci_status": ci["ci_status"]})
        ci = d["AUROC_ci"]
        row.update({"valid_bootstrap": ci["valid_replicates"], "invalid_bootstrap": ci["invalid_replicates"],
                    "valid_fraction": ci["valid_fraction"]})
        paired.append(row)
    st = ev["stage"]
    stage_rows = [{"predictor": "stage_score (mild = 1, medium = 2)", "n": sup["n"], "positive": sup["positive"],
                   "negative": sup["negative"], "prevalence": prevalence,
                   "AUROC": st["AUROC"], "AUROC_ci_lower": st["AUROC_ci"]["ci_lower"],
                   "AUROC_ci_upper": st["AUROC_ci"]["ci_upper"], "AUROC_ci_status": st["AUROC_ci"]["ci_status"],
                   "AUPRC": st["AUPRC"], "AUPRC_ci_lower": st["AUPRC_ci"]["ci_lower"],
                   "AUPRC_ci_upper": st["AUPRC_ci"]["ci_upper"], "AUPRC_ci_status": st["AUPRC_ci"]["ci_status"],
                   "valid_replicates": st["AUROC_ci"]["valid_replicates"],
                   "invalid_replicates": st["AUROC_ci"]["invalid_replicates"]}]
    within_rows = [{k: v for k, v in e.items() if k != "boot"} for e in w["summary"]]
    order = {g: i for i, g in enumerate(UNIVERSE)}
    sample_rows = sorted(w["per_sample"], key=lambda e: (order[e["sample_group_key"]], e["metric_order"],
                                                         PREDICTORS_WITHIN.index(e["predictor_type"])))
    return {"support": support_rows, "family_stage": family_stage, "perf": perf, "paired": paired,
            "stage": stage_rows, "within": within_rows, "sample_level": sample_rows}


COLUMNS = {
    "rq2_support.csv": ["universe_index", "sample_group_key", "eligible_rows", "positive_rows", "negative_rows",
                        "mild_rows", "medium_rows", *[f"{f}_rows" for f in FAMILIES],
                        "informative_for_within_sample", "within_sample_pairs", "pairs_sharing_family",
                        "pairs_sharing_stage"],
    "rq2_family_stage_support.csv": ["family", "stage", "rows", "positive", "negative"],
    "rq2_signal_performance.csv": ["metric_order", "metric", "risk_sign", "n", "positive", "negative", "clusters",
                                   "positive_clusters", "prevalence",
                                   *[f"{p}_{s}{suffix}" for p in PREDICTORS_ROW for s in ("AUROC", "AUPRC")
                                     for suffix in ("", "_ci_lower", "_ci_upper", "_ci_status", "_valid_replicates",
                                                    "_invalid_replicates")]],
    "rq2_paired_differences.csv": ["metric_order", "metric",
                                   *[f"current_minus_clean_{s}{suffix}" for s in ("AUROC", "AUPRC")
                                     for suffix in ("", "_ci_lower", "_ci_upper", "_ci_status")],
                                   "valid_bootstrap", "invalid_bootstrap", "valid_fraction"],
    "rq2_within_sample_concordance.csv": ["metric_order", "metric", "predictor_type", "informative_samples",
                                          "support_status", "macro_concordance", "ci_lower", "ci_upper",
                                          "ci_status", "valid_bootstrap", "invalid_bootstrap", "valid_fraction",
                                          "identical_to_other_predictor", "float_tie_affected_pairs"],
    "rq2_within_sample_sample_level.csv": ["sample_group_key", "metric_order", "metric", "predictor_type",
                                           "positive_rows", "negative_rows", "pairs", "pairs_sharing_family",
                                           "pairs_sharing_stage", "concordant_pairs",
                                           "tied_pairs", "discordant_pairs", "c_g", "identical_to_other_predictor",
                                           "float_tie_affected_pairs"],
    "rq2_stage_baseline.csv": ["predictor", "n", "positive", "negative", "prevalence", "AUROC", "AUROC_ci_lower",
                               "AUROC_ci_upper", "AUROC_ci_status", "AUPRC", "AUPRC_ci_lower", "AUPRC_ci_upper",
                               "AUPRC_ci_status", "valid_replicates", "invalid_replicates"],
}
TABLE_KEYS = {"rq2_support.csv": "support", "rq2_family_stage_support.csv": "family_stage",
              "rq2_signal_performance.csv": "perf", "rq2_paired_differences.csv": "paired",
              "rq2_within_sample_concordance.csv": "within", "rq2_within_sample_sample_level.csv": "sample_level",
              "rq2_stage_baseline.csv": "stage"}


# --------------------------------------------------------------------------
# Report (protocol sections 10-12)
# --------------------------------------------------------------------------

def f3(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def ci3(lo, hi, status) -> str:
    return f"[{lo:.3f}, {hi:.3f}]" if lo is not None and hi is not None else status


def md_table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def render_report(pop: dict, ev: dict, t: dict, checks: dict) -> str:
    sup, w = pop["support"], ev["within"]
    L = ["# RQ2: static difficulty versus within-sample change (3B, one-step target)", "",
         f"Generated by `{THIS_SCRIPT.as_posix()}` under the frozen protocol "
         f"`{PROTOCOL_PATH.as_posix()}` (`{PROTOCOL_VERSION}`, commit `{PROTOCOL_COMMIT}`, SHA-256 of LF bytes "
         f"`{FROZEN_DOCS_SHA256[PROTOCOL_PATH]}`).", "",
         "**Status.** RQ2 is a pre-specified corrective analysis within an exploratory pilot (protocol section 12). "
         "It is not an independent confirmatory test. Analysis B reproduces the already observed Phase-2D entry S4 "
         "(3B) and Analysis C reproduces S2 (3B); writing the protocol did not make those values unseen. New in this "
         "analysis are the same-row clean baseline (A), the paired current-minus-clean difference (D), the "
         "within-sample concordance (E) and the stage-only baseline (F).", "",
         "**Scope.** Qwen2.5-VL-3B only; frozen one-step target (`target_next_stage_failure`: C->W positive, C->C "
         "negative); currently exact-match-correct mild and medium FROM stages; the five frozen uncertainty metrics; "
         "exact-match correctness unchanged. 7B is excluded (`INTERPRETATION_BOUNDARIES.md` sections 2-4).", "",
         "## 1. Inputs and provenance", ""]
    L += md_table(["file", "SHA-256 (LF bytes)"], [[f"`{p.as_posix()}`", f"`{h}`"] for p, h in INPUT_SHA256.items()])
    L += ["", f"- Draw matrix: `numpy.random.Generator(numpy.random.PCG64({BOOT['bootstrap_seed']})).integers(0, 20, "
          f"size=({BOOT['bootstrap_replicates']}, 20))`, SHA-256 `{DRAW_SHA256}`, shared by every metric, predictor "
          "and analysis. A cluster drawn k times contributes its rows k times.",
          "- 95% percentile intervals (numpy `linear`) over valid replicates; reported as not estimable if the valid "
          "fraction is below 0.95. With 20 clusters (9 positive) intervals may under-cover; they are descriptive.", "",
          "## 2. Population and support", "",
          f"FACT: {sup['n']} rows ({sup['positive']} C->W / {sup['negative']} C->C), {sup['eligible_clusters']} "
          f"eligible sample clusters, {sup['positive_clusters']} positive sample clusters (equal to the frozen "
          "support). No family, sample, post-recovery row or unusual answer was removed.", ""]
    L += md_table(["family", "stage", "rows", "positive", "negative"],
                  [[r["family"], r["stage"], r["rows"], r["positive"], r["negative"]] for r in t["family_stage"]])
    L += ["", "Per-sample support (`rq2_support.csv`):", ""]
    L += md_table(["sample_group_key", "rows", "pos", "neg", "mild", "medium", "informative", "pairs",
                   "pairs same family", "pairs same stage"],
                  [[f"`{r['sample_group_key']}`", r["eligible_rows"], r["positive_rows"], r["negative_rows"],
                    r["mild_rows"], r["medium_rows"], r["informative_for_within_sample"], r["within_sample_pairs"],
                    r["pairs_sharing_family"], r["pairs_sharing_stage"]] for r in t["support"]])
    L += ["", "## 3. TABLE RQ2-A: static (R_clean) vs current (R_current) vs change (Delta_clean)", "",
          f"Common population for every metric and predictor: n = {sup['n']}, positive = {sup['positive']}, "
          f"negative = {sup['negative']}, eligible clusters = {sup['eligible_clusters']}, positive clusters = "
          f"{sup['positive_clusters']}, prevalence = {f3(sup['positive'] / sup['n'])}.", "",
          "AUROC reference value 0.5. AUPRC is secondary descriptive evidence, shown beside the observed prevalence; "
          "AUPRC intervals are not classified against prevalence (bootstrap replicates can differ in prevalence). "
          "AUROC and AUPRC share one replicate validity (same labels and population); the valid / invalid counts "
          "below were verified identical for both statistics.", ""]
    rows = []
    for r in t["perf"]:
        for p, label in zip(PREDICTORS_ROW, ("A: R_clean", "B: R_current", "C: Delta_clean")):
            require(r[f"{p}_AUROC_valid_replicates"] == r[f"{p}_AUPRC_valid_replicates"]
                    and r[f"{p}_AUROC_invalid_replicates"] == r[f"{p}_AUPRC_invalid_replicates"],
                    f"{r['metric']}/{p}: AUROC and AUPRC replicate validity differ.")
            rows.append([r["metric_order"], f"`{r['metric']}`", label, f3(r[f"{p}_AUROC"]),
                         ci3(r[f"{p}_AUROC_ci_lower"], r[f"{p}_AUROC_ci_upper"], r[f"{p}_AUROC_ci_status"]),
                         location(r[f"{p}_AUROC_ci_lower"], r[f"{p}_AUROC_ci_upper"], 0.5), f3(r[f"{p}_AUPRC"]),
                         ci3(r[f"{p}_AUPRC_ci_lower"], r[f"{p}_AUPRC_ci_upper"], r[f"{p}_AUPRC_ci_status"]),
                         f3(r["prevalence"]), r[f"{p}_AUROC_valid_replicates"], r[f"{p}_AUROC_invalid_replicates"]])
    L += md_table(["#", "metric", "predictor", "AUROC", "AUROC 95% CI", "CI vs 0.5", "AUPRC", "AUPRC 95% CI",
                   "prevalence", "valid", "invalid"], rows)
    L += ["", "## 4. TABLE RQ2-B: paired current-minus-clean differences (Analysis D)", "",
          "Differences are computed inside each bootstrap replicate on identical weights; interval endpoints are "
          "never subtracted. Reference value 0.", ""]
    L += md_table(["#", "metric", "AUROC diff", "95% CI", "CI vs 0", "AUPRC diff", "95% CI", "CI vs 0", "valid",
                   "invalid"],
                  [[r["metric_order"], f"`{r['metric']}`", f3(r["current_minus_clean_AUROC"]),
                    ci3(r["current_minus_clean_AUROC_ci_lower"], r["current_minus_clean_AUROC_ci_upper"],
                        r["current_minus_clean_AUROC_ci_status"]),
                    location(r["current_minus_clean_AUROC_ci_lower"], r["current_minus_clean_AUROC_ci_upper"], 0.0),
                    f3(r["current_minus_clean_AUPRC"]),
                    ci3(r["current_minus_clean_AUPRC_ci_lower"], r["current_minus_clean_AUPRC_ci_upper"],
                        r["current_minus_clean_AUPRC_ci_status"]),
                    location(r["current_minus_clean_AUPRC_ci_lower"], r["current_minus_clean_AUPRC_ci_upper"], 0.0),
                    r["valid_bootstrap"], r["invalid_bootstrap"]] for r in t["paired"]])
    L += ["", "## 5. TABLE RQ2-C: within-sample concordance (Analysis E)", "",
          f"FACT: informative samples (at least one C->W and one C->C row within the population): {w['n_inf']}. "
          f"Support status: `{w['status']}`. Rule (protocol section 8): 0 -> not estimable; 1-3 -> point estimate "
          "only, no interval, and Analysis E cannot support Pattern B or C; 4 or more -> point estimate and bootstrap "
          "interval. The >= 4 rule is a conservative support rule carried over from the Phase-2D small-cluster "
          "convention; it is not a hypothesis-test cut-off.", "",
          "Within one sample R_clean is constant, so R_current and Delta_clean order every within-sample pair "
          "identically except for floating-point ties. Their concordances are one evidence source, not two.", ""]
    L += md_table(["#", "metric", "predictor", "informative", "macro concordance", "95% CI", "CI vs 0.5", "valid",
                   "invalid", "identical to other predictor", "float-tie affected pairs"],
                  [[r["metric_order"], f"`{r['metric']}`", r["predictor_type"], r["informative_samples"],
                    f3(r["macro_concordance"]), ci3(r["ci_lower"], r["ci_upper"], r["ci_status"]),
                    location(r["ci_lower"], r["ci_upper"], 0.5),
                    "-" if r["valid_bootstrap"] is None else r["valid_bootstrap"],
                    "-" if r["invalid_bootstrap"] is None else r["invalid_bootstrap"],
                    r["identical_to_other_predictor"], r["float_tie_affected_pairs"]] for r in t["within"]])
    L += ["", "Sample-level concordances: `rq2_within_sample_sample_level.csv`. Within-sample pairs can span "
          "different families and stages of the same sample (pair counts sharing a family or stage are in section 2); "
          "between-sample difficulty is held constant, family and stage are not.", "",
          "## 6. TABLE RQ2-D: stage-only baseline (Analysis F)", ""]
    s = t["stage"][0]
    L += md_table(["predictor", "n / pos / neg", "AUROC", "95% CI", "CI vs 0.5", "AUPRC", "95% CI", "prevalence",
                   "valid", "invalid"],
                  [[s["predictor"], f"{s['n']} / {s['positive']} / {s['negative']}", f3(s["AUROC"]),
                    ci3(s["AUROC_ci_lower"], s["AUROC_ci_upper"], s["AUROC_ci_status"]),
                    location(s["AUROC_ci_lower"], s["AUROC_ci_upper"], 0.5), f3(s["AUPRC"]),
                    ci3(s["AUPRC_ci_lower"], s["AUPRC_ci_upper"], s["AUPRC_ci_status"]), f3(s["prevalence"]),
                    s["valid_replicates"], s["invalid_replicates"]]])
    L += ["", "Stage-only context (protocol section 11): the stage-only AUROC is shown beside the current-stage "
          "(Analysis B) AUROC of every metric in section 7. If the reviewed interpretation judges them comparable, any "
          "Pattern B or C statement must say that position in the corruption sequence alone carries comparable ranking "
          "information and be qualified accordingly.", "",
          "## 7. Evidence components, metric by metric (descriptive interval location only)", "",
          "E1 = Analysis A (R_clean AUROC vs 0.5); E2 = Analysis D (paired AUROC difference vs 0); E3 = Analysis C "
          "(Delta_clean AUROC vs 0.5); E4 = Analysis E (macro concordance vs 0.5, only when interval-estimable); "
          "context: Analysis B and Analysis F.", ""]
    rows = []
    for r_perf, r_pair in zip(t["perf"], t["paired"]):
        m = r_perf["metric"]
        e4 = [r for r in t["within"] if r["metric"] == m and r["predictor_type"] == "R_current"][0]
        rows.append([r_perf["metric_order"], f"`{m}`",
                     location(r_perf["clean_AUROC_ci_lower"], r_perf["clean_AUROC_ci_upper"], 0.5),
                     location(r_pair["current_minus_clean_AUROC_ci_lower"],
                              r_pair["current_minus_clean_AUROC_ci_upper"], 0.0),
                     location(r_perf["delta_AUROC_ci_lower"], r_perf["delta_AUROC_ci_upper"], 0.5),
                     location(e4["ci_lower"], e4["ci_upper"], 0.5) if e4["ci_status"] == "estimated"
                     else e4["ci_status"],
                     f"{f3(r_perf['current_AUROC'])} ({location(r_perf['current_AUROC_ci_lower'], r_perf['current_AUROC_ci_upper'], 0.5)})",
                     f"{f3(s['AUROC'])} ({location(s['AUROC_ci_lower'], s['AUROC_ci_upper'], 0.5)})"])
    L += md_table(["#", "metric", "E1 clean", "E2 current - clean", "E3 change", "E4 within-sample",
                   "B current AUROC", "F stage-only AUROC"], rows)
    L += ["", "Known redundancy: for single-token answers mean probability = min probability and mean entropy = max "
          "entropy (`PHASE2D_METHODS.md` section 16); agreement between those metric pairs is not independent "
          "confirmation.", "",
          "## 8. Interpretation framework (protocol section 11)", "",
          "Patterns A-D are pre-specified interpretive archetypes, not an automatic classification algorithm. "
          "**This evaluator does not assign a pattern label.** A label may be used only in a separately reviewed "
          "interpretation, only when the evidence above is qualitatively coherent across multiple metrics (with the "
          "redundancy caveat), with no metric-count rule, never on the basis of a single metric, and with Pattern D "
          "(inconclusive) whenever the metrics materially disagree.", "",
          "- **A. Predominantly static difficulty:** E1 intervals entirely above 0.5; E2 intervals include 0; E3 and "
          "E4 weak or uncertain. Wording: \"the apparent next-stage discrimination may largely reflect pre-existing "
          "sample difficulty visible at clean\".",
          "- **B. Within-sample stage-varying information:** E3 entirely above 0.5 and/or E2 entirely above 0 and/or "
          "E4 entirely above 0.5 (E4 only with at least 4 informative samples). Wording: \"within this pilot, "
          "within-sample stage-varying information under corruption contributes to next-stage failure discrimination "
          "beyond static clean difficulty\".",
          "- **C. Mixed:** E1 shows discrimination and at least one of E2/E3/E4 also shows within-sample or "
          "incremental evidence. Where E1 shows discrimination, B-type evidence is reported as C.",
          "- **D. Inconclusive:** intervals broad and spanning the reference for the deciding components, valid "
          "fraction below 0.95, or metrics materially disagree.", "",
          "Pattern B or C evidence is consistent with degradation-related warning information but does not by itself "
          "isolate corruption as a causal mechanism, because within-sample comparisons can still differ in corruption "
          "family and stage. Wording is limited to \"associated with\", \"discriminates\" and \"within this frozen "
          "20-sample pilot\" (`INTERPRETATION_BOUNDARIES.md` section 10). No p-values or hypothesis tests are "
          "computed.", "",
          "## 9. Deferred (separate protocols)", "",
          "7B semantic correctness / response-format sensitivity; repetition-penalty / EOS frequency; post-recovery "
          "sensitivity; ground-truth synonym / hypernym issues; label-free deployable population; token-diagnostic "
          "warning features; delta-from-previous and future-target variants of RQ2; larger-sample validation.", "",
          "## 10. Validation", "",
          "- Protocol, frozen research documents, inputs, Phase-2D statistics module and draw matrix verified by "
          "SHA-256 before any statistic was computed.",
          "- Primary population support equal to the frozen values; four clean family copies identical for every "
          "sample and metric; Delta_clean == R_current - R_clean exactly for all 130 x 5 cells.",
          f"- Analyses B and C reproduce the existing 3B S4 and S2 point estimates and intervals exactly "
          f"({checks['reproduction']} statistic/metric pairs).",
          f"- Independent path: {checks['points']} point estimates by pairwise Mann-Whitney and threshold-loop average "
          f"precision; {checks['replicates']} bootstrap replicates (including paired differences) by literal "
          f"cluster-row duplication; {checks['within_replicates']} within-sample replicates by literal sample-instance "
          "averaging; every per-sample concordance by explicit pair enumeration; replicate validity from cluster "
          "membership.",
          "- No model fitted; no token-diagnostic file read; labels and metric values unchanged.",
          f"- `python {THIS_SCRIPT.as_posix()} --check` regenerates every output byte-identically.", ""]
    return "\n".join(L)


def scan_report(text: str) -> None:
    for pattern in FORBIDDEN_REPORT:
        require(not re.search(pattern, text, flags=re.I), f"Report contains forbidden wording: {pattern}")


# --------------------------------------------------------------------------
# Unit tests (synthetic data only)
# --------------------------------------------------------------------------

def unit_tests(p2d) -> int:
    n = 0
    c, g, t, d = concordance_vectorized(np.array([1.0, 2.0]), np.array([1.0]))
    require((c, g, t, d) == (0.75, 1, 1, 0) and concordance_enumerated([1.0, 2.0], [1.0]) == 0.75, "concordance")
    n += 1
    po = pair_outcomes(np.array([1.0, 2.0, 0.5]), np.array([1.0]))
    require(po.tolist() == [[0], [1], [-1]] and po.dtype == np.int64, "pair_outcomes")
    n += 1
    require(tie_only_changes(np.array([[1, 0, -1]]), np.array([[0, 0, -1]]), "test") == 1, "tie-only change")
    n += 1
    for a_, b_ in (([[1]], [[-1]]), ([[-1]], [[1]])):
        try:
            tie_only_changes(np.array(a_), np.array(b_), "test")
            raise AssertionError
        except RQ2Error:
            n += 1
    # Per-sample diagnostics and their metric-level aggregation.
    diag_rows = []
    for g, cr, cd, aff in (("s1", 0.75, 0.75, 0), ("s2", 1.0, 0.75, 1)):  # identical / permitted strict-to-tie
        for ptype, cg in (("R_current", cr), ("Delta_clean", cd)):
            diag_rows.append({"sample_group_key": g, "metric": "m", "predictor_type": ptype, "c_g": cg,
                              "identical_to_other_predictor": cr == cd, "float_tie_affected_pairs": aff})
    require(aggregate_diagnostics([r for r in diag_rows if r["predictor_type"] == "R_current"]) == (False, 1),
            "aggregate_diagnostics")
    n += 1
    good = [{"metric": "m", "predictor_type": p, "identical_to_other_predictor": False, "float_tie_affected_pairs": 1}
            for p in PREDICTORS_WITHIN]
    verify_within_diagnostics(diag_rows, good)
    n += 1
    for bad in ({"identical_to_other_predictor": True}, {"float_tie_affected_pairs": 0}):
        try:
            verify_within_diagnostics(diag_rows, [{**good[0], **bad}])
            raise AssertionError
        except RQ2Error:
            n += 1
    try:  # a stored flag inconsistent with the stored concordances is rejected
        verify_within_diagnostics([{**r, "identical_to_other_predictor": True} if r["sample_group_key"] == "s2" else r
                                   for r in diag_rows], [{**good[0], "float_tie_affected_pairs": 1}])
        raise AssertionError
    except RQ2Error:
        n += 1
    for k, want in ((0, "not_estimable"), (1, "descriptive_point_only"), (3, "descriptive_point_only"),
                    (4, "interval_estimated"), (9, "interval_estimated")):
        require(support_status(k) == want, f"support_status({k})")
        n += 1
    score = np.array([0.1, 0.4, 0.4, 0.8, 0.2])
    y = np.array([False, True, False, True, False])
    a, p, v = p2d.auroc_auprc(score, y, np.ones((1, 5)))
    require(abs(a[0] - p2d.mann_whitney([0.4, 0.8], [0.1, 0.4, 0.2])) <= TOL
            and abs(p[0] - p2d.average_precision_loop(score.tolist(), y.tolist())) <= TOL and v[0], "auroc_auprc")
    n += 1
    weights = np.array([[2.0, 1.0, 0.0]])
    cg = np.array([1.0, 0.5, 0.0])
    require((weights @ cg)[0] / weights.sum() == 2.5 / 3, "macro weighting")
    n += 1
    for lo, hi, ref, want in ((0.6, 0.9, 0.5, "entirely above"), (0.4, 0.9, 0.5, "includes"),
                              (-0.3, -0.1, 0.0, "entirely below"), (None, None, 0.5, "-")):
        require(location(lo, hi, ref) == want, "location")
        n += 1
    a_, b_ = 0.3, 0.7
    for s_ in (-1.0, 1.0):
        require(s_ * (a_ - b_) == (s_ * a_) - (s_ * b_), "sign identity")
    n += 1
    for bad in ("this is significant", "p < 0.05", "this outperforms", "uncertainty tracks degradation"):
        try:
            scan_report(bad)
            raise AssertionError
        except RQ2Error:
            n += 1
    require(cell(1.0) == "1.0" and cell(None) == "" and cell(True) == "True", "cell")
    try:
        cell(float("nan"))
        raise AssertionError
    except RQ2Error:
        n += 1
    return n


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def common_gates() -> tuple:
    require(Path.cwd().resolve() == REPO_ROOT, f"Run from the repository root ({REPO_ROOT}).")
    verify_protocol()
    p2d = load_phase2d_statistics()
    tests = unit_tests(p2d)
    pop = load_population()
    draws = draw_matrix()
    counts = multiplicities(draws)
    reproduced = reproduction_gate(p2d, pop, counts)
    require(not any("token_diagnostics" in p for p in READ_LOG), "A token-diagnostics file was read.")
    return p2d, pop, draws, counts, {"unit_tests": tests, "reproduction": reproduced}


def full_outputs(p2d, pop, draws, counts, gate_info) -> dict:
    ev = evaluate(p2d, pop, counts)
    checks = independent_checks(p2d, pop, ev, draws)
    checks["reproduction"] = gate_info["reproduction"]
    t = build_tables(pop, ev)
    texts = {name: render_csv(COLUMNS[name], t[TABLE_KEYS[name]]) for name in COLUMNS}
    texts["RQ2_RESULTS.md"] = render_report(pop, ev, t, checks)
    scan_report(texts["RQ2_RESULTS.md"])
    require(tuple(sorted(texts)) == tuple(sorted(OUTPUT_FILES)), "Output set differs from the protocol plan.")
    for name, text in texts.items():
        require(not re.search(r"\b(nan|inf|infinity)\b", text, flags=re.I), f"{name}: NaN/Inf in output.")
    return texts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true", help="structural / integrity gates only")
    mode.add_argument("--run", action="store_true", help="execute RQ2 and write the outputs (first run only)")
    mode.add_argument("--check", action="store_true", help="compare a fresh evaluation with existing outputs")
    return parser.parse_args()


def check_preflight(out_dir: Path) -> str:
    """Filesystem-only gate for --check; reads no output content. Returns '' when a complete set exists."""
    if not out_dir.exists():
        return f"no frozen RQ2 outputs exist yet ({OUT_DIR.as_posix()}/ is absent)"
    if not out_dir.is_dir():
        return f"{OUT_DIR.as_posix()} is not a directory"
    entries = list(out_dir.iterdir())
    names = {p.name for p in entries}
    if names != set(OUTPUT_FILES) or not all(p.is_file() for p in entries):
        return (f"no complete frozen RQ2 output set exists to compare against ({OUT_DIR.as_posix()}/ holds "
                f"{len(entries)} entries; missing {sorted(set(OUTPUT_FILES) - names)}, unexpected "
                f"{sorted(names - set(OUTPUT_FILES))})")
    return ""


def write_outputs(out_dir: Path, texts: dict) -> None:
    """Atomic first write of the exact UTF-8 bytes; every file read back byte-for-byte."""
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp-{os.getpid()}"
    require(not tmp_dir.exists(), f"Temporary directory {tmp_dir} exists.")
    try:
        tmp_dir.mkdir(parents=True)
        for name, text in texts.items():
            expected = text.encode("utf-8")
            with open(tmp_dir / name, "wb") as f:
                f.write(expected)
                f.flush()
                os.fsync(f.fileno())
            require((tmp_dir / name).read_bytes() == expected, f"{name}: read-back bytes differ.")
        require(not out_dir.exists(), f"{OUT_DIR.as_posix()}/ appeared during the run; refusing to overwrite.")
        os.rename(tmp_dir, out_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
    for name, text in texts.items():
        require((out_dir / name).read_bytes() == text.encode("utf-8"), f"{name}: final bytes differ.")


def compare_outputs(out_dir: Path, texts: dict) -> None:
    """Byte-identical comparison of existing outputs with a fresh evaluation (no line-ending normalization)."""
    for name, text in texts.items():
        require((out_dir / name).read_bytes() == text.encode("utf-8"),
                f"{OUT_DIR.as_posix()}/{name} is not byte-identical to a fresh evaluation.")


def main() -> None:
    args = parse_args()
    out_dir = REPO_ROOT / OUT_DIR
    if args.check:
        reason = check_preflight(out_dir)  # filesystem only, before any gate or statistic
        if reason:
            print(f"CHECK: {reason}; nothing to compare. No statistic was computed.")
            sys.exit(3)
        committed_text(THIS_SCRIPT)  # recomputation only by the committed, unmodified evaluator
    if args.run:
        require(not out_dir.exists(), f"{OUT_DIR.as_posix()}/ already exists; refusing to overwrite.")
        committed_text(THIS_SCRIPT)  # the evaluator must be committed and unmodified before execution
    p2d, pop, draws, counts, gate_info = common_gates()
    if args.validate_only:
        print("VALIDATE-ONLY OK: protocol and frozen documents pinned; inputs, Phase-2D statistics module and draw "
              "matrix verified; primary population support equals the frozen values; clean-copy and Delta_clean "
              f"identities hold; S4/S2 reproduction gate passed ({gate_info['reproduction']} statistic/metric pairs); "
              f"{gate_info['unit_tests']} synthetic unit tests passed. No Analysis A, D, E or F quantity was computed.")
        return
    texts = full_outputs(p2d, pop, draws, counts, gate_info)
    if args.check:
        require(check_preflight(out_dir) == "", "Output set changed during the check.")
        compare_outputs(out_dir, texts)
        print(f"CHECK OK: {len(texts)} outputs are byte-identical to a fresh evaluation.")
        return
    write_outputs(out_dir, texts)
    print(f"Wrote {len(texts)} files to {OUT_DIR.as_posix()}/")


if __name__ == "__main__":
    try:
        main()
    except RQ2Error as exc:
        print(f"RQ2 EVALUATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
