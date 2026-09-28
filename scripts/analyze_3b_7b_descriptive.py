"""Descriptive Qwen2.5-VL-3B <-> 7B comparison over the canonical paired dataset.

Reads only the committed results/3b_7b_comparison/paired_conditions.csv
(260 validated paired conditions, built by scripts/build_3b_7b_paired_dataset.py)
and writes descriptive tables, figures and a summary to
results/3b_7b_comparison/descriptive/.

Descriptive only: counts, percentages, distribution summaries and literal
paired differences (7B value - 3B value). No hypothesis test, threshold,
AUROC, risk-coverage, warning rule or model/family ranking is computed.

Conventions:
  - correctness: the frozen exact-match fields of the paired dataset
    (model_<tag>_is_correct); re-validated here against normalize_answer.
  - std: sample standard deviation (n - 1); q1/q3: statistics.quantiles
    (n=4, method="inclusive"), i.e. linear interpolation.
  - group levels: overall (260), clean (20), corrupted (240),
    family (60 per corruption family), family_severity (20 per cell).

Run from the repository root:
    python scripts/analyze_3b_7b_descriptive.py [--check]
With --check nothing is written; existing outputs must equal a fresh run.
"""

import argparse
import csv
import hashlib
import io
import math
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_blur_trajectories import normalize_answer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PAIRED_CSV = Path("results/3b_7b_comparison/paired_conditions.csv")
PAIRING_REPORT = Path("results/3b_7b_comparison/PAIRING_VALIDATION.md")
OUTPUT_DIR = Path("results/3b_7b_comparison/descriptive")

MODELS = ["3b", "7b"]
MODEL_LABELS = {"3b": "Qwen2.5-VL-3B", "7b": "Qwen2.5-VL-7B"}
FAMILIES = ["blur", "dark", "noise", "jpeg"]
SEVERITIES = ["mild", "medium", "severe"]
STAGES = ["clean"] + SEVERITIES
EXPECTED_ROWS = 260
PER_CELL = 20

FLOAT_METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]
TOKEN_METRIC = "num_non_special_answer_tokens"
ALL_METRICS = FLOAT_METRICS + [TOKEN_METRIC]
METRIC_LABELS = {
    "mean_generated_token_probability": "Mean generated-token probability",
    "min_generated_token_probability": "Min generated-token probability",
    "mean_predictive_entropy": "Mean predictive entropy (nats)",
    "max_predictive_entropy": "Max predictive entropy (nats)",
    "mean_token_nll": "Mean token NLL (nats)",
    TOKEN_METRIC: "Non-special answer tokens",
}
STAT_COLUMNS = ["count", "mean", "median", "std", "min", "q1", "q3", "max"]

# Outlier-registry rules (numerically extreme, not erroneous).
TOKEN_PERCENTILE = 95
TOP_ABS_DIFFERENCES = 5

# Wording guard for the generated summary.
FORBIDDEN_WORDS = [
    "prove", "superior", "best", "worst", "better", "worse", "winner", "easiest",
    "hardest", "reliable warning",
]

# Figure style: reference categorical slots 1-2 (validated light-mode pair).
MODEL_COLORS = {"3b": "#2a78d6", "7b": "#eb6834"}
MODEL_MARKERS = {"3b": "o", "7b": "s"}
NEUTRAL = "#52514e"
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"


class AnalysisError(RuntimeError):
    pass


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
    if proc.returncode != 0:
        raise AnalysisError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def verify_input() -> str:
    """The paired CSV must be committed, unmodified and equal to the recorded build."""
    for path in (PAIRED_CSV, PAIRING_REPORT):
        if not git("ls-files", "--", path.as_posix()).strip():
            raise AnalysisError(f"{path} is not tracked by git.")
        if git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip():
            raise AnalysisError(f"{path} differs from HEAD.")
    text = (REPO_ROOT / PAIRED_CSV).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(text).hexdigest()
    report = (REPO_ROOT / PAIRING_REPORT).read_text(encoding="utf-8")
    match = re.search(r"`results/3b_7b_comparison/paired_conditions\.csv` \| (\d+) \| `([0-9a-f]{64})`", report)
    if not match:
        raise AnalysisError(f"{PAIRING_REPORT}: recorded paired CSV SHA-256 not found.")
    if match.group(2) != digest:
        raise AnalysisError(f"{PAIRED_CSV} SHA-256 {digest} != recorded {match.group(2)}.")
    return digest


def parse_bool(value: str) -> bool:
    if value not in ("True", "False"):
        raise AnalysisError(f"Expected True/False, got {value!r}.")
    return value == "True"


def load_rows() -> list:
    with open(REPO_ROOT / PAIRED_CSV, "r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows = []
    for raw in raw_rows:
        row = {
            "condition_index": int(raw["condition_index"]),
            "condition_key": raw["condition_key"],
            "family": raw["family"],
            "severity": raw["severity"],
            "question": raw["question"],
            "ground_truth": raw["ground_truth"],
        }
        for tag in MODELS:
            prefix = f"model_{tag}_"
            row[prefix + "generated_answer"] = raw[prefix + "generated_answer"]
            row[prefix + "normalized_prediction"] = raw[prefix + "normalized_prediction"]
            row[prefix + "normalized_ground_truth"] = raw[prefix + "normalized_ground_truth"]
            row[prefix + "is_correct"] = parse_bool(raw[prefix + "is_correct"])
            for m in FLOAT_METRICS:
                row[prefix + m] = float(raw[prefix + m])
            row[prefix + TOKEN_METRIC] = int(raw[prefix + TOKEN_METRIC])
        rows.append(row)
    return rows


def validate_rows(rows: list) -> None:
    if len(rows) != EXPECTED_ROWS:
        raise AnalysisError(f"{len(rows)} rows, expected {EXPECTED_ROWS}.")
    keys = [r["condition_key"] for r in rows]
    if len(set(keys)) != EXPECTED_ROWS:
        raise AnalysisError("Duplicate condition keys.")
    if [r["condition_index"] for r in rows] != list(range(EXPECTED_ROWS)):
        raise AnalysisError("condition_index is not 0..259 in row order.")
    cells = Counter((r["family"], r["severity"]) for r in rows)
    expected = {("clean", "clean"): PER_CELL}
    expected.update({(f, s): PER_CELL for f in FAMILIES for s in SEVERITIES})
    if dict(cells) != expected:
        raise AnalysisError(f"Family/severity counts {dict(cells)} != expected.")
    for r in rows:
        if r["condition_key"] != f"{r['family']}/{r['severity']}/" + r["condition_key"].split("/", 2)[2]:
            raise AnalysisError(f"{r['condition_key']}: key inconsistent with family/severity.")
        for tag in MODELS:
            p = f"model_{tag}_"
            if normalize_answer(r[p + "generated_answer"]) != r[p + "normalized_prediction"] or \
                    normalize_answer(r["ground_truth"]) != r[p + "normalized_ground_truth"]:
                raise AnalysisError(f"{r['condition_key']}: {tag} normalized fields disagree with the frozen rule.")
            if r[p + "is_correct"] != (r[p + "normalized_prediction"] == r[p + "normalized_ground_truth"]):
                raise AnalysisError(f"{r['condition_key']}: {tag} is_correct disagrees with the frozen rule.")
            for m in FLOAT_METRICS:
                if not math.isfinite(r[p + m]):
                    raise AnalysisError(f"{r['condition_key']}: non-finite {tag} {m}.")
            if r[p + TOKEN_METRIC] < 1:
                raise AnalysisError(f"{r['condition_key']}: {tag} has no answer tokens.")


# --------------------------------------------------------------------------
# Groups and statistics
# --------------------------------------------------------------------------

def groups(rows: list, cells: bool = True) -> list:
    """(level, family, severity, rows) in fixed order."""
    out = [
        ("overall", "all", "all", rows),
        ("clean", "clean", "clean", [r for r in rows if r["family"] == "clean"]),
        ("corrupted", "all", "all", [r for r in rows if r["family"] != "clean"]),
    ]
    for fam in FAMILIES:
        out.append(("family", fam, "all", [r for r in rows if r["family"] == fam]))
    if cells:
        for fam in FAMILIES:
            for sev in SEVERITIES:
                out.append(("family_severity", fam, sev,
                            [r for r in rows if r["family"] == fam and r["severity"] == sev]))
    return out


def describe(values: list) -> dict:
    n = len(values)
    if n == 0:
        return {c: (0 if c == "count" else None) for c in STAT_COLUMNS}
    if n == 1:
        q1 = q3 = values[0]
    else:
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    stats = {
        "count": n,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values) if n >= 2 else None,
        "min": min(values),
        "q1": q1,
        "q3": q3,
        "max": max(values),
    }
    for key, value in stats.items():
        if value is not None and not math.isfinite(value):
            raise AnalysisError(f"Non-finite statistic {key}.")
    return stats


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(float(value))
    return str(value)


def render_csv(columns: list, rows: list) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([cell(row[c]) for c in columns])
    return buffer.getvalue().encode("utf-8")


def pct(k: int, n: int) -> float:
    return 100.0 * k / n


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def correctness_table(rows: list) -> list:
    out = []
    for level, fam, sev, sub in groups(rows):
        rec = {"level": level, "family": fam, "severity": sev, "n": len(sub)}
        for tag in MODELS:
            k = sum(r[f"model_{tag}_is_correct"] for r in sub)
            rec[f"model_{tag}_correct"] = k
            rec[f"model_{tag}_incorrect"] = len(sub) - k
            rec[f"model_{tag}_pct_correct"] = round(pct(k, len(sub)), 2)
        out.append(rec)
    return out


AGREEMENT_CELLS = [
    ("both_correct", True, True),
    ("only_3b_correct", True, False),
    ("only_7b_correct", False, True),
    ("both_incorrect", False, False),
]


def agreement_table(rows: list) -> list:
    out = []
    for level, fam, sev, sub in groups(rows):
        rec = {"level": level, "family": fam, "severity": sev, "n": len(sub)}
        for name, a, b in AGREEMENT_CELLS:
            rec[name] = sum(1 for r in sub if r["model_3b_is_correct"] is a and r["model_7b_is_correct"] is b)
        if sum(rec[name] for name, _, _ in AGREEMENT_CELLS) != len(sub):
            raise AnalysisError(f"2x2 cells do not sum to n for {level}/{fam}/{sev}.")
        out.append(rec)
    return out


CONTEXT_COLUMNS = [
    "condition_index", "condition_key", "family", "severity", "question", "ground_truth",
    "model_3b_normalized_prediction", "model_7b_normalized_prediction",
    "model_3b_is_correct", "model_7b_is_correct",
]


def discordant_conditions(rows: list) -> list:
    out = []
    for r in rows:
        a, b = r["model_3b_is_correct"], r["model_7b_is_correct"]
        if a != b:
            rec = {"discordance": "only_3b_correct" if a else "only_7b_correct"}
            rec.update({c: r[c] for c in CONTEXT_COLUMNS})
            out.append(rec)
    out.sort(key=lambda rec: (rec["discordance"] != "only_3b_correct", rec["condition_index"]))
    return out


def prediction_agreement_table(rows: list) -> list:
    out = []
    for level, fam, sev, sub in groups(rows):
        same = sum(1 for r in sub if r["model_3b_normalized_prediction"] == r["model_7b_normalized_prediction"])
        out.append({"level": level, "family": fam, "severity": sev, "n": len(sub),
                    "identical_normalized_prediction": same, "different_normalized_prediction": len(sub) - same})
    return out


def prediction_disagreements(rows: list) -> list:
    return [{c: r[c] for c in CONTEXT_COLUMNS} for r in rows
            if r["model_3b_normalized_prediction"] != r["model_7b_normalized_prediction"]]


def uncertainty_table(rows: list) -> list:
    out = []
    for tag in MODELS:
        for m in ALL_METRICS:
            for level, fam, sev, sub in groups(rows):
                rec = {"model": tag, "metric": m, "level": level, "family": fam, "severity": sev}
                rec.update(describe([r[f"model_{tag}_{m}"] for r in sub]))
                out.append(rec)
    return out


def token_distribution(rows: list) -> list:
    values = sorted({r[f"model_{t}_{TOKEN_METRIC}"] for r in rows for t in MODELS})
    out = []
    for tag in MODELS:
        for level, fam, sev, sub in groups(rows, cells=False):
            counts = Counter(r[f"model_{tag}_{TOKEN_METRIC}"] for r in sub)
            for v in range(values[0], values[-1] + 1):
                out.append({"model": tag, "level": level, "family": fam, "severity": sev,
                            TOKEN_METRIC: v, "count": counts.get(v, 0)})
    return out


TOKEN_BUCKETS = [("1", 1, 1), ("2-4", 2, 4), ("5+", 5, None)]


def correctness_by_answer_length(rows: list) -> list:
    """Exact-match correctness counts by the model's own answer-token count."""
    out = []
    for tag in MODELS:
        for label, low, high in TOKEN_BUCKETS:
            sub = [r for r in rows if r[f"model_{tag}_{TOKEN_METRIC}"] >= low and
                   (high is None or r[f"model_{tag}_{TOKEN_METRIC}"] <= high)]
            k = sum(r[f"model_{tag}_is_correct"] for r in sub)
            out.append({"model": tag, "answer_tokens": label, "n": len(sub), "correct": k,
                        "incorrect": len(sub) - k})
        if sum(r["n"] for r in out if r["model"] == tag) != len(rows):
            raise AnalysisError("Answer-length buckets do not cover all rows.")
    return out


def by_correctness_table(rows: list) -> list:
    out = []
    for tag in MODELS:
        for m in FLOAT_METRICS:
            for level, fam, sev, sub in groups(rows, cells=False):
                for label, flag in (("correct", True), ("incorrect", False)):
                    rec = {"model": tag, "metric": m, "level": level, "family": fam, "severity": sev,
                           "correctness": label}
                    rec.update(describe([r[f"model_{tag}_{m}"] for r in sub if r[f"model_{tag}_is_correct"] is flag]))
                    out.append(rec)
    return out


def diff(r: dict, m: str):
    return r[f"model_7b_{m}"] - r[f"model_3b_{m}"]


def paired_differences(rows: list) -> list:
    out = []
    for r in rows:
        rec = {c: r[c] for c in ("condition_index", "condition_key", "family", "severity")}
        for m in FLOAT_METRICS:
            rec[f"model_3b_{m}"] = r[f"model_3b_{m}"]
            rec[f"model_7b_{m}"] = r[f"model_7b_{m}"]
            rec[f"diff_7b_minus_3b_{m}"] = diff(r, m)
        out.append(rec)
    return out


def paired_difference_summary(rows: list) -> list:
    out = []
    for m in FLOAT_METRICS:
        for level, fam, sev, sub in groups(rows):
            values = [diff(r, m) for r in sub]
            rec = {"metric": m, "difference": "7b_minus_3b", "level": level, "family": fam, "severity": sev}
            rec.update(describe(values))
            rec["n_7b_greater"] = sum(v > 0 for v in values)
            rec["n_equal"] = sum(v == 0 for v in values)
            rec["n_7b_less"] = sum(v < 0 for v in values)
            out.append(rec)
    return out


def nearest_rank(values: list, percentile: int):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(percentile / 100 * len(ordered))) - 1]


def outlier_registry(rows: list) -> list:
    flags = []

    def add(r, flag, model, metric, rule, value):
        rec = {"flag": flag, "model": model, "metric": metric, "rule": rule, "value": value}
        rec.update({c: r[c] for c in CONTEXT_COLUMNS})
        for m in ALL_METRICS:
            rec[f"model_3b_{m}"] = r[f"model_3b_{m}"]
            rec[f"model_7b_{m}"] = r[f"model_7b_{m}"]
        flags.append(rec)

    for tag in MODELS:
        for m in FLOAT_METRICS:
            values = [r[f"model_{tag}_{m}"] for r in rows]
            for flag, target in (("highest_value", max(values)), ("lowest_value", min(values))):
                for r in rows:
                    if r[f"model_{tag}_{m}"] == target:
                        add(r, flag, tag, m, f"{flag.split('_')[0]} {m} over 260 conditions (ties kept)", target)
        tokens = [r[f"model_{tag}_{TOKEN_METRIC}"] for r in rows]
        cutoff = nearest_rank(tokens, TOKEN_PERCENTILE)
        for r in rows:
            if r[f"model_{tag}_{TOKEN_METRIC}"] > cutoff:
                add(r, "long_answer", tag, TOKEN_METRIC,
                    f"token count > model's nearest-rank P{TOKEN_PERCENTILE} ({cutoff})", r[f"model_{tag}_{TOKEN_METRIC}"])
    for m in FLOAT_METRICS:
        ranked = sorted(rows, key=lambda r: (-abs(diff(r, m)), r["condition_index"]))
        cutoff = abs(diff(ranked[TOP_ABS_DIFFERENCES - 1], m))
        for r in ranked:
            if abs(diff(r, m)) >= cutoff:
                add(r, "large_abs_paired_difference", "7b_minus_3b", m,
                    f"top {TOP_ABS_DIFFERENCES} |7B - 3B| over 260 conditions (ties kept)", diff(r, m))
    return flags


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#b5b4ae", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "svg.hashsalt": "descriptive", "path.simplify": False,
    })


def png_bytes(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buffer.getvalue()


def model_handles() -> list:
    return [plt.Line2D([], [], color=MODEL_COLORS[t], marker=MODEL_MARKERS[t], lw=2, markersize=6,
                       label=MODEL_LABELS[t]) for t in MODELS]


def model_legend(fig, y: float) -> None:
    fig.legend(handles=model_handles(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, y))


def row_layout(fig, title: str) -> None:
    """1 x 4 panels: title, then a legend band, then the panels."""
    fig.suptitle(title, y=0.99)
    model_legend(fig, 0.905)
    fig.subplots_adjust(top=0.72, wspace=0.22)


def stage_rows(rows: list, fam: str, stage: str) -> list:
    if stage == "clean":
        return [r for r in rows if r["family"] == "clean"]
    return [r for r in rows if r["family"] == fam and r["severity"] == stage]


def fig_correctness_by_severity(rows: list) -> bytes:
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.8), sharey=True)
    for ax, fam in zip(axes, FAMILIES):
        x = list(range(len(STAGES)))
        for tag in MODELS:
            y = [pct(sum(r[f"model_{tag}_is_correct"] for r in stage_rows(rows, fam, s)), PER_CELL) for s in STAGES]
            ax.plot(x, y, color=MODEL_COLORS[tag], marker=MODEL_MARKERS[tag], lw=2, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.set_title(fam)
        ax.set_xticks(x, STAGES)
        ax.set_ylim(0, 105)
        ax.set_xlim(-0.4, len(STAGES) - 0.6)
    axes[0].set_ylabel("Exact-match correct (%)")
    row_layout(fig, "Exact-match correct answers by severity (n = 20 per point; clean baseline shared)")
    return png_bytes(fig)


def jitter(i: int) -> float:
    return ((i * 7) % 11 - 5) * 0.018


def fig_metric_by_severity(rows: list, metric: str) -> bytes:
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.8), sharey=True)
    offsets = {"3b": -0.17, "7b": 0.17}
    for ax, fam in zip(axes, FAMILIES):
        for tag in MODELS:
            medians = []
            for xi, stage in enumerate(STAGES):
                sub = stage_rows(rows, fam, stage)
                values = [r[f"model_{tag}_{metric}"] for r in sub]
                xs = [xi + offsets[tag] + jitter(i) for i in range(len(values))]
                ax.scatter(xs, values, s=9, color=MODEL_COLORS[tag], alpha=0.45, linewidths=0,
                           marker=MODEL_MARKERS[tag])
                medians.append(statistics.median(values))
            ax.plot([xi + offsets[tag] for xi in range(len(STAGES))], medians, color=MODEL_COLORS[tag], lw=2,
                    marker=MODEL_MARKERS[tag], markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.set_title(fam)
        ax.set_xticks(range(len(STAGES)), STAGES)
    axes[0].set_ylabel(METRIC_LABELS[metric])
    row_layout(fig, f"{METRIC_LABELS[metric]} by severity: per-condition values (points) and medians (lines)")
    return png_bytes(fig)


def boxplot(ax, data: list, positions: list, colors: list) -> None:
    parts = ax.boxplot(data, positions=positions, widths=0.5, showfliers=False, patch_artist=True,
                       medianprops={"color": TEXT_PRIMARY, "lw": 1.5},
                       whiskerprops={"color": TEXT_SECONDARY, "lw": 0.8},
                       capprops={"color": TEXT_SECONDARY, "lw": 0.8})
    for patch, color in zip(parts["boxes"], colors):
        patch.set_facecolor(color + "33")
        patch.set_edgecolor(color)
        patch.set_linewidth(1.2)
    for pos, values, color in zip(positions, data, colors):
        ax.scatter([pos + jitter(i) * 1.4 for i in range(len(values))], values, s=6, color=color,
                   alpha=0.45, linewidths=0, zorder=3)


def fig_distributions_by_model(rows: list) -> bytes:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, m in zip(axes.flat, FLOAT_METRICS):
        boxplot(ax, [[r[f"model_{t}_{m}"] for r in rows] for t in MODELS], [0, 1], [MODEL_COLORS[t] for t in MODELS])
        ax.set_xticks([0, 1], [MODEL_LABELS[t] for t in MODELS])
        ax.set_title(METRIC_LABELS[m])
    ax = axes.flat[5]
    values = sorted({r[f"model_{t}_{TOKEN_METRIC}"] for r in rows for t in MODELS})
    xs = list(range(values[0], values[-1] + 1))
    for tag, shift in (("3b", -0.2), ("7b", 0.2)):
        counts = Counter(r[f"model_{tag}_{TOKEN_METRIC}"] for r in rows)
        ax.bar([x + shift for x in xs], [counts.get(x, 0) for x in xs], width=0.38, color=MODEL_COLORS[tag])
    ax.set_xticks(xs)
    ax.set_title(METRIC_LABELS[TOKEN_METRIC])
    ax.set_ylabel("Conditions")
    fig.suptitle("Distribution of per-condition metric values by model (all 260 conditions)", y=1.0)
    model_legend(fig, 0.955)
    fig.subplots_adjust(top=0.86, hspace=0.35)
    return png_bytes(fig)


def fig_by_correctness(rows: list) -> bytes:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, m in zip(axes.flat, FLOAT_METRICS):
        data, positions, colors, labels = [], [], [], []
        for ti, tag in enumerate(MODELS):
            for ci, (label, flag) in enumerate((("correct", True), ("incorrect", False))):
                values = [r[f"model_{tag}_{m}"] for r in rows if r[f"model_{tag}_is_correct"] is flag]
                data.append(values)
                positions.append(ti * 2.4 + ci)
                colors.append(MODEL_COLORS[tag])
                labels.append(f"{label}\nn={len(values)}")
        boxplot(ax, data, positions, colors)
        ax.set_xticks(positions, labels, fontsize=8)
        ax.set_title(METRIC_LABELS[m])
    spare = axes.flat[5]
    spare.axis("off")
    spare.legend(handles=model_handles(), loc="center")
    fig.suptitle("Metric values for exact-match correct vs incorrect answers, per model (all 260 conditions)", y=0.98)
    fig.subplots_adjust(top=0.9, hspace=0.45)
    return png_bytes(fig)


def fig_paired_differences(rows: list) -> bytes:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    fams = ["clean"] + FAMILIES
    for ax, m in zip(axes.flat, FLOAT_METRICS):
        data = [[diff(r, m) for r in rows if r["family"] == f] for f in fams]
        ax.axhline(0, color="#b5b4ae", lw=0.8)
        boxplot(ax, data, list(range(len(fams))), [NEUTRAL] * len(fams))
        ax.set_xticks(range(len(fams)), fams)
        ax.set_title(METRIC_LABELS[m])
        ax.set_ylabel("7B value - 3B value")
    axes.flat[5].axis("off")
    fig.suptitle("Paired per-condition differences (7B - 3B) by family (clean n = 20, each family n = 60)", y=0.98)
    fig.subplots_adjust(top=0.9, hspace=0.4, wspace=0.3)
    return png_bytes(fig)


def figures(rows: list) -> dict:
    style()
    out = {
        "figures/fig01_correctness_by_severity.png": fig_correctness_by_severity(rows),
        "figures/fig02_metric_distributions_by_model.png": fig_distributions_by_model(rows),
    }
    for i, m in enumerate(FLOAT_METRICS):
        out[f"figures/fig03{'abcde'[i]}_{m}_by_severity.png"] = fig_metric_by_severity(rows, m)
    out["figures/fig04_metrics_by_correctness.png"] = fig_by_correctness(rows)
    out["figures/fig05_paired_differences_by_family.png"] = fig_paired_differences(rows)
    return out


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def f4(x) -> str:
    return "" if x is None else f"{x:.4f}"


def md_table(header: list, body: list) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return lines


def trend(values: list) -> str:
    if all(a < b for a, b in zip(values, values[1:])):
        return "strictly increasing"
    if all(a > b for a, b in zip(values, values[1:])):
        return "strictly decreasing"
    if all(a <= b for a, b in zip(values, values[1:])):
        return "non-decreasing"
    if all(a >= b for a, b in zip(values, values[1:])):
        return "non-increasing"
    return "non-monotonic"


def render_summary(rows, digest, correctness, agreement, pred_agreement, disagreements, discordant,
                   uncertainty, by_correct, diff_summary, registry, by_length, outputs) -> bytes:
    def corr(level, fam="all", sev="all"):
        return next(r for r in correctness if (r["level"], r["family"], r["severity"]) == (level, fam, sev))

    def unc(tag, m, level, fam="all", sev="all"):
        return next(r for r in uncertainty
                    if (r["model"], r["metric"], r["level"], r["family"], r["severity"]) == (tag, m, level, fam, sev))

    L = [
        "# Descriptive 3B <-> 7B comparison",
        "",
        "Generated by `scripts/analyze_3b_7b_descriptive.py` from the committed canonical paired dataset",
        f"`{PAIRED_CSV.as_posix()}` ({len(rows)} rows, SHA-256 `{digest}`).",
        "",
        "Models: `Qwen/Qwen2.5-VL-3B-Instruct` (3B) and `Qwen/Qwen2.5-VL-7B-Instruct` (7B).",
        "Design: 20 GQA image-question pairs; 20 clean conditions plus blur, dark, noise and jpeg at",
        "mild/medium/severe (20 each). The 20 clean conditions are the shared baseline of every family.",
        "",
        "**Scope.** This checkpoint is descriptive only. It does **not** establish, evaluate or",
        "calibrate an early-warning system. No hypothesis test, threshold, AUROC, precision/recall,",
        "risk-coverage, CUSUM/EWMA or ranking was computed.",
        "",
        "**Conventions.** Correctness is the frozen exact-match rule (lowercase, strip, delete",
        "`string.punctuation`, collapse whitespace, exact equality); no semantic judgment is applied.",
        "std is the sample standard deviation (n - 1); q1/q3 use linear interpolation. Paired",
        "differences are literal `7B value - 3B value` for every metric (no sign flipping).",
        "",
        "## FACT - correctness",
        "",
    ]
    o = corr("overall")
    c = corr("clean", "clean", "clean")
    L += md_table(
        ["Scope", "n", "3B correct", "3B incorrect", "3B %", "7B correct", "7B incorrect", "7B %"],
        [[name, r["n"], r["model_3b_correct"], r["model_3b_incorrect"], f"{r['model_3b_pct_correct']:.2f}",
          r["model_7b_correct"], r["model_7b_incorrect"], f"{r['model_7b_pct_correct']:.2f}"]
         for name, r in (("all conditions", o), ("clean", c), ("corrupted", corr("corrupted")))])
    L += ["", "Correct count out of n (percentage) by family and severity:", ""]
    body = [["clean", "clean", 20, f"{c['model_3b_correct']} ({c['model_3b_pct_correct']:.0f}%)",
             f"{c['model_7b_correct']} ({c['model_7b_pct_correct']:.0f}%)"]]
    for fam in FAMILIES:
        for sev in SEVERITIES + ["all"]:
            r = corr("family_severity", fam, sev) if sev != "all" else corr("family", fam)
            body.append([fam, "**total**" if sev == "all" else sev, r["n"],
                         f"{r['model_3b_correct']} ({r['model_3b_pct_correct']:.0f}%)",
                         f"{r['model_7b_correct']} ({r['model_7b_pct_correct']:.0f}%)"])
    L += md_table(["Family", "Severity", "n", "3B correct", "7B correct"], body)

    L += ["", "## FACT - paired correctness (2x2)", ""]
    L += md_table(["Scope", "n", "both correct", "3B correct / 7B incorrect", "3B incorrect / 7B correct",
                   "both incorrect"],
                  [[f"{r['family']}" if r["level"] in ("clean", "family") else r["level"], r["n"], r["both_correct"],
                    r["only_3b_correct"], r["only_7b_correct"], r["both_incorrect"]]
                   for r in agreement if r["level"] in ("overall", "clean", "family")])
    L += ["", "Condition keys of the discordant pairs are listed in `correctness_discordant_conditions.csv`",
          "(per family/severity 2x2 counts in `correctness_agreement.csv`).", ""]

    L += ["## FACT - normalized prediction agreement", ""]
    L += md_table(["Scope", "n", "identical", "different"],
                  [[r["family"] if r["level"] in ("clean", "family") else r["level"], r["n"],
                    r["identical_normalized_prediction"], r["different_normalized_prediction"]]
                   for r in pred_agreement if r["level"] in ("overall", "clean", "family")])
    both_wrong_diff = sum(1 for d in disagreements if not d["model_3b_is_correct"] and not d["model_7b_is_correct"])
    L += ["", f"Of the {len(disagreements)} differing pairs, {len(discordant)} have exactly one model correct and",
          f"{both_wrong_diff} have both models incorrect (two correct answers always normalize identically).",
          "Per family/severity counts: `prediction_agreement.csv`; all differing pairs:",
          "`prediction_disagreements.csv`.", ""]

    L += ["## FACT - uncertainty metrics (mean / median)", ""]
    for m in FLOAT_METRICS:
        L += [f"**{m}**", ""]
        body = []
        for level, fam, sev in [("overall", "all", "all"), ("clean", "clean", "clean")] + \
                [("family_severity", f, s) for f in FAMILIES for s in SEVERITIES]:
            a, b = unc("3b", m, level, fam, sev), unc("7b", m, level, fam, sev)
            name = "all" if level == "overall" else ("clean" if level == "clean" else f"{fam}/{sev}")
            body.append([name, a["count"], f"{f4(a['mean'])} / {f4(a['median'])}", f4(a["std"]),
                         f"{f4(b['mean'])} / {f4(b['median'])}", f4(b["std"])])
        L += md_table(["Scope", "n", "3B mean / median", "3B std", "7B mean / median", "7B std"], body)
        L.append("")
    L += ["Full statistics (count, mean, median, std, min, q1, q3, max; also family totals):",
          "`uncertainty_descriptive.csv`.", "", f"**{TOKEN_METRIC}** (all 260 conditions):", ""]
    values = sorted({r[f"model_{t}_{TOKEN_METRIC}"] for r in rows for t in MODELS})
    counts = {t: Counter(r[f"model_{t}_{TOKEN_METRIC}"] for r in rows) for t in MODELS}
    L += md_table(["tokens"] + [str(v) for v in range(values[0], values[-1] + 1)],
                  [[MODEL_LABELS[t]] + [counts[t].get(v, 0) for v in range(values[0], values[-1] + 1)] for t in MODELS])
    L += [""]
    for t in MODELS:
        s = unc(t, TOKEN_METRIC, "overall")
        L.append(f"- {MODEL_LABELS[t]}: median {s['median']:g}, q1 {s['q1']:g}, q3 {s['q3']:g}, max {s['max']:g}; "
                 f"{sum(v for k, v in counts[t].items() if k > 1)} of 260 answers have more than one token.")
    L += ["", "Exact-match correctness by the model's own answer-token count (`correctness_by_answer_length.csv`):", ""]
    L += md_table(["Model", "answer tokens", "n", "correct", "incorrect"],
                  [[r["model"], r["answer_tokens"], r["n"], r["correct"], r["incorrect"]] for r in by_length])
    L += ["", "## FACT - uncertainty by correctness (all 260 conditions)", ""]
    body = []
    for t in MODELS:
        for m in FLOAT_METRICS:
            rc = next(r for r in by_correct if (r["model"], r["metric"], r["level"], r["correctness"]) == (t, m, "overall", "correct"))
            ri = next(r for r in by_correct if (r["model"], r["metric"], r["level"], r["correctness"]) == (t, m, "overall", "incorrect"))
            body.append([t, m, rc["count"], f"{f4(rc['median'])} [{f4(rc['q1'])}, {f4(rc['q3'])}]",
                         ri["count"], f"{f4(ri['median'])} [{f4(ri['q1'])}, {f4(ri['q3'])}]"])
    L += md_table(["Model", "Metric", "n correct", "median [q1, q3] correct", "n incorrect",
                   "median [q1, q3] incorrect"], body)
    L += ["", "Per clean/corrupted/family split: `uncertainty_by_correctness.csv`.", ""]

    L += ["## FACT - paired differences (7B - 3B)", ""]
    body = []
    for m in FLOAT_METRICS:
        for level in ("overall", "clean", "family"):
            for r in diff_summary:
                if r["metric"] == m and r["level"] == level:
                    name = "all" if level == "overall" else r["family"]
                    body.append([m, name, r["count"], f4(r["mean"]), f4(r["median"]), f4(r["std"]),
                                 f4(r["min"]), f4(r["max"]), r["n_7b_greater"], r["n_7b_less"]])
    L += md_table(["Metric", "Scope", "n", "mean", "median", "std", "min", "max", "n 7B > 3B", "n 7B < 3B"], body)
    L += ["", "Per-condition differences: `paired_metric_differences.csv`; per family/severity summaries:",
          "`paired_metric_difference_summary.csv`.", ""]

    L += ["## FACT - descriptive outlier registry", "",
          "Numerically extreme conditions (not errors; nothing removed or corrected). Rules: highest and",
          f"lowest value of each metric per model; answer-token count above the model's nearest-rank",
          f"P{TOKEN_PERCENTILE}; top {TOP_ABS_DIFFERENCES} absolute paired differences per metric. "
          f"{len(registry)} flags on {len({r['condition_key'] for r in registry})} distinct conditions",
          "(`descriptive_outlier_registry.csv`).", ""]
    body = [[r["flag"], r["model"], r["metric"], f"{r['value']:.4g}" if isinstance(r["value"], float) else r["value"],
             r["condition_key"], r["ground_truth"], r["model_3b_normalized_prediction"],
             r["model_7b_normalized_prediction"]]
            for r in registry if r["flag"] != "large_abs_paired_difference"]
    L += md_table(["Flag", "Model", "Metric", "Value", "Condition", "GT", "3B pred", "7B pred"],
                  [[str(c).replace("|", "/") for c in row] for row in body])
    L.append("")

    # Observations are generated from the measurements with fixed templates.
    L += ["## OBSERVATION - patterns visible in the measurements", ""]
    for t in MODELS:
        seqs = {}
        for fam in FAMILIES:
            seqs[fam] = [corr("clean", "clean", "clean")[f"model_{t}_correct"]] + \
                [corr("family_severity", fam, s)[f"model_{t}_correct"] for s in SEVERITIES]
        nonincreasing = [f for f in FAMILIES if trend(seqs[f]) in ("non-increasing", "strictly decreasing")]
        detail = "; ".join(f"{f} {' -> '.join(map(str, seqs[f]))}" for f in FAMILIES)
        L.append(f"- {MODEL_LABELS[t]} correct counts clean -> mild -> medium -> severe: {detail}. "
                 f"The sequence is non-increasing in {len(nonincreasing)} of 4 families"
                 f"{' (' + ', '.join(nonincreasing) + ')' if nonincreasing else ''}.")
    a = next(r for r in agreement if r["level"] == "overall")
    L.append(f"- Paired correctness: {a['both_correct'] + a['both_incorrect']} of 260 conditions have the same "
             f"correctness for both models; {a['only_3b_correct']} have only 3B correct and {a['only_7b_correct']} only "
             f"7B correct.")
    p = next(r for r in pred_agreement if r["level"] == "overall")
    L.append(f"- Normalized predictions are identical in {p['identical_normalized_prediction']} of 260 conditions.")
    L.append(f"- Answer length: 7B gives multi-token answers more often than 3B "
             f"({sum(v for k, v in counts['7b'].items() if k > 1)} vs {sum(v for k, v in counts['3b'].items() if k > 1)}"
             f" of 260). All five uncertainty metrics are aggregated over answer tokens, so answer length "
             f"differs between the models alongside the metric values (not analysed further here).")
    for t in MODELS:
        parts = [f"{r['answer_tokens']} token(s): {r['correct']} of {r['n']} correct"
                 for r in by_length if r["model"] == t]
        L.append(f"- {MODEL_LABELS[t]} exact-match correctness by answer length: " + "; ".join(parts) + ".")
    for t in MODELS:
        parts = []
        for m in FLOAT_METRICS:
            rc = next(r for r in by_correct if (r["model"], r["metric"], r["level"], r["correctness"]) == (t, m, "overall", "correct"))
            ri = next(r for r in by_correct if (r["model"], r["metric"], r["level"], r["correctness"]) == (t, m, "overall", "incorrect"))
            rel = "higher" if ri["median"] > rc["median"] else "lower" if ri["median"] < rc["median"] else "equal"
            overlap = "overlap" if ri["q1"] <= rc["q3"] and rc["q1"] <= ri["q3"] else "do not overlap"
            parts.append(f"{m}: median {rel} for incorrect, interquartile ranges {overlap}")
        L.append(f"- {MODEL_LABELS[t]}, incorrect vs correct answers: " + "; ".join(parts) + ".")
    for m in FLOAT_METRICS:
        r = next(r for r in diff_summary if r["metric"] == m and r["level"] == "overall")
        L.append(f"- Paired `{m}` (7B - 3B): median {r['median']:.4f}; 7B value greater in {r['n_7b_greater']} and "
                 f"smaller in {r['n_7b_less']} of 260 conditions.")
    L += ["", "Median trend across clean -> mild -> medium -> severe (per model, metric and family):", ""]
    body = []
    for m in FLOAT_METRICS:
        for t in MODELS:
            row = [m, t]
            for fam in FAMILIES:
                meds = [unc(t, m, "clean", "clean", "clean")["median"]] + \
                    [unc(t, m, "family_severity", fam, s)["median"] for s in SEVERITIES]
                row.append(trend(meds))
            body.append(row)
    L += md_table(["Metric", "Model"] + FAMILIES, body)
    L += ["", "Each cell describes 4 medians of 20 values; a monotonic label is a description of those",
          "medians, not a tested trend.", ""]

    L += [
        "## NOT YET TESTED",
        "",
        "- Whether any uncertainty metric, or its change across severities, predicts a future",
        "  correctness failure (early warning). Correct/incorrect distributions above are",
        "  concurrent, not predictive, and no separability measure was computed.",
        "- Warning thresholds, lead time, first-failure trajectories, AUROC, precision/recall,",
        "  risk-coverage, CUSUM/EWMA.",
        "- Statistical significance of any difference between models, families or severities.",
        "- Whether model size causes any observed difference (one model pair, one prompt, one",
        "  decoding setting).",
        "",
        "**This checkpoint does NOT establish an early-warning system.**",
        "",
        "## Limitations of these measurements",
        "",
        "- 20 image-question pairs; each family/severity cell has n = 20, so single conditions move a",
        "  cell percentage by 5 points.",
        "- Exact-match correctness counts any normalized string difference as incorrect; differing",
        "  predictions were not judged for semantic equivalence.",
        "- Both models received the same short-answer prompt, but some answers (mostly 7B) are",
        "  phrases or sentences (see the registry and `prediction_disagreements.csv`). Exact match",
        "  scores such an answer incorrect unless its normalized string equals the ground truth, so",
        "  the correctness counts reflect answer format as well as answer content. How much of each",
        "  model's incorrect count is due to format is not assessed here (frozen rule, no semantic",
        "  or substring scoring).",
        "- The clean baseline is shared by all four families; family totals (n = 60) exclude it.",
        "",
        "## Validation",
        "",
        f"- Input: `{PAIRED_CSV.as_posix()}` tracked, unmodified at HEAD, SHA-256 equal to the value",
        "  recorded in `PAIRING_VALIDATION.md`; 260 rows, 260 unique keys, 20 per family/severity cell.",
        "- No row excluded; every statistic uses the stated group of the 260 rows.",
        "- Normalized fields and correctness re-validated against the frozen `normalize_answer`.",
        "- 2x2 paired correctness cells and prediction-agreement counts sum to n in every group;",
        "  correctness totals reconcile across levels; no NaN/Inf in inputs or statistics.",
        "- `python scripts/analyze_3b_7b_descriptive.py --check` regenerates every output byte-identically.",
        "",
        "## Outputs",
        "",
    ]
    L += [f"- `{name}`" for name in sorted(outputs)]
    L.append("")
    text = "\n".join(L)
    lowered = text.lower()
    for word in FORBIDDEN_WORDS:
        if re.search(r"\b" + re.escape(word), lowered):
            raise AnalysisError(f"Summary wording guard: forbidden word {word!r}.")
    return text.encode("utf-8")


# --------------------------------------------------------------------------
# Reconciliation
# --------------------------------------------------------------------------

def reconcile(rows, correctness, agreement, pred_agreement, disagreements, discordant, uncertainty) -> None:
    by = {(r["level"], r["family"], r["severity"]): r for r in correctness}
    for tag in MODELS:
        k = f"model_{tag}_correct"
        if by[("overall", "all", "all")][k] != by[("clean", "clean", "clean")][k] + by[("corrupted", "all", "all")][k]:
            raise AnalysisError("overall != clean + corrupted correct counts.")
        if by[("corrupted", "all", "all")][k] != sum(by[("family", f, "all")][k] for f in FAMILIES):
            raise AnalysisError("corrupted != sum of family correct counts.")
        for f in FAMILIES:
            if by[("family", f, "all")][k] != sum(by[("family_severity", f, s)][k] for s in SEVERITIES):
                raise AnalysisError(f"{f} total != sum of severities.")
        if by[("overall", "all", "all")][k] != sum(r[f"model_{tag}_is_correct"] for r in rows):
            raise AnalysisError("overall correct count != row sum.")
    expected_n = {"overall": 260, "clean": 20, "corrupted": 240, "family": 60, "family_severity": 20}
    for table in (correctness, agreement, pred_agreement):
        for r in table:
            if r["n"] != expected_n[r["level"]]:
                raise AnalysisError(f"Group size {r['n']} unexpected for {r['level']}.")
    overall = next(r for r in agreement if r["level"] == "overall")
    if overall["only_3b_correct"] + overall["only_7b_correct"] != len(discordant):
        raise AnalysisError("Discordant list size != 2x2 off-diagonal.")
    p = next(r for r in pred_agreement if r["level"] == "overall")
    if p["different_normalized_prediction"] != len(disagreements) or \
            p["identical_normalized_prediction"] + p["different_normalized_prediction"] != 260:
        raise AnalysisError("Prediction agreement counts do not sum to 260.")
    for r in uncertainty:
        if r["count"] != expected_n[r["level"]]:
            raise AnalysisError("Uncertainty group count mismatch.")


def main() -> None:
    args = parse_args()
    if not Path.cwd().samefile(REPO_ROOT):
        raise AnalysisError(f"Run from the repository root ({REPO_ROOT}).")
    digest = verify_input()
    rows = load_rows()
    validate_rows(rows)

    correctness = correctness_table(rows)
    agreement = agreement_table(rows)
    discordant = discordant_conditions(rows)
    pred_agreement = prediction_agreement_table(rows)
    disagreements = prediction_disagreements(rows)
    uncertainty = uncertainty_table(rows)
    tokens = token_distribution(rows)
    by_correct = by_correctness_table(rows)
    diffs = paired_differences(rows)
    diff_summary = paired_difference_summary(rows)
    registry = outlier_registry(rows)
    by_length = correctness_by_answer_length(rows)
    reconcile(rows, correctness, agreement, pred_agreement, disagreements, discordant, uncertainty)

    group_cols = ["level", "family", "severity"]
    outputs = {
        "correctness_by_condition.csv": render_csv(
            group_cols + ["n"] + [f"model_{t}_{s}" for t in MODELS for s in ("correct", "incorrect", "pct_correct")],
            correctness),
        "correctness_agreement.csv": render_csv(group_cols + ["n"] + [c[0] for c in AGREEMENT_CELLS], agreement),
        "correctness_discordant_conditions.csv": render_csv(["discordance"] + CONTEXT_COLUMNS, discordant),
        "correctness_by_answer_length.csv": render_csv(["model", "answer_tokens", "n", "correct", "incorrect"],
                                                       by_length),
        "prediction_agreement.csv": render_csv(
            group_cols + ["n", "identical_normalized_prediction", "different_normalized_prediction"], pred_agreement),
        "prediction_disagreements.csv": render_csv(CONTEXT_COLUMNS, disagreements),
        "uncertainty_descriptive.csv": render_csv(["model", "metric"] + group_cols + STAT_COLUMNS, uncertainty),
        "answer_token_count_distribution.csv": render_csv(["model"] + group_cols + [TOKEN_METRIC, "count"], tokens),
        "uncertainty_by_correctness.csv": render_csv(
            ["model", "metric"] + group_cols + ["correctness"] + STAT_COLUMNS, by_correct),
        "paired_metric_differences.csv": render_csv(
            ["condition_index", "condition_key", "family", "severity"]
            + [f"{p}{m}" for m in FLOAT_METRICS for p in ("model_3b_", "model_7b_", "diff_7b_minus_3b_")], diffs),
        "paired_metric_difference_summary.csv": render_csv(
            ["metric", "difference"] + group_cols + STAT_COLUMNS + ["n_7b_greater", "n_equal", "n_7b_less"],
            diff_summary),
        "descriptive_outlier_registry.csv": render_csv(
            ["flag", "model", "metric", "rule", "value"] + CONTEXT_COLUMNS
            + [f"model_{t}_{m}" for m in ALL_METRICS for t in MODELS], registry),
    }
    outputs.update(figures(rows))
    outputs["descriptive_summary.md"] = render_summary(
        rows, digest, correctness, agreement, pred_agreement, disagreements, discordant,
        uncertainty, by_correct, diff_summary, registry, by_length, list(outputs) + ["descriptive_summary.md"])

    out_dir = REPO_ROOT / OUTPUT_DIR
    if args.check:
        existing = {p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()}
        if existing != set(outputs):
            raise AnalysisError(f"Output file set differs: {sorted(existing ^ set(outputs))}")
        for name, data in outputs.items():
            on_disk = (out_dir / name).read_bytes()
            if not name.endswith(".png"):
                on_disk = on_disk.replace(b"\r\n", b"\n")
            if on_disk != data:
                raise AnalysisError(f"{OUTPUT_DIR / name} differs from a fresh run.")
        print(f"CHECK OK: {len(outputs)} outputs equal a fresh run.")
    else:
        for name, data in outputs.items():
            path = out_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"Wrote {len(outputs)} files to {OUTPUT_DIR.as_posix()}/")
    print(f"input sha256={digest} rows={len(rows)}")


if __name__ == "__main__":
    try:
        main()
    except AnalysisError as exc:
        print(f"ANALYSIS FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
