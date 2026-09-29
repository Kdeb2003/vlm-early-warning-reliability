"""Token-level diagnostic re-run of the frozen 260-condition pilot (3B or 7B).

Data acquisition only: for every generated step (including special/EOS steps)
it records the chosen token plus the top-20 candidates of

  RAW        outputs.logits[step][0]   (the distribution behind every frozen
                                        uncertainty metric), and
  PROCESSED  outputs.scores[step][0]   (post-logits-processor scores that
                                        greedy decoding actually used;
                                        diagnostic only).

One shared runner serves both models (--model qwen2_5_vl_3b|qwen2_5_vl_7b).
Nothing scientific is reimplemented; the frozen code is imported unmodified:
  - run_clean_pilot.process_sample        prompt, preprocessing, greedy generation,
        processed-argmax check at every step, raw float32 probabilities/entropy,
        special-token handling. It produces the authoritative per_step record.
  - run_blur_pilot.derive_extra_metrics   max_predictive_entropy, mean_token_nll
  - run_qwen2_5_vl_7b.build_plan          the frozen 260-condition plan with all
        manifest, image-checksum and question/ground-truth validation
  - run_qwen2_5_vl_7b.build_result        production-compatible base fields
  - analyze_blur_trajectories.normalize_answer

The new tensors are obtained by wrapping the generate method of the loaded
model instance: the wrapper forwards args/kwargs unchanged, calls the original
generate exactly once, keeps references to the prompt input_ids and to the
returned GenerateOutput, and returns that same object to process_sample.
Diagnostics are computed from the captured tensors only after process_sample
has returned successfully.

Every condition must reproduce its production counterpart bit for bit
(results/<family>_pilot/... for 3B, results/qwen2_5_vl_7b/... for 7B; opened
read-only). Any mismatch stops the run.

Modes:
  --preflight   CPU/read-only: validates configs, the frozen plan, input image
                checksums, the model snapshot files and all 260 production
                counterparts. Loads no model weights.
  (default)     the same validation, then load processor + model ONCE and run
                every condition that does not already have a valid result.

Output roots (never both in one invocation):
  production    results/token_diagnostics/<model_slug>/            (default)
                all 260 conditions; summary + SHA256SUMS at the end.
  --smoke       /home/hpc/v123be/v123be30/vlm-ewr-token-smoke/<model_slug>/
                outside the repository; only the --only keys; no summary.
Every result and preflight report records run_mode/output_root, and the
validator requires them to equal the current invocation's, so a smoke file can
never be accepted (or skipped on resume) as a production result.

Must be run from the repository root (the frozen manifests use repo-relative
image paths).
"""

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

from analyze_blur_trajectories import normalize_answer
from run_blur_pilot import derive_extra_metrics
from run_clean_inference import load_config, resolve_dtype
from run_clean_pilot import process_sample
from run_clean_uncertainty import check_output_logits_supported
from run_qwen2_5_vl_7b import (
    ALL_SUMMARY_COLUMNS,
    EXPECTED_CHECKPOINT_REPETITION_PENALTY,
    EXPECTED_TOTAL_CONDITIONS,
    GREEDY_VALIDATION,
    NORMALIZATION_STEPS,
    REFERENCE_3B_CONFIG_PATH,
    IntegrityError,
    atomic_write_text,
    build_plan,
    build_result,
    csv_text,
    expected_generation_kwargs,
    git_info,
    scan_output_dir,
    sha256_file,
    write_or_verify,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

RESULT_SCHEMA_VERSION = "token_diagnostics_v1"
EXPECTED_BRANCH = "kushal-token-diagnostics"
OUTPUT_BASE = Path("results") / "token_diagnostics"
# Smoke results live outside the repository, so they can never enter the
# production tree or its resume state and can be archived/deleted separately.
SMOKE_BASE = Path("/home/hpc/v123be/v123be30/vlm-ewr-token-smoke")
# Leaf production result roots that no diagnostic output may overlap.
PRODUCTION_RESULT_DIRS = [Path("results") / "qwen2_5_vl_7b"] + [
    Path("results") / f"{family}_pilot" for family in ("clean", "blur", "dark", "noise", "jpeg")]
TOP_K = 20

# plan_sha256 of the committed 7B preflight (results/qwen2_5_vl_7b/preflight).
# Both models run exactly this plan.
FROZEN_PLAN_SHA256 = "8f2f5e25a0a9027594c1f6621a29ff2a873a49db7b3dd2d2f8857995d249dd69"

# Software/hardware of every production run (bitwise reproduction depends on it).
EXPECTED_TRANSFORMERS_VERSION = "5.17.0"
EXPECTED_TORCH_VERSION = "2.14.0+cu130"
EXPECTED_GPU_NAME = "NVIDIA A40"

# Shared Qwen2.5-VL tokenizer: 151643 base ids + 22 added ids, contiguous.
EXPECTED_TOKENIZER_LEN = 151665
EXPECTED_ADDED_TOKEN_ID_RANGE = [151643, 151664]
EXPECTED_EOS_TOKEN_IDS = [151645, 151643]

# Only tolerances in this runner: float32 accumulation over the full
# vocabulary, and the entropy bound already used by process_sample.
PROBABILITY_MASS_TOLERANCE = 1e-4

# Preflight-report fields that bind a report to exactly one plan/model/root.
PREFLIGHT_BINDING_KEYS = ("plan_sha256", "model_slug", "production_digest_sha256", "config_sha256",
                          "run_mode", "output_root")
ENTROPY_LOWER_BOUND = -1e-6

ACTIVE_LOGITS_PROCESSORS = ["RepetitionPenaltyLogitsProcessor(penalty=1.05)"]

MODEL_SPECS = {
    "qwen2_5_vl_3b": {
        "config_path": REPO_ROOT / "configs" / "qwen2_5_vl_3b.yaml",
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "revision": "c747f21f03e7d0792c30766310bd7d8de17eeeb3",
        "hf_home": "/home/hpc/v123be/v123be30/.cache/huggingface",
        "hf_hub_cache": "/home/hpc/v123be/v123be30/.cache/huggingface/hub",
        "weight_shards": 2,
        "logits_dim": 151936,
        "production_root": Path("results"),
    },
    "qwen2_5_vl_7b": {
        "config_path": REPO_ROOT / "configs" / "qwen2_5_vl_7b.yaml",
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "hf_home": "/home/atuin/v123be/v123be30/hf_cache_vlm_7b/hf_home",
        "hf_hub_cache": "/home/atuin/v123be/v123be30/hf_cache_vlm_7b/hub",
        "weight_shards": 5,
        "logits_dim": 152064,
        "production_root": Path("results") / "qwen2_5_vl_7b",
    },
}

# Production fields that must be reproduced exactly (floats compared bitwise).
EXACT_REPRODUCTION_FIELDS = [
    "generated_token_ids",
    "generated_answer",
    "num_generated_steps",
    "num_non_special_answer_tokens",
    "excluded_special_token_steps",
    "per_step",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
]
EXTRA_METRIC_FIELDS = ["max_predictive_entropy", "mean_token_nll"]
DERIVED_REPRODUCTION_FIELDS = ["normalized_generated_answer", "is_correct"]

RAW_VIEW_KEYS = [
    "chosen_token_logit", "chosen_token_probability", "chosen_token_rank",
    "chosen_token_num_tied_others", "predictive_entropy", "full_probability_mass",
    "top1_probability", "top2_probability", "top1_minus_top2_probability_margin",
    "top1_logit", "top2_logit", "top1_minus_top2_logit_margin",
    "top20_probability_mass", "top_k_boundary_tie", "top_k",
]
PROCESSED_VIEW_KEYS = [
    "chosen_token_score", "chosen_token_probability", "chosen_token_rank",
    "chosen_token_num_tied_others", "full_probability_mass", "num_nonfinite_scores",
    "top1_probability", "top2_probability", "top1_minus_top2_probability_margin",
    "top1_score", "top2_score", "top1_minus_top2_score_margin",
    "top20_probability_mass", "top_k_boundary_tie", "top_k",
]
RAW_ENTRY_KEYS = ["rank", "token_id", "token_string", "token_text", "token_status", "logit", "probability"]
PROCESSED_ENTRY_KEYS = ["rank", "token_id", "token_string", "token_text", "token_status", "score",
                        "probability", "in_repetition_penalty_token_set"]
STEP_KEYS = ["step_index", "token_id", "is_special_token", "included_in_answer_aggregates", "raw", "processed"]
ANSWER_LEVEL_KEYS = [
    "step_set", "num_steps_aggregated",
    "min_raw_top1_minus_top2_probability_margin", "mean_raw_top1_minus_top2_probability_margin",
    "min_processed_top1_minus_top2_probability_margin", "mean_processed_top1_minus_top2_probability_margin",
    "min_raw_top1_minus_top2_logit_margin", "min_processed_top1_minus_top2_score_margin",
]
RUN_PROVENANCE_KEYS = [
    "slurm_job_id", "node", "gpu_name", "git_head", "git_branch", "git_tracked_modifications",
    "python_executable", "python_version", "torch_version", "torch_cuda_version",
    "transformers_version", "tokenizers_version", "hf_home", "hf_hub_cache", "hf_hub_offline",
    "snapshot_path", "runner", "model_param_dtype", "plan_sha256", "run_mode", "output_root",
]
TOKEN_STATUSES = ("special", "added_non_special", "regular", "unassigned_id")

SUMMARY_COLUMNS = ALL_SUMMARY_COLUMNS + [
    "eos_reached",
    "hit_max_new_tokens",
    "stop_reason",
    "num_steps_aggregated",
    "min_raw_top1_minus_top2_probability_margin",
    "mean_raw_top1_minus_top2_probability_margin",
    "min_processed_top1_minus_top2_probability_margin",
    "mean_processed_top1_minus_top2_probability_margin",
    "min_raw_top1_minus_top2_logit_margin",
    "min_processed_top1_minus_top2_score_margin",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS),
                        help="Which frozen model to instrument.")
    parser.add_argument("--clean-manifest", type=Path, required=True,
                        help="Frozen clean GQA pilot manifest (20 rows).")
    parser.add_argument("--clean-image-dir", type=Path, required=True,
                        help="Directory containing the 20 frozen clean <image_id>.jpg files.")
    parser.add_argument("--preflight", action="store_true",
                        help="CPU/read-only validation only; no model weights are loaded.")
    parser.add_argument("--smoke", action="store_true",
                        help=f"Smoke mode: read/write only {SMOKE_BASE}/<model>/ (never the production "
                             "tree). Requires --only unless --preflight.")
    parser.add_argument("--only", action="append", default=[], metavar="CONDITION_KEY",
                        help="With --smoke only: run just these condition keys (repeatable, e.g. "
                             "noise/mild/2384946_19834121).")
    args = parser.parse_args()
    if args.only and not args.smoke:
        parser.error("--only is allowed only together with --smoke (production runs all 260 conditions).")
    if args.only and args.preflight:
        parser.error("--only has no meaning with --preflight.")
    if args.smoke and not args.preflight and not args.only:
        parser.error("--smoke requires at least one --only CONDITION_KEY.")
    return args


# -------------------------------------------------------------- small helpers

def strict_equal(a, b) -> bool:
    """Exact structural equality; floats compared bitwise (float.hex), and
    bool/int/float never compare equal across types."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return a.hex() == b.hex()
    if isinstance(a, dict):
        return list(a) == list(b) and all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def ordered_sum(values: list) -> float:
    """Plain left-to-right double-precision sum (independent of the Python
    version's built-in sum() algorithm), so validators re-derive it exactly."""
    total = 0.0
    for value in values:
        total += value
    return total


def is_int(value) -> bool:
    return type(value) is int


def is_finite_float(value) -> bool:
    return type(value) is float and math.isfinite(value)


def assert_inside(path: Path, root: Path) -> None:
    """Lexically AND after symlink resolution, with no '..' component."""
    if root not in path.parents or ".." in path.relative_to(root).parts or \
            root.resolve() not in path.resolve().parents:
        raise IntegrityError(f"Refusing to write {path}: outside {root}.")


def paths_overlap(a: Path, b: Path) -> bool:
    """True if a and b (resolved) are equal or one contains the other."""
    a, b = (REPO_ROOT / a).resolve(), (REPO_ROOT / b).resolve()
    return a == b or a in b.parents or b in a.parents


def output_root(slug: str, run_mode: str) -> Path:
    if run_mode == "production":
        return OUTPUT_BASE / slug
    if run_mode == "smoke":
        return SMOKE_BASE / slug
    raise IntegrityError(f"Unknown run_mode {run_mode!r}.")


def check_root_isolation(slug: str) -> None:
    """STOP unless production diagnostics, smoke diagnostics, the repository
    and every production result root are pairwise disjoint as required."""
    production, smoke = output_root(slug, "production"), output_root(slug, "smoke")
    pairs = [(production, protected) for protected in PRODUCTION_RESULT_DIRS]
    pairs += [(smoke, production), (SMOKE_BASE, OUTPUT_BASE), (SMOKE_BASE, REPO_ROOT)]
    for a, b in pairs:
        if paths_overlap(a, b):
            raise IntegrityError(f"Output root {a} overlaps {b}.")
    if not production.parts[:2] == ("results", "token_diagnostics") or production.is_absolute():
        raise IntegrityError(f"Production diagnostic root {production} is not under results/token_diagnostics.")


def snapshot_path(spec: dict) -> Path:
    name = "models--" + spec["model_id"].replace("/", "--")
    return Path(spec["hf_hub_cache"]) / name / "snapshots" / spec["revision"]


# --------------------------------------------------------------------- config

def load_and_check_config(spec: dict) -> dict:
    config = load_config(spec["config_path"])
    if config["model_id"] != spec["model_id"] or config["revision"] != spec["revision"]:
        raise IntegrityError(
            f"{spec['config_path']} pins {config['model_id']}@{config['revision']}; expected "
            f"{spec['model_id']}@{spec['revision']}."
        )
    reference = load_config(REFERENCE_3B_CONFIG_PATH)
    if set(config) != set(reference):
        raise IntegrityError(f"Config keys {sorted(config)} differ from 3B keys {sorted(reference)}.")
    for key in reference:
        if key not in ("model_id", "revision") and config[key] != reference[key]:
            raise IntegrityError(
                f"Config value for {key!r} differs from the frozen 3B config: {config[key]!r} vs {reference[key]!r}."
            )
    return config


def check_snapshot(spec: dict) -> dict:
    """Read-only checks of the pinned snapshot files (no weights are loaded)."""
    snapshot = snapshot_path(spec)
    shards = sorted(snapshot.glob("model-*-of-*.safetensors"))
    if len(shards) != spec["weight_shards"] or not (snapshot / "model.safetensors.index.json").exists():
        raise IntegrityError(f"Pinned snapshot incomplete or missing: {snapshot}")
    model_config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    vocab_size = model_config.get("vocab_size", model_config.get("text_config", {}).get("vocab_size"))
    if vocab_size != spec["logits_dim"]:
        raise IntegrityError(f"{snapshot}/config.json vocab_size={vocab_size}; expected {spec['logits_dim']}.")
    generation_config = json.loads((snapshot / "generation_config.json").read_text(encoding="utf-8"))
    if generation_config.get("repetition_penalty") != EXPECTED_CHECKPOINT_REPETITION_PENALTY:
        raise IntegrityError(f"{snapshot}/generation_config.json repetition_penalty differs from 1.05.")
    if generation_config.get("eos_token_id") != EXPECTED_EOS_TOKEN_IDS:
        raise IntegrityError(f"{snapshot}/generation_config.json eos_token_id differs from {EXPECTED_EOS_TOKEN_IDS}.")
    return {
        "snapshot_path": str(snapshot),
        "weight_shards": len(shards),
        "config_vocab_size": vocab_size,
        "checkpoint_generation_config_file": generation_config,
    }


# ----------------------------------------------------------------- production

def production_path(spec: dict, cond: dict) -> Path:
    return spec["production_root"] / cond["output_relpath"]


def load_production(spec: dict, cond: dict) -> tuple:
    path = production_path(spec, cond)
    if not path.is_file():
        raise IntegrityError(f"Production counterpart missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return path, data


def check_production_identity(prod: dict, cond: dict, spec: dict, config: dict, path: Path) -> None:
    """The production file must describe exactly this condition and model."""
    expected = {
        "image_id": cond["image_id"],
        "question_id": cond["question_id"],
        "question": cond["question"],
        "ground_truth": cond["ground_truth"],
        "model_id": spec["model_id"],
        "model_revision": spec["revision"],
        "dtype": config["dtype"],
        "do_sample": config["do_sample"],
        "num_beams": config["num_beams"],
        "max_new_tokens": config["max_new_tokens"],
    }
    if cond["condition_type"] == "corrupted":
        expected.update({"corruption": cond["corruption"], "severity": cond["severity"],
                         "image_path": cond["image_path_str"], **cond["params"]})
    elif "corruption" in prod:
        raise IntegrityError(f"{path}: clean production record carries a corruption field.")
    if spec["slug"] == "qwen2_5_vl_7b":  # 7B production records carry plan identity
        expected.update({"condition_key": cond["key"], "image_sha256": cond["image_sha256"]})
    elif "condition_key" in prod:
        raise IntegrityError(f"{path}: 3B production record carries 7B fields.")
    for field, value in expected.items():
        if field not in prod or not strict_equal(prod[field], value):
            raise IntegrityError(f"{path}: production {field}={prod.get(field)!r} != expected {value!r}.")


def reproduce_production(result: dict, cond: dict, spec: dict, config: dict) -> dict:
    """HARD STOP unless the diagnostic result reproduces its production
    counterpart exactly. Returns the production_reference record."""
    path, prod = load_production(spec, cond)
    check_production_identity(prod, cond, spec, config, path)

    for field in EXACT_REPRODUCTION_FIELDS:
        if field not in prod or not strict_equal(result[field], prod[field]):
            raise IntegrityError(f"REPRODUCTION MISMATCH {cond['key']}: {field} differs from {path}.")

    derived_extra = derive_extra_metrics(prod["per_step"])
    if spec["slug"] == "qwen2_5_vl_3b" and cond["condition_type"] == "clean":
        # 3B clean production records do not store these two metrics.
        if any(field in prod for field in EXTRA_METRIC_FIELDS):
            raise IntegrityError(f"{path}: 3B clean production record unexpectedly stores extra metrics.")
        reference_extra = derived_extra
        extra_source = "derived_from_production_per_step_by_run_blur_pilot.derive_extra_metrics"
    else:
        if not all(field in prod for field in EXTRA_METRIC_FIELDS):
            raise IntegrityError(f"{path}: production record lacks {EXTRA_METRIC_FIELDS}.")
        reference_extra = {field: prod[field] for field in EXTRA_METRIC_FIELDS}
        if not strict_equal(reference_extra, derived_extra):
            raise IntegrityError(f"{path}: stored extra metrics disagree with derive_extra_metrics(per_step).")
        extra_source = "stored"
    for field in EXTRA_METRIC_FIELDS:
        if not strict_equal(result[field], reference_extra[field]):
            raise IntegrityError(f"REPRODUCTION MISMATCH {cond['key']}: {field} differs from {path}.")

    prod_normalized = normalize_answer(prod["generated_answer"])
    prod_correct = prod_normalized == normalize_answer(prod["ground_truth"])
    if "normalized_generated_answer" in prod and prod["normalized_generated_answer"] != prod_normalized:
        raise IntegrityError(f"{path}: stored normalized answer disagrees with normalize_answer().")
    if "is_correct" in prod and prod["is_correct"] is not prod_correct:
        raise IntegrityError(f"{path}: stored is_correct disagrees with normalize_answer().")
    if result["normalized_generated_answer"] != prod_normalized or result["is_correct"] is not prod_correct:
        raise IntegrityError(f"REPRODUCTION MISMATCH {cond['key']}: normalized answer/correctness differ.")

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "comparison": "bitwise",
        "compared_fields": EXACT_REPRODUCTION_FIELDS + EXTRA_METRIC_FIELDS + DERIVED_REPRODUCTION_FIELDS,
        "extra_metrics_source": extra_source,
        "all_gates_passed": True,
    }


def check_all_production(plan: dict, spec: dict, config: dict) -> dict:
    lines = []
    for cond in plan["conditions"]:
        path, prod = load_production(spec, cond)
        check_production_identity(prod, cond, spec, config, path)
        lines.append(f"{cond['key']}|{path}|{sha256_file(path)}")
    return {
        "production_root": str(spec["production_root"]),
        "production_results_found": len(lines),
        "production_digest_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
    }


# ------------------------------------------------------------ generate capture

class GenerateCapture:
    """Pass-through wrapper installed on ONE model instance's generate.

    It forwards args/kwargs unchanged, invokes the original generate exactly
    once per call, keeps references (no copies) to the prompt input_ids and
    the returned GenerateOutput, and returns that same object unchanged."""

    def __init__(self, model):
        self._original_generate = model.generate
        self._records = []
        model.generate = self

    def __call__(self, *args, **kwargs):
        outputs = self._original_generate(*args, **kwargs)
        self._records.append({"args": args, "kwargs": kwargs, "outputs": outputs})
        return outputs

    def reset(self) -> None:
        self._records = []

    def take_single(self) -> dict:
        if len(self._records) != 1:
            raise IntegrityError(f"Expected exactly one generate call per condition, saw {len(self._records)}.")
        record = self._records[0]
        self._records = []
        return record


def check_generate_call(record: dict, config: dict) -> None:
    import torch
    if record["args"]:
        raise IntegrityError("generate was called with positional arguments; expected keywords only.")
    kwargs = record["kwargs"]
    expected = expected_generation_kwargs(config)
    non_tensor = {k: v for k, v in kwargs.items() if not isinstance(v, torch.Tensor)}
    if set(non_tensor) != set(expected) or not all(strict_equal(non_tensor[k], expected[k]) for k in expected):
        raise IntegrityError(f"generate kwargs {non_tensor} differ from the frozen {expected}.")
    if "input_ids" not in kwargs:
        raise IntegrityError("generate was called without input_ids.")


# ------------------------------------------------------------- token metadata

class TokenTable:
    def __init__(self, tokenizer, logits_dim: int):
        self.tokenizer = tokenizer
        self.logits_dim = logits_dim
        self.tokenizer_len = len(tokenizer)
        self.special_ids = sorted({int(i) for i in tokenizer.all_special_ids})
        self._special = set(self.special_ids)
        self._cache = {}

        if self.tokenizer_len != EXPECTED_TOKENIZER_LEN:
            raise IntegrityError(f"len(tokenizer)={self.tokenizer_len}; expected {EXPECTED_TOKENIZER_LEN}.")
        added = sorted(int(i) for i in tokenizer.get_added_vocab().values())
        lo, hi = EXPECTED_ADDED_TOKEN_ID_RANGE
        if added != list(range(lo, hi + 1)):
            raise IntegrityError(f"Added-token ids {added[:3]}..{added[-3:]} != frozen range {lo}..{hi}.")
        if not self.special_ids or not all(0 <= i < self.tokenizer_len for i in self.special_ids):
            raise IntegrityError(f"Unexpected special-token ids {self.special_ids}.")
        if not set(EXPECTED_EOS_TOKEN_IDS) <= self._special:
            raise IntegrityError("EOS token ids are not tokenizer special tokens.")
        if logits_dim < self.tokenizer_len:
            raise IntegrityError(f"logits_dim {logits_dim} < tokenizer length {self.tokenizer_len}.")
        pieces = tokenizer.convert_ids_to_tokens(list(range(logits_dim)))
        for token_id, piece in enumerate(pieces):
            if (piece is None) != (token_id >= self.tokenizer_len):
                raise IntegrityError(
                    f"Token id {token_id}: native piece {piece!r} contradicts the assigned-id range "
                    f"[0, {self.tokenizer_len})."
                )

    def status(self, token_id: int) -> str:
        return expected_token_status(token_id, self.tokenizer_len, self.special_ids)

    def info(self, token_id: int) -> dict:
        if token_id not in self._cache:
            status = self.status(token_id)
            if status == "unassigned_id":
                piece, text = None, None
            else:
                piece = self.tokenizer.convert_ids_to_tokens([token_id])[0]
                text = self.tokenizer.decode(
                    [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                if not isinstance(piece, str) or not isinstance(text, str):
                    raise IntegrityError(f"Token id {token_id}: tokenizer returned no text for an assigned id.")
            self._cache[token_id] = {"token_string": piece, "token_text": text, "token_status": status}
        return dict(self._cache[token_id])

    def vocabulary_record(self) -> dict:
        return {
            "logits_dim": self.logits_dim,
            "tokenizer_len": self.tokenizer_len,
            "unassigned_id_range": [self.tokenizer_len, self.logits_dim - 1],
            "num_unassigned_ids": self.logits_dim - self.tokenizer_len,
            "added_token_id_range": list(EXPECTED_ADDED_TOKEN_ID_RANGE),
            "special_token_ids": list(self.special_ids),
            "eos_token_ids": list(EXPECTED_EOS_TOKEN_IDS),
        }


def expected_token_status(token_id: int, tokenizer_len: int, special_ids: list) -> str:
    if token_id >= tokenizer_len:
        return "unassigned_id"
    if token_id in special_ids:
        return "special"
    lo, hi = EXPECTED_ADDED_TOKEN_ID_RANGE
    if lo <= token_id <= hi:
        return "added_non_special"
    return "regular"


# ------------------------------------------------------- diagnostic mathematics

def stable_order(values_cpu, count: int) -> list:
    """Token ids by descending value; exact ties broken by ascending token id
    (stable sort of the full vector preserves index order among equals)."""
    import torch
    return torch.sort(values_cpu, descending=True, stable=True).indices[:count].tolist()


def certify_order(values_cpu, ids: list) -> None:
    """Prove against the FULL vector that ids[j] is at ordinal position j under
    (descending value, ascending id): #{v > v_j} + #{v == v_j and id < id_j} == j."""
    import torch
    index = torch.arange(values_cpu.numel())
    if len(set(ids)) != len(ids):
        raise IntegrityError("Top-k token ids are not unique.")
    for position, token_id in enumerate(ids):
        value = values_cpu[token_id]
        ahead = int((values_cpu > value).sum().item()) + int(((values_cpu == value) & (index < token_id)).sum().item())
        if ahead != position:
            raise IntegrityError(f"Top-k certification failed: token {token_id} is at position {ahead}, stored {position}.")


def competition_rank(values_cpu, token_id: int) -> tuple:
    value = values_cpu[token_id]
    rank = 1 + int((values_cpu > value).sum().item())
    tied_others = int((values_cpu == value).sum().item()) - 1
    return rank, tied_others


def distribution_view(values, token_id: int, table: TokenTable, value_key: str, rp_token_set=None) -> tuple:
    """Complete-vector softmax, then top-k selection. `values` is the float32
    1-D device vector. Returns (view fields, device log_probs, device probs)."""
    import torch
    log_probs = torch.log_softmax(values, dim=-1)
    probs = torch.exp(log_probs)
    full_mass = float(probs.to(torch.float64).sum().item())
    if not abs(full_mass - 1.0) <= PROBABILITY_MASS_TOLERANCE:
        raise IntegrityError(f"Full probability mass {full_mass} deviates from 1 by more than {PROBABILITY_MASS_TOLERANCE}.")

    values_cpu = values.detach().to("cpu")
    probs_cpu = probs.detach().to("cpu")
    order = stable_order(values_cpu, TOP_K + 1)
    top_ids = order[:TOP_K]
    certify_order(values_cpu, top_ids)
    rank, tied_others = competition_rank(values_cpu, token_id)

    entries = []
    for position, candidate in enumerate(top_ids, start=1):
        entry = {"rank": position, "token_id": candidate, **table.info(candidate),
                 value_key: float(values_cpu[candidate].item()),
                 "probability": float(probs_cpu[candidate].item())}
        if rp_token_set is not None:
            entry["in_repetition_penalty_token_set"] = candidate in rp_token_set
        entries.append(entry)

    fields = {
        "chosen_value": float(values_cpu[token_id].item()),
        "chosen_token_probability": float(probs[token_id].item()),
        "chosen_token_rank": rank,
        "chosen_token_num_tied_others": tied_others,
        "full_probability_mass": full_mass,
        "top1_probability": entries[0]["probability"],
        "top2_probability": entries[1]["probability"],
        "top1_minus_top2_probability_margin": entries[0]["probability"] - entries[1]["probability"],
        "top1_value": entries[0][value_key],
        "top2_value": entries[1][value_key],
        "top1_minus_top2_value_margin": entries[0][value_key] - entries[1][value_key],
        "top20_probability_mass": ordered_sum([e["probability"] for e in entries]),
        "top_k_boundary_tie": bool(values_cpu[order[TOP_K - 1]] == values_cpu[order[TOP_K]]),
        "top_k": entries,
    }
    return fields, log_probs, probs


def reconstruct_processed(raw_2d, context_ids, penalty: float):
    """Transformers 5.17.0 RepetitionPenaltyLogitsProcessor, 2-D branch, same ops:
    gather at the current sequence ids, x<0 -> x*penalty else x/penalty, scatter."""
    import torch
    score = torch.gather(raw_2d, 1, context_ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    return raw_2d.scatter(1, context_ids, score)


def compute_step_diagnostics(record: dict, sample: dict, table: TokenTable, logits_dim: int, penalty: float) -> list:
    import torch
    outputs = record["outputs"]
    prompt_ids = record["kwargs"]["input_ids"]
    if prompt_ids.dim() != 2 or prompt_ids.shape[0] != 1:
        raise IntegrityError(f"Unexpected prompt input_ids shape {tuple(prompt_ids.shape)}.")
    prompt_len = prompt_ids.shape[1]
    sequences = outputs.sequences
    if sequences.shape[0] != 1 or not torch.equal(sequences[:, :prompt_len], prompt_ids):
        raise IntegrityError("outputs.sequences does not start with the captured prompt input_ids.")
    generated = [int(t) for t in sequences[0, prompt_len:].tolist()]
    if generated != sample["generated_token_ids"]:
        raise IntegrityError("Captured sequences disagree with process_sample generated_token_ids.")
    if len(outputs.logits) != len(generated) or len(outputs.scores) != len(generated):
        raise IntegrityError("Captured logits/scores length differs from the generated length.")

    steps = []
    for t, token_id in enumerate(generated):
        per_step = sample["per_step"][t]
        raw_2d = outputs.logits[t]
        processed_2d = outputs.scores[t]
        for name, tensor in (("logits", raw_2d), ("scores", processed_2d)):
            if tuple(tensor.shape) != (1, logits_dim) or tensor.dtype != torch.float32:
                raise IntegrityError(
                    f"Step {t}: outputs.{name} has shape {tuple(tensor.shape)} dtype {tensor.dtype}; "
                    f"expected (1, {logits_dim}) float32."
                )

        raw = raw_2d[0].to(torch.float32)  # same expression as process_sample
        processed = processed_2d[0].to(torch.float32)
        if not bool(torch.isfinite(raw).all()):
            raise IntegrityError(f"Step {t}: raw logits contain non-finite values.")
        num_nonfinite = int((~torch.isfinite(processed)).sum().item())
        if num_nonfinite != 0:
            raise IntegrityError(
                f"Step {t}: {num_nonfinite} non-finite processed scores; the frozen configuration "
                "cannot produce them. Stopping for review."
            )

        context_ids = sequences[:, : prompt_len + t]
        reconstructed = reconstruct_processed(raw_2d, context_ids, penalty)[0]
        if not torch.equal(reconstructed.view(torch.int32), processed.view(torch.int32)):
            raise IntegrityError(
                f"Step {t}: processed scores are not bitwise equal to the repetition-penalty "
                "reconstruction from raw logits. Stopping; the processor chain is not the frozen one."
            )
        rp_token_set = set(int(i) for i in context_ids[0].tolist())

        raw_fields, log_probs, probs = distribution_view(raw, token_id, table, "logit")
        entropy = -(probs * log_probs).sum().item()  # same expression as process_sample
        if not math.isfinite(entropy) or entropy < ENTROPY_LOWER_BOUND:
            raise IntegrityError(f"Step {t}: raw entropy {entropy} is not finite and non-negative.")
        if not strict_equal(raw_fields["chosen_token_probability"], per_step["generated_token_probability"]) or \
                not strict_equal(entropy, per_step["predictive_entropy"]):
            raise IntegrityError(f"Step {t}: raw probability/entropy differ from process_sample per_step.")
        if table.info(token_id)["token_string"] != per_step["token_string"]:
            raise IntegrityError(f"Step {t}: token_string differs from process_sample per_step.")

        proc_fields, _, _ = distribution_view(processed, token_id, table, "score", rp_token_set)
        if proc_fields["chosen_token_rank"] != 1 or proc_fields["top_k"][0]["token_id"] != token_id:
            raise IntegrityError(f"Step {t}: generated token is not processed ordinal/competition rank 1.")

        steps.append({
            "step_index": t,
            "token_id": token_id,
            "is_special_token": per_step["is_special_token"],
            "included_in_answer_aggregates": not per_step["is_special_token"],
            "raw": {
                "chosen_token_logit": raw_fields["chosen_value"],
                "chosen_token_probability": raw_fields["chosen_token_probability"],
                "chosen_token_rank": raw_fields["chosen_token_rank"],
                "chosen_token_num_tied_others": raw_fields["chosen_token_num_tied_others"],
                "predictive_entropy": entropy,
                "full_probability_mass": raw_fields["full_probability_mass"],
                "top1_probability": raw_fields["top1_probability"],
                "top2_probability": raw_fields["top2_probability"],
                "top1_minus_top2_probability_margin": raw_fields["top1_minus_top2_probability_margin"],
                "top1_logit": raw_fields["top1_value"],
                "top2_logit": raw_fields["top2_value"],
                "top1_minus_top2_logit_margin": raw_fields["top1_minus_top2_value_margin"],
                "top20_probability_mass": raw_fields["top20_probability_mass"],
                "top_k_boundary_tie": raw_fields["top_k_boundary_tie"],
                "top_k": raw_fields["top_k"],
            },
            "processed": {
                "chosen_token_score": proc_fields["chosen_value"],
                "chosen_token_probability": proc_fields["chosen_token_probability"],
                "chosen_token_rank": proc_fields["chosen_token_rank"],
                "chosen_token_num_tied_others": proc_fields["chosen_token_num_tied_others"],
                "full_probability_mass": proc_fields["full_probability_mass"],
                "num_nonfinite_scores": num_nonfinite,
                "top1_probability": proc_fields["top1_probability"],
                "top2_probability": proc_fields["top2_probability"],
                "top1_minus_top2_probability_margin": proc_fields["top1_minus_top2_probability_margin"],
                "top1_score": proc_fields["top1_value"],
                "top2_score": proc_fields["top2_value"],
                "top1_minus_top2_score_margin": proc_fields["top1_minus_top2_value_margin"],
                "top20_probability_mass": proc_fields["top20_probability_mass"],
                "top_k_boundary_tie": proc_fields["top_k_boundary_tie"],
                "top_k": proc_fields["top_k"],
            },
        })
    return steps


def stop_fields(token_ids: list, max_new_tokens: int) -> dict:
    n = len(token_ids)
    if n == 0 or n > max_new_tokens:
        raise IntegrityError(f"Generated {n} steps with max_new_tokens={max_new_tokens}.")
    eos_positions = [i for i, token_id in enumerate(token_ids) if token_id in EXPECTED_EOS_TOKEN_IDS]
    if any(i != n - 1 for i in eos_positions):
        raise IntegrityError(f"EOS token before the final generated position (positions {eos_positions}).")
    eos_reached = bool(eos_positions)
    hit_max = n == max_new_tokens
    if not eos_reached and not hit_max:
        raise IntegrityError(f"Generation stopped after {n} steps without EOS and before max_new_tokens.")
    return {"eos_reached": eos_reached, "hit_max_new_tokens": hit_max,
            "stop_reason": "eos" if eos_reached else "max_new_tokens"}


def answer_level_diagnostics(step_diagnostics: list) -> dict:
    steps = [s for s in step_diagnostics if s["included_in_answer_aggregates"]]
    if not steps:
        raise IntegrityError("No non-special answer-token steps; answer-level diagnostics undefined.")
    raw_prob = [s["raw"]["top1_minus_top2_probability_margin"] for s in steps]
    proc_prob = [s["processed"]["top1_minus_top2_probability_margin"] for s in steps]
    return {
        "step_set": "non_special_answer_tokens",
        "num_steps_aggregated": len(steps),
        "min_raw_top1_minus_top2_probability_margin": min(raw_prob),
        "mean_raw_top1_minus_top2_probability_margin": ordered_sum(raw_prob) / len(raw_prob),
        "min_processed_top1_minus_top2_probability_margin": min(proc_prob),
        "mean_processed_top1_minus_top2_probability_margin": ordered_sum(proc_prob) / len(proc_prob),
        "min_raw_top1_minus_top2_logit_margin": min(s["raw"]["top1_minus_top2_logit_margin"] for s in steps),
        "min_processed_top1_minus_top2_score_margin": min(
            s["processed"]["top1_minus_top2_score_margin"] for s in steps),
    }


# ------------------------------------------------------------- result records

def static_fields(spec: dict, config: dict) -> dict:
    return {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "config_path": str(spec["config_path"].relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(spec["config_path"]),
        "prompt_template_sha256": hashlib.sha256(config["prompt_template"].encode("utf-8")).hexdigest(),
        "inherited_repetition_penalty": EXPECTED_CHECKPOINT_REPETITION_PENALTY,
        "active_logits_processors": ACTIVE_LOGITS_PROCESSORS,
        "top_k": TOP_K,
        "run_mode": spec["run_mode"],
        "output_root": str(spec["output_root"]),
    }


def build_diagnostic_result(cond, spec, config, sample, step_diagnostics, vocabulary, provenance) -> dict:
    extra = derive_extra_metrics(sample["per_step"])
    result = build_result(cond, config, sample, extra, provenance)  # production-compatible base
    static = static_fields(spec, config)
    result["result_schema_version"] = static.pop("result_schema_version")
    result["model_slug"] = spec["slug"]
    result.update(static)
    result["vocabulary"] = vocabulary
    result.update(stop_fields(sample["generated_token_ids"], config["max_new_tokens"]))
    result["step_diagnostics"] = step_diagnostics
    result["answer_level_diagnostics"] = answer_level_diagnostics(step_diagnostics)
    result["production_reference"] = reproduce_production(result, cond, spec, config)
    result["run_provenance"] = result.pop("run_provenance")
    return result


def expected_top_level_keys(cond: dict) -> set:
    keys = {
        "image_id", "question_id", "question", "ground_truth", "generated_answer", "model_id",
        "model_revision", "dtype", "do_sample", "num_beams", "max_new_tokens", "entropy_log_base",
        "entropy_unit", "generated_token_ids", "per_step", "excluded_special_token_steps",
        "mean_generated_token_probability", "min_generated_token_probability", "mean_predictive_entropy",
        "max_predictive_entropy", "mean_token_nll", "num_generated_steps", "num_non_special_answer_tokens",
        "timestamp", "result_schema_version", "condition_index", "condition_key", "condition_type",
        "corruption_family", "condition_severity", "corruption_parameters", "input_image_path",
        "image_sha256", "normalized_generated_answer", "normalized_ground_truth", "is_correct",
        "normalization", "generation_kwargs", "checkpoint_generation_config", "greedy_validation",
        "prompt_template", "run_provenance", "model_slug", "config_path", "config_sha256",
        "prompt_template_sha256", "inherited_repetition_penalty", "active_logits_processors", "top_k",
        "run_mode", "output_root", "vocabulary", "eos_reached", "hit_max_new_tokens", "stop_reason",
        "step_diagnostics", "answer_level_diagnostics", "production_reference",
    }
    if cond["condition_type"] == "corrupted":
        keys |= {"corruption", "severity", "image_path", *cond["params"]}
    return keys


def validate_view(view: dict, kind: str, step: dict, vocabulary: dict, where: str) -> None:
    is_raw = kind == "raw"
    value_key = "logit" if is_raw else "score"
    view_keys = RAW_VIEW_KEYS if is_raw else PROCESSED_VIEW_KEYS
    entry_keys = RAW_ENTRY_KEYS if is_raw else PROCESSED_ENTRY_KEYS
    if not isinstance(view, dict) or list(view) != view_keys:
        raise IntegrityError(f"{where}: {kind} keys differ from the frozen schema.")
    for key in view_keys:
        if key in ("top_k", "top_k_boundary_tie", "chosen_token_rank", "chosen_token_num_tied_others",
                   "num_nonfinite_scores"):
            continue
        if not is_finite_float(view[key]):
            raise IntegrityError(f"{where}: {kind}.{key} is not a finite float.")
    if type(view["top_k_boundary_tie"]) is not bool:
        raise IntegrityError(f"{where}: {kind}.top_k_boundary_tie is not a bool.")
    rank, tied = view["chosen_token_rank"], view["chosen_token_num_tied_others"]
    if not is_int(rank) or rank < 1 or not is_int(tied) or tied < 0:
        raise IntegrityError(f"{where}: {kind} chosen rank/tie counts invalid.")
    if abs(view["full_probability_mass"] - 1.0) > PROBABILITY_MASS_TOLERANCE:
        raise IntegrityError(f"{where}: {kind}.full_probability_mass out of tolerance.")
    if not 0.0 <= view["chosen_token_probability"] <= 1.0:
        raise IntegrityError(f"{where}: {kind}.chosen_token_probability outside [0, 1].")

    entries = view["top_k"]
    if not isinstance(entries, list) or len(entries) != TOP_K:
        raise IntegrityError(f"{where}: {kind}.top_k does not hold {TOP_K} entries.")
    ids = []
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or list(entry) != entry_keys:
            raise IntegrityError(f"{where}: {kind}.top_k[{position}] keys differ from the frozen schema.")
        token_id = entry["token_id"]
        if entry["rank"] != position or not is_int(token_id) or not 0 <= token_id < vocabulary["logits_dim"]:
            raise IntegrityError(f"{where}: {kind}.top_k[{position}] rank/token_id invalid.")
        if not is_finite_float(entry[value_key]) or not is_finite_float(entry["probability"]) or \
                not 0.0 <= entry["probability"] <= 1.0:
            raise IntegrityError(f"{where}: {kind}.top_k[{position}] values invalid.")
        status = expected_token_status(token_id, vocabulary["tokenizer_len"], vocabulary["special_token_ids"])
        if entry["token_status"] != status:
            raise IntegrityError(f"{where}: {kind}.top_k[{position}] token_status != {status}.")
        if status == "unassigned_id":
            if entry["token_string"] is not None or entry["token_text"] is not None:
                raise IntegrityError(f"{where}: unassigned id {token_id} carries token text.")
        elif not isinstance(entry["token_string"], str) or not isinstance(entry["token_text"], str):
            raise IntegrityError(f"{where}: assigned id {token_id} lacks token text.")
        if not is_raw and type(entry["in_repetition_penalty_token_set"]) is not bool:
            raise IntegrityError(f"{where}: in_repetition_penalty_token_set is not a bool.")
        ids.append(token_id)
    if len(set(ids)) != TOP_K:
        raise IntegrityError(f"{where}: {kind}.top_k token ids are not unique.")
    # Order is certified on logits/scores only. Probabilities are not required
    # to be monotone: they are read from the full-vector softmax at the certified
    # ids, and float32 exp/log_softmax need not preserve order exactly.
    for a, b in zip(entries, entries[1:]):
        ordered = a[value_key] > b[value_key] or (a[value_key] == b[value_key] and a["token_id"] < b["token_id"])
        if not ordered:
            raise IntegrityError(f"{where}: {kind}.top_k is not in (descending value, ascending id) order.")

    rederived = {
        "top1_probability": entries[0]["probability"],
        "top2_probability": entries[1]["probability"],
        "top1_minus_top2_probability_margin": entries[0]["probability"] - entries[1]["probability"],
        f"top1_{value_key}": entries[0][value_key],
        f"top2_{value_key}": entries[1][value_key],
        f"top1_minus_top2_{value_key}_margin": entries[0][value_key] - entries[1][value_key],
        "top20_probability_mass": ordered_sum([e["probability"] for e in entries]),
    }
    for key, value in rederived.items():
        if not strict_equal(view[key], value):
            raise IntegrityError(f"{where}: {kind}.{key} does not re-derive exactly from top_k.")

    chosen_value = view[f"chosen_token_{value_key}"]
    greater_in_top = sum(1 for e in entries if e[value_key] > chosen_value)
    equal_in_top = sum(1 for e in entries if e[value_key] == chosen_value)
    if step["token_id"] in ids:
        chosen = entries[ids.index(step["token_id"])]
        if not strict_equal(chosen[value_key], chosen_value) or \
                not strict_equal(chosen["probability"], view["chosen_token_probability"]):
            raise IntegrityError(f"{where}: {kind} chosen token disagrees with its top_k entry.")
    elif chosen_value > entries[-1][value_key]:
        raise IntegrityError(f"{where}: {kind} chosen value exceeds the 20th value but the token is not in top_k.")
    if chosen_value >= entries[-1][value_key]:
        # every strictly greater value is inside the stored top-k
        if rank != 1 + greater_in_top:
            raise IntegrityError(f"{where}: {kind}.chosen_token_rank inconsistent with top_k.")
    elif rank < 1 + TOP_K:
        raise IntegrityError(f"{where}: {kind}.chosen_token_rank too small for a value below the top_k.")
    if chosen_value >= entries[-1][value_key] and tied < equal_in_top - 1:
        raise IntegrityError(f"{where}: {kind}.chosen_token_num_tied_others smaller than ties inside top_k.")

    if not is_raw:
        if view["num_nonfinite_scores"] != 0:
            raise IntegrityError(f"{where}: processed.num_nonfinite_scores != 0.")
        if rank != 1 or ids[0] != step["token_id"]:
            raise IntegrityError(f"{where}: generated token is not processed rank 1.")


def validate_result(path: Path, cond: dict, spec: dict, config: dict, vocabulary=None) -> dict:
    """Return the parsed record if it is a complete, valid, production-reproducing
    diagnostic result for exactly this condition/model; raise IntegrityError otherwise."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"{path}: unreadable or malformed JSON ({exc}).") from exc
    if not isinstance(data, dict):
        raise IntegrityError(f"{path}: JSON root is not an object.")
    if set(data) != expected_top_level_keys(cond):
        raise IntegrityError(f"{path}: top-level keys differ from the frozen schema.")

    def require(field, expected):
        if not strict_equal(data[field], expected):
            raise IntegrityError(f"{path}: {field}={data[field]!r}, expected {expected!r}.")

    for field, value in static_fields(spec, config).items():
        require(field, value)
    require("model_slug", spec["slug"])
    require("model_id", spec["model_id"])
    require("model_revision", spec["revision"])
    require("dtype", config["dtype"])
    require("do_sample", config["do_sample"])
    require("num_beams", config["num_beams"])
    require("max_new_tokens", config["max_new_tokens"])
    require("entropy_log_base", "natural")
    require("entropy_unit", "nats")
    require("generation_kwargs", expected_generation_kwargs(config))
    require("prompt_template", config["prompt_template"])
    require("normalization", NORMALIZATION_STEPS)
    require("greedy_validation", GREEDY_VALIDATION)
    require("image_id", cond["image_id"])
    require("question_id", cond["question_id"])
    require("question", cond["question"])
    require("ground_truth", cond["ground_truth"])
    require("condition_key", cond["key"])
    require("condition_index", cond["index"])
    require("condition_type", cond["condition_type"])
    require("corruption_family", cond["family"])
    require("condition_severity", cond["severity"])
    require("corruption_parameters", cond["params"])
    require("input_image_path", cond["image_path_str"])
    require("image_sha256", cond["image_sha256"])
    if cond["condition_type"] == "corrupted":
        require("corruption", cond["corruption"])
        require("severity", cond["severity"])
        require("image_path", cond["image_path_str"])
        for name, value in cond["params"].items():
            require(name, value)
    if data["checkpoint_generation_config"].get("repetition_penalty") != EXPECTED_CHECKPOINT_REPETITION_PENALTY:
        raise IntegrityError(f"{path}: checkpoint_generation_config repetition_penalty != 1.05.")

    vocab = data["vocabulary"]
    expected_vocab_fixed = {
        "logits_dim": spec["logits_dim"],
        "tokenizer_len": EXPECTED_TOKENIZER_LEN,
        "unassigned_id_range": [EXPECTED_TOKENIZER_LEN, spec["logits_dim"] - 1],
        "num_unassigned_ids": spec["logits_dim"] - EXPECTED_TOKENIZER_LEN,
        "added_token_id_range": list(EXPECTED_ADDED_TOKEN_ID_RANGE),
    }
    if not isinstance(vocab, dict) or list(vocab) != list(expected_vocab_fixed) + ["special_token_ids", "eos_token_ids"]:
        raise IntegrityError(f"{path}: vocabulary keys differ from the frozen schema.")
    for key, value in expected_vocab_fixed.items():
        if not strict_equal(vocab[key], value):
            raise IntegrityError(f"{path}: vocabulary.{key}={vocab[key]!r}, expected {value!r}.")
    eos_ok = vocab["eos_token_ids"] == EXPECTED_EOS_TOKEN_IDS
    specials = vocab["special_token_ids"]
    if not eos_ok or not isinstance(specials, list) or specials != sorted(set(specials)) or \
            not all(is_int(i) and 0 <= i < EXPECTED_TOKENIZER_LEN for i in specials):
        raise IntegrityError(f"{path}: vocabulary special/eos ids invalid.")
    if vocabulary is not None and not strict_equal(vocab, vocabulary):
        raise IntegrityError(f"{path}: vocabulary differs from the loaded tokenizer.")

    # Frozen per_step record: internal consistency and aggregates.
    per_step = data["per_step"]
    token_ids = data["generated_token_ids"]
    if not isinstance(per_step, list) or not per_step or not isinstance(token_ids, list):
        raise IntegrityError(f"{path}: per_step/generated_token_ids missing or empty.")
    if len(per_step) != len(token_ids) or data["num_generated_steps"] != len(token_ids):
        raise IntegrityError(f"{path}: step count mismatch.")
    for i, step in enumerate(per_step):
        if step.get("step_index") != i or step.get("token_id") != token_ids[i]:
            raise IntegrityError(f"{path}: per_step[{i}] does not match generated_token_ids.")
        if step.get("is_special_token") is not (token_ids[i] in specials):
            raise IntegrityError(f"{path}: per_step[{i}].is_special_token disagrees with special_token_ids.")
        for key in ("generated_token_probability", "predictive_entropy"):
            if not is_finite_float(step.get(key)):
                raise IntegrityError(f"{path}: per_step[{i}].{key} is not a finite float.")
    special_steps = [s["step_index"] for s in per_step if s["is_special_token"]]
    require("excluded_special_token_steps", special_steps)
    non_special = [s for s in per_step if not s["is_special_token"]]
    if not non_special:
        raise IntegrityError(f"{path}: no non-special answer tokens.")
    probs = [s["generated_token_probability"] for s in non_special]
    ents = [s["predictive_entropy"] for s in non_special]
    extra = derive_extra_metrics(per_step)
    for field, value in {
        "mean_generated_token_probability": sum(probs) / len(probs),
        "min_generated_token_probability": min(probs),
        "mean_predictive_entropy": sum(ents) / len(ents),
        "max_predictive_entropy": extra["max_predictive_entropy"],
        "mean_token_nll": extra["mean_token_nll"],
        "num_non_special_answer_tokens": len(non_special),
    }.items():
        require(field, value)
    if not isinstance(data["generated_answer"], str):
        raise IntegrityError(f"{path}: generated_answer is not a string.")
    norm_pred = normalize_answer(data["generated_answer"])
    norm_gt = normalize_answer(cond["ground_truth"])
    require("normalized_generated_answer", norm_pred)
    require("normalized_ground_truth", norm_gt)
    require("is_correct", norm_pred == norm_gt)

    for field, value in stop_fields(token_ids, config["max_new_tokens"]).items():
        require(field, value)

    # step_diagnostics
    diags = data["step_diagnostics"]
    if not isinstance(diags, list) or len(diags) != len(token_ids):
        raise IntegrityError(f"{path}: step_diagnostics length differs from the generated length.")
    for i, step in enumerate(diags):
        where = f"{path}: step_diagnostics[{i}]"
        if not isinstance(step, dict) or list(step) != STEP_KEYS:
            raise IntegrityError(f"{where}: keys differ from the frozen schema.")
        if step["step_index"] != i or step["token_id"] != token_ids[i] or \
                step["is_special_token"] is not per_step[i]["is_special_token"] or \
                step["included_in_answer_aggregates"] is not (not per_step[i]["is_special_token"]):
            raise IntegrityError(f"{where}: identity fields disagree with per_step.")
        validate_view(step["raw"], "raw", step, vocab, where)
        validate_view(step["processed"], "processed", step, vocab, where)
        if not strict_equal(step["raw"]["chosen_token_probability"], per_step[i]["generated_token_probability"]) or \
                not strict_equal(step["raw"]["predictive_entropy"], per_step[i]["predictive_entropy"]):
            raise IntegrityError(f"{where}: raw probability/entropy differ from per_step.")
        if step["raw"]["predictive_entropy"] < ENTROPY_LOWER_BOUND:
            raise IntegrityError(f"{where}: raw entropy negative.")

    answer_level = data["answer_level_diagnostics"]
    if not isinstance(answer_level, dict) or list(answer_level) != ANSWER_LEVEL_KEYS:
        raise IntegrityError(f"{path}: answer_level_diagnostics keys differ from the frozen schema.")
    require("answer_level_diagnostics", answer_level_diagnostics(diags))

    provenance = data["run_provenance"]
    if not isinstance(provenance, dict) or list(provenance) != RUN_PROVENANCE_KEYS:
        raise IntegrityError(f"{path}: run_provenance keys differ from the frozen schema.")
    if provenance["plan_sha256"] != FROZEN_PLAN_SHA256:
        raise IntegrityError(f"{path}: run_provenance.plan_sha256 is not the frozen plan.")
    if provenance["run_mode"] != spec["run_mode"] or provenance["output_root"] != str(spec["output_root"]):
        raise IntegrityError(f"{path}: run_provenance run_mode/output_root belong to another output root.")

    require("production_reference", reproduce_production(data, cond, spec, config))
    return data


# ------------------------------------------------------------------- outputs

def write_final_outputs(output_dir: Path, plan: dict, spec: dict, config: dict, vocabulary=None) -> dict:
    records = [(cond, validate_result(output_dir / cond["output_relpath"], cond, spec, config, vocabulary))
               for cond in plan["conditions"]]
    if len(records) != EXPECTED_TOTAL_CONDITIONS:
        raise IntegrityError(f"Expected {EXPECTED_TOTAL_CONDITIONS} results, have {len(records)}.")
    first_vocab = records[0][1]["vocabulary"]
    if any(not strict_equal(data["vocabulary"], first_vocab) for _, data in records):
        raise IntegrityError("vocabulary records differ between result files.")

    rows = []
    for cond, data in records:
        row = {col: data.get(col, "") for col in ALL_SUMMARY_COLUMNS}
        row["corruption"] = data.get("corruption", "none")
        row["severity"] = cond["severity"]
        for col in ("eos_reached", "hit_max_new_tokens", "stop_reason"):
            row[col] = data[col]
        row.update({k: v for k, v in data["answer_level_diagnostics"].items() if k != "step_set"})
        rows.append(row)
    summary_path = output_dir / "summary_all_conditions.csv"
    assert_inside(summary_path, output_dir)
    status = {str(summary_path): write_or_verify(summary_path, csv_text(SUMMARY_COLUMNS, rows))}
    correct = sum(1 for _, d in records if d["is_correct"])
    print(f"SUMMARY {json.dumps(status)}; accuracy {correct}/{len(records)}", flush=True)
    return status


def write_sha256sums(output_dir: Path, job_id) -> str:
    sums_path = output_dir / f"SHA256SUMS_{job_id or 'nojob'}.txt"
    assert_inside(sums_path, output_dir)
    files = sorted(p for p in output_dir.rglob("*")
                   if p.is_file() and not p.name.startswith("SHA256SUMS_") and not p.name.endswith(".tmp"))
    text = "".join(f"{sha256_file(p)}  {p}\n" for p in files)
    write_or_verify(sums_path, text)
    print(f"SHA256SUMS: {len(files)} files -> {sums_path}", flush=True)
    return str(sums_path)


def select_conditions(output_dir: Path, plan: dict, spec: dict, config: dict, smoke_keys: list) -> tuple:
    """Resume classification inside THIS output root only. Every existing file
    must validate for this run_mode/output_root (else STOP). Production runs
    every condition without a valid production result; smoke runs only the
    selected keys."""
    if (spec["run_mode"] == "smoke") != bool(smoke_keys):
        raise IntegrityError("Condition keys are selectable in smoke mode only, and smoke mode requires them.")
    unknown = sorted(set(smoke_keys) - {c["key"] for c in plan["conditions"]})
    if unknown:
        raise IntegrityError(f"--only keys not in the frozen plan: {unknown}")
    todo, skipped = [], []
    for cond in plan["conditions"]:
        path = output_dir / cond["output_relpath"]
        if path.exists():
            validate_result(path, cond, spec, config)
            skipped.append(cond["key"])
        elif spec["run_mode"] == "production" or cond["key"] in smoke_keys:
            todo.append(cond)
    print(f"RESUME [{spec['run_mode']} root {output_dir}]: {len(skipped)} valid existing results will be "
          f"skipped; {len(todo)} to run.", flush=True)
    return todo, skipped


# ----------------------------------------------------------------- preflight

def run_preflight(args, spec: dict, config: dict, plan: dict, output_dir: Path) -> None:
    snapshot = check_snapshot(spec)
    production = check_all_production(plan, spec, config)
    existing = [str(output_dir / c["output_relpath"]) for c in plan["conditions"]
                if (output_dir / c["output_relpath"]).exists()]
    conds = plan["conditions"]
    report = {
        "preflight": f"token diagnostics {spec['slug']} 260-condition plan (CPU/read-only; no model weights loaded)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        **git_info(),
        "model_slug": spec["slug"],
        "model_id": config["model_id"],
        "model_revision": config["revision"],
        **static_fields(spec, config),
        "clean_manifest": str(args.clean_manifest),
        "clean_image_dir": str(args.clean_image_dir),
        "output_dir": str(output_dir),
        "total_conditions": len(conds),
        "family_counts": plan["family_counts"],
        "severity_counts": plan["severity_counts"],
        "checks_passed": plan["checks"] + [
            f"plan_sha256 equals the frozen plan {FROZEN_PLAN_SHA256}",
            "pinned snapshot: shard count, index, config vocab_size, generation_config "
            "repetition_penalty=1.05 and eos_token_id",
            "all 260 production counterparts present; identity/model/generation fields match the plan",
        ],
        "first_condition": conds[0]["key"],
        "last_condition": conds[-1]["key"],
        "plan_sha256": plan["plan_sha256"],
        **snapshot,
        **production,
        "existing_results_in_output_root": len(existing),
    }
    report_path = output_dir / "preflight" / "preflight_report.json"
    assert_inside(report_path, output_dir)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        for key in PREFLIGHT_BINDING_KEYS:
            if previous.get(key) != report[key]:
                raise IntegrityError(f"{report_path} has a different {key}; refusing to overwrite.")
        print(f"Existing preflight report kept (same plan/model/mode/root/production digest): {report_path}")
    else:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(report_path, text)
        print(f"Preflight report written: {report_path}")
    print(text)


# ----------------------------------------------------------------- inference

def run_inference(args, spec: dict, config: dict, plan: dict, output_dir: Path) -> None:
    import tokenizers
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise IntegrityError("HF_HUB_OFFLINE=1 is required for the production run.")
    if os.environ.get("HF_HUB_CACHE") != spec["hf_hub_cache"]:
        raise IntegrityError(f"HF_HUB_CACHE must be {spec['hf_hub_cache']} for {spec['slug']}.")
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION or torch.__version__ != EXPECTED_TORCH_VERSION:
        raise IntegrityError(
            f"transformers {transformers.__version__} / torch {torch.__version__}; production used "
            f"{EXPECTED_TRANSFORMERS_VERSION} / {EXPECTED_TORCH_VERSION}."
        )
    git = git_info()
    if git["git_branch"] != EXPECTED_BRANCH or git["git_tracked_modifications"]:
        raise IntegrityError(f"Need branch {EXPECTED_BRANCH} with 0 tracked modifications; have {git}.")
    snapshot = check_snapshot(spec)

    report_path = output_dir / "preflight" / "preflight_report.json"
    if not report_path.exists():
        raise IntegrityError(f"Run --preflight first; {report_path} is missing.")
    committed = json.loads(report_path.read_text(encoding="utf-8"))
    production = check_all_production(plan, spec, config)
    for key, value in (("plan_sha256", plan["plan_sha256"]), ("model_slug", spec["slug"]),
                       ("production_digest_sha256", production["production_digest_sha256"]),
                       ("config_sha256", sha256_file(spec["config_path"])),
                       ("run_mode", spec["run_mode"]), ("output_root", str(spec["output_root"]))):
        if committed.get(key) != value:
            raise IntegrityError(f"{key} {value} != preflight report {committed.get(key)}.")

    check_output_logits_supported()

    # Resume classification BEFORE loading the model: every existing file must be valid.
    smoke_keys = list(dict.fromkeys(args.only))
    todo, skipped = select_conditions(output_dir, plan, spec, config, smoke_keys)

    run_record = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model_slug": spec["slug"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        **git,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "snapshot_path": snapshot["snapshot_path"],
        "runner": "scripts/run_token_diagnostics.py",
        "plan_sha256": plan["plan_sha256"],
        "run_mode": spec["run_mode"],
        "output_root": str(spec["output_root"]),
        "smoke_keys": smoke_keys,
        "skipped_existing": skipped,
    }
    log_dir = output_dir / "run_logs"
    log_path = log_dir / (f"run_{run_record['started_utc'].replace(':', '').replace('+0000', 'Z')}_"
                          f"{run_record['slurm_job_id']}.json")
    assert_inside(log_path, output_dir)
    vocabulary = None

    if not todo:
        print("No selected condition is missing a valid result; no model load needed.", flush=True)
    else:
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != EXPECTED_GPU_NAME:
            raise IntegrityError(f"Bitwise reproduction requires an {EXPECTED_GPU_NAME}.")
        processor = AutoProcessor.from_pretrained(config["model_id"], revision=config["revision"])
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config["model_id"],
            revision=config["revision"],
            dtype=resolve_dtype(config["dtype"]),
            device_map="auto",
        )
        model.eval()
        penalty = model.generation_config.repetition_penalty
        if type(penalty) is not float or penalty != EXPECTED_CHECKPOINT_REPETITION_PENALTY:
            raise IntegrityError(f"Checkpoint repetition_penalty={penalty!r}; expected the inherited 1.05.")
        if list(model.generation_config.eos_token_id) != EXPECTED_EOS_TOKEN_IDS:
            raise IntegrityError(f"Checkpoint eos_token_id {model.generation_config.eos_token_id} != {EXPECTED_EOS_TOKEN_IDS}.")
        if model.config.get_text_config().vocab_size != spec["logits_dim"]:
            raise IntegrityError(f"Model vocab_size != {spec['logits_dim']}.")
        table = TokenTable(processor.tokenizer, spec["logits_dim"])
        vocabulary = table.vocabulary_record()
        for key in skipped:  # skipped results must match the loaded tokenizer too
            cond = next(c for c in plan["conditions"] if c["key"] == key)
            validate_result(output_dir / cond["output_relpath"], cond, spec, config, vocabulary)

        run_record["gpu_name"] = torch.cuda.get_device_name(0)
        run_record["model_param_dtype"] = str(next(model.parameters()).dtype)
        run_record["vocabulary"] = vocabulary
        provenance = {
            "checkpoint_generation_config": model.generation_config.to_diff_dict(),
            "run": {key: run_record.get(key) for key in RUN_PROVENANCE_KEYS},
        }
        log_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(log_path, json.dumps(run_record, indent=2, allow_nan=False) + "\n")

        capture = GenerateCapture(model)
        for n, cond in enumerate(todo, 1):
            out_path = output_dir / cond["output_relpath"]
            assert_inside(out_path, output_dir)
            if out_path.exists():
                raise IntegrityError(f"{out_path} appeared during the run; refusing to overwrite.")
            capture.reset()
            try:
                sample = process_sample(
                    processor=processor,
                    model=model,
                    prompt_template=config["prompt_template"],
                    do_sample=config["do_sample"],
                    num_beams=config["num_beams"],
                    max_new_tokens=config["max_new_tokens"],
                    image_path=cond["image_path"],
                    question=cond["question"],
                )
                record = capture.take_single()
                check_generate_call(record, config)
                with torch.inference_mode():
                    step_diagnostics = compute_step_diagnostics(record, sample, table, spec["logits_dim"], penalty)
                del record
                result = build_diagnostic_result(cond, spec, config, sample, step_diagnostics, vocabulary, provenance)
                try:
                    text = json.dumps(result, indent=2, allow_nan=False)
                except ValueError as exc:
                    raise IntegrityError(f"Non-finite value in result: {exc}") from exc
            except Exception as exc:
                print(f"FATAL condition={cond['key']} index={cond['index']} image={cond['image_path_str']}: {exc}",
                      file=sys.stderr, flush=True)
                raise
            out_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(out_path, text)
            validate_result(out_path, cond, spec, config, vocabulary)  # read-back self-check
            print(
                f"[{n}/{len(todo)}] {cond['key']}\t{result['generated_answer']!r}\t"
                f"steps={result['num_generated_steps']}\treproduced=bitwise",
                flush=True,
            )
        del model

    if spec["run_mode"] == "smoke":
        run_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        log_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(log_path, json.dumps(run_record, indent=2, allow_nan=False) + "\n")
        print(f"SMOKE COMPLETE: {smoke_keys} reproduce production and passed all gates. Output root "
              f"{output_dir} only; the production tree was not touched. summary_all_conditions.csv and "
              "SHA256SUMS are not written in smoke mode.", flush=True)
        return

    run_record["summaries"] = write_final_outputs(output_dir, plan, spec, config, vocabulary)
    run_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    run_record["completed_conditions"] = EXPECTED_TOTAL_CONDITIONS
    run_record["sha256sums_file"] = str(output_dir / f"SHA256SUMS_{run_record['slurm_job_id'] or 'nojob'}.txt")
    log_dir.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        previous = json.loads(log_path.read_text(encoding="utf-8"))
        if previous.get("started_utc") != run_record["started_utc"]:
            raise IntegrityError(f"{log_path} belongs to another run; refusing to overwrite.")
    atomic_write_text(log_path, json.dumps(run_record, indent=2, allow_nan=False) + "\n")
    write_sha256sums(output_dir, run_record["slurm_job_id"])
    print(f"RUN COMPLETE: {spec['slug']} 260/260 conditions reproduce production and passed all gates.", flush=True)


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    run_mode = "smoke" if args.smoke else "production"
    check_root_isolation(args.model)
    output_dir = output_root(args.model, run_mode)
    spec = dict(MODEL_SPECS[args.model], slug=args.model, run_mode=run_mode, output_root=output_dir)
    print(f"RUN MODE: {run_mode}; output root {output_dir}", flush=True)

    config = load_and_check_config(spec)
    plan = build_plan(args.clean_manifest, args.clean_image_dir, output_dir)
    if plan["plan_sha256"] != FROZEN_PLAN_SHA256 or len(plan["conditions"]) != EXPECTED_TOTAL_CONDITIONS:
        raise IntegrityError(f"plan_sha256 {plan['plan_sha256']} is not the frozen {FROZEN_PLAN_SHA256}.")
    for cond in plan["conditions"]:
        if production_path(spec, cond).resolve() == (output_dir / cond["output_relpath"]).resolve():
            raise IntegrityError("A diagnostic output path coincides with a production path.")
    scan_output_dir(output_dir, plan)
    print(f"PLAN OK: {spec['slug']} {len(plan['conditions'])} conditions, plan_sha256={plan['plan_sha256']}",
          flush=True)

    if args.preflight:
        run_preflight(args, spec, config, plan, output_dir)
        return
    run_inference(args, spec, config, plan, output_dir)


if __name__ == "__main__":
    try:
        main()
    except IntegrityError as exc:
        print(f"INTEGRITY STOP: {exc}", file=sys.stderr, flush=True)
        sys.exit(3)
