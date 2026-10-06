"""Blinded 7B semantic-review packet generator (Checkpoint 18B).

Implements the protocol frozen in commit 332e69c (Checkpoint 18A):
    docs/research_freeze/7B_SEMANTIC_CORRECTNESS_SENSITIVITY_PROTOCOL.md   (7b-semantic-correctness-sensitivity-v1)

The protocol is the source of truth. The review unit, deduplication key, canonical order, seed,
clean-image resolution rule and blinding rules below are taken from its sections 5, 6, 10 and 12.

Modes (run from the repository root):
    --validate-only   integrity and structural gates on the real repository (protocol, pinned inputs,
                      7B identity, paired-condition schema, JPEG-manifest structure, clean-image
                      resolution and SHA-256 under --clean-image-root) plus synthetic unit tests of the
                      packet algorithm. Never builds the real review pool, never derives the real
                      review-item count or permutation, never prints answer text, writes no file.
    --generate        all gates, then builds the real review pool and writes the official outputs
                      atomically: public text outputs to results/7b_semantic_sensitivity/review_packet/
                      and private outputs (mapping, opaque-ID image copies, image manifest) to
                      --private-output-dir, which must lie outside the repository and must not exist.
                      Requires this generator and the protocol to be committed and unmodified.
                      Never overwrites an existing packet.
    --check           before generation: reports that no packet exists and builds nothing (exit 3).
                      After generation: rebuilds every output in memory and compares public files
                      byte-for-byte and private files hash-for-hash; never writes.

No model code, no network access, no token-diagnostic file and no inference are involved.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # importing the pinned normalization module must not create files

REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Pinned protocol and inputs (protocol sections 3-4)
# --------------------------------------------------------------------------

PROTOCOL_PATH = Path("docs/research_freeze/7B_SEMANTIC_CORRECTNESS_SENSITIVITY_PROTOCOL.md")
PROTOCOL_COMMIT = "332e69cf790c3dd918831787df3eed483c73dad5"
PROTOCOL_SHA256 = "cf39d141df0e777d09003b7530ad11fd873644a6c544582b92e241dab35a917f"
PROTOCOL_VERSION = "7b-semantic-correctness-sensitivity-v1"

PAIRED = Path("results/3b_7b_comparison/paired_conditions.csv")
NORMALIZER = Path("scripts/analyze_blur_trajectories.py")
JPEG_MANIFEST = Path("data/pilot/jpeg_manifest.csv")
INPUT_SHA256 = {  # protocol section 4 (LF bytes)
    PAIRED: "d82d04b28a84e07266c5e88073f2add7300170de13b2899bc2d253a1bb884367",
    Path("results/3b_7b_comparison/trajectories/trajectory_long.csv"):
        "fcb64c5e7f5e1ab7f120f53860d4d883fc4a1a6b686b385c1b712e63e439c227",
    Path("results/3b_7b_comparison/phase2c_prefailure/one_step_opportunities.csv"):
        "62e2d507d9f59c73b75ddd6d3ed3ac9910c8e17bce643dd0c5138ba681707696",
    Path("results/3b_7b_comparison/phase2d_warning/signal_performance.csv"):
        "55134c8e1837869e8e9b55594c5bec0ea4977e1b42ef3af1dd5e99c2ae517f79",
    Path("results/3b_7b_comparison/phase2d_warning/cluster_bootstrap_intervals.csv"):
        "57ed57c38a071d485da9586de2be40c54b27010899eba28240176591ba97e9bf",
    Path("results/3b_7b_comparison/phase2d_warning/evaluation_config.json"):
        "96309abd5f500386c35389c2044e0ae15bb747c6c5d449004f2b15115f246427",
    Path("scripts/evaluate_3b_7b_early_warning.py"):
        "086d1a4ef258d2c7c6821a2b0b9eeeaf25b67290944671166bdfa6436d5d5826",
    NORMALIZER: "d3a2d01eb3b07d96f59e0d25e771577db4681188bd903d9a314b45cf9cca7d2d",
    JPEG_MANIFEST: "413b4fddff4f165e8685f4cddd8fe6c42eeda6393c3217d5c5f2772014b51569",
}
# Only PAIRED, NORMALIZER and JPEG_MANIFEST are read for packet construction. The other pinned inputs
# are protocol-level integrity dependencies: their hashes are verified, their values are never read.
THIS_SCRIPT = Path("scripts/build_7b_semantic_review_packet.py")

MODEL_7B_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_7B_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"

# --------------------------------------------------------------------------
# Frozen packet definitions (protocol sections 5, 6, 10, 12)
# --------------------------------------------------------------------------

SEED = 20261004
ID_PREFIX = "SR"
ID_WIDTH = 3
FAMILIES = ("blur", "dark", "noise", "jpeg")
SEVERITIES = ("mild", "medium", "severe")
N_CONDITIONS = 260
N_SAMPLES = 20
KEY_SEPARATOR = ";"  # mapped_condition_keys encoding (condition keys never contain it)

PUBLIC_DIR = Path("results/7b_semantic_sensitivity/review_packet")
PACKET_FILE = "review_packet.csv"
VERIFICATION_FILE = "clean_image_verification.csv"
MANIFEST_FILE = "review_packet_manifest.json"
PUBLIC_FILES = (PACKET_FILE, VERIFICATION_FILE, MANIFEST_FILE)
MAPPING_FILE = "review_item_mapping.csv"
IMAGE_MANIFEST_FILE = "private_image_manifest.csv"
IMAGES_DIR = "images"

PACKET_FIELDS = ("review_item_id", "image_file", "question", "ground_truth", "generated_answer")
VERIFICATION_FIELDS = ("image_id", "question_id", "canonical_source_image_path", "resolved_relative_path",
                       "expected_sha256", "actual_sha256", "byte_size")
MAPPING_FIELDS = ("review_item_id", "image_id", "question_id", "generated_answer", "mapped_condition_keys")
IMAGE_MANIFEST_FIELDS = ("review_item_id", "image_file", "source_sha256", "copied_file_sha256", "byte_size")
CANONICAL_TABLE_FIELDS = ("image_id", "question_id", "generated_answer", "mapped_condition_keys")
FORBIDDEN_PACKET_FRAGMENTS = (
    "correct", "exact", "normalized", "family", "severity", "corruption", "transition", "failure", "recover",
    "uncertainty", "probability", "entropy", "nll", "token", "condition", "image_id", "question_id", "model",
    "metric", "score", "count", "multiplicity", "stage", "3b", "7b",
)
PAIRED_COLUMNS = ("condition_key", "family", "severity", "image_id", "question_id", "question", "ground_truth",
                  "model_7b_id", "model_7b_revision", "model_7b_generated_answer",
                  "model_7b_normalized_prediction", "model_7b_normalized_ground_truth", "model_7b_is_correct")
MANIFEST_COLUMNS = ("image_id", "question_id", "severity", "source_image_path", "source_sha256")

EXIT_OK, EXIT_FAIL, EXIT_NOTHING_TO_COMPARE = 0, 1, 3


class PacketError(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PacketError(message)


# --------------------------------------------------------------------------
# Git / file helpers
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT)
    require(proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], capture_output=True, cwd=REPO_ROOT).returncode == 0


def lf_bytes(path: Path) -> bytes:
    """Working-tree bytes with CRLF normalized to LF (Windows autocrlf checkouts)."""
    return (REPO_ROOT / path).read_bytes().replace(b"\r\n", b"\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_tracked(path: Path) -> bool:
    return bool(git("ls-files", "--", path.as_posix()).strip())


def committed_bytes(path: Path) -> bytes:
    require(is_tracked(path), f"{path} is not tracked.")
    require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")
    return lf_bytes(path)


def read_pinned(path: Path) -> bytes:
    data = committed_bytes(path)
    require(sha256_bytes(data) == INPUT_SHA256[path], f"{path} SHA-256 differs from the pinned value.")
    return data


def parse_csv(data: bytes) -> list:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def same_path(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))


def is_inside(child: Path, parent: Path) -> bool:
    """True if child equals parent or lies anywhere beneath it (resolved, case-normalized)."""
    c = os.path.normcase(str(child.resolve()))
    p = os.path.normcase(str(parent.resolve()))
    return c == p or c.startswith(p.rstrip("\\/") + os.sep)


# --------------------------------------------------------------------------
# Deterministic serialization
# --------------------------------------------------------------------------

def csv_bytes(fields, rows) -> bytes:
    """UTF-8, no BOM, LF line endings, minimal quoting, fixed column order."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(fields)
    for row in rows:
        values = [str(row[f]) for f in fields]
        for value in values:
            require("\r" not in value and "\n" not in value, "A CSV value contains a line break.")
        writer.writerow(values)
    return buffer.getvalue().encode("utf-8")


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def permutation_bytes(perm) -> bytes:
    return "".join(f"{int(p)}\n" for p in perm).encode("ascii")


# --------------------------------------------------------------------------
# Review pool, canonical order, randomization (protocol sections 5, 6, 12)
# --------------------------------------------------------------------------

def encode_condition_keys(keys) -> str:
    for key in keys:
        require(KEY_SEPARATOR not in key, "A condition key contains the mapping separator.")
    return KEY_SEPARATOR.join(sorted(keys))


def canonical_sort_key(item: dict) -> tuple:
    return (item["image_id"], item["question_id"], item["generated_answer"])  # Python str: code-point order


def build_review_items(rows, normalize) -> list:
    """Exact-match-incorrect 7B conditions deduplicated by the exact raw key, in canonical order.

    Exact-match-correct conditions are automatic semantic CORRECT (protocol section 6) and never enter
    the pool. Error messages name condition keys only, never answer text.
    """
    groups = {}
    for row in rows:
        ck = row["condition_key"]
        flag = row["model_7b_is_correct"]
        require(flag in ("True", "False"), f"{ck}: model_7b_is_correct is not True/False.")
        answer = row["model_7b_generated_answer"]
        require(answer != "", f"{ck}: empty generated answer.")
        pred = normalize(answer)
        gt = normalize(row["ground_truth"])
        require(pred == row["model_7b_normalized_prediction"], f"{ck}: stored normalized prediction differs.")
        require(gt == row["model_7b_normalized_ground_truth"], f"{ck}: stored normalized ground truth differs.")
        require((pred == gt) == (flag == "True"), f"{ck}: exact-match flag differs from the frozen rule.")
        if flag == "True":
            continue
        key = (row["image_id"], row["question_id"], answer)  # exact raw key: no normalization of any kind
        groups.setdefault(key, []).append(row)
    items = []
    for key, members in groups.items():
        first = members[0]
        for m in members:
            ck = m["condition_key"]
            require(m["image_id"] == first["image_id"] and m["question_id"] == first["question_id"],
                    f"{ck}: review-item sample differs.")
            require(m["question"] == first["question"], f"{ck}: review-item question differs.")
            require(m["ground_truth"] == first["ground_truth"], f"{ck}: review-item ground truth differs.")
            require(m["model_7b_generated_answer"] == first["model_7b_generated_answer"],
                    f"{ck}: review-item answer differs.")
            require(m["model_7b_is_correct"] == "False", f"{ck}: review-item exact-match status differs.")
        condition_keys = sorted(m["condition_key"] for m in members)
        require(len(set(condition_keys)) == len(condition_keys), "Duplicate condition key inside a review item.")
        items.append({"image_id": key[0], "question_id": key[1], "generated_answer": key[2],
                      "question": first["question"], "ground_truth": first["ground_truth"],
                      "condition_keys": condition_keys})
    items.sort(key=canonical_sort_key)
    return items


def permute(n: int, seed: int) -> list:
    require(n >= 1, "The review pool is empty.")
    perm = np.random.Generator(np.random.PCG64(seed)).permutation(n).tolist()
    require(sorted(perm) == list(range(n)), "Permutation is not a permutation of 0..n-1.")
    return perm


def review_id(position: int) -> str:
    require(0 <= position < 10 ** ID_WIDTH - 1, "Review position exceeds the SR ID width.")
    return f"{ID_PREFIX}{position + 1:0{ID_WIDTH}d}"


def assign_ids(items, perm) -> list:
    """Canonical item perm[j] is placed at review position j and receives review_id(j)."""
    require(len(perm) == len(items), "Permutation length differs from the item count.")
    return [(review_id(j), items[perm[j]]) for j in range(len(items))]


# --------------------------------------------------------------------------
# Blinding gates (protocol section 10)
# --------------------------------------------------------------------------

def check_packet_header(header) -> None:
    require(tuple(header) == PACKET_FIELDS, "Review-packet columns differ from the permitted rater-facing fields.")
    for field in header:
        lowered = field.lower()
        for fragment in FORBIDDEN_PACKET_FRAGMENTS:
            require(fragment not in lowered, f"Review-packet field {field!r} contains forbidden fragment {fragment!r}.")


def check_packet_rows(rows, condition_keys) -> None:
    for row in rows:
        rid = row["review_item_id"]
        require(rid.startswith(ID_PREFIX) and rid[len(ID_PREFIX):].isdigit() and len(rid) == len(ID_PREFIX) + ID_WIDTH,
                "Malformed review_item_id.")
        require(row["image_file"] == f"{rid}.jpg", f"{rid}: image_file is not the opaque <review_item_id>.jpg.")
        for value in row.values():
            for ck in condition_keys:
                require(ck not in value, f"{rid}: a packet value contains a condition key.")


# --------------------------------------------------------------------------
# JPEG manifest and clean-image resolution (protocol section 10.3)
# --------------------------------------------------------------------------

def validate_manifest_rows(rows) -> dict:
    """(image_id, question_id) -> (source_image_path, source_sha256); hard-fails on any inconsistency."""
    require(rows and all(c in rows[0] for c in MANIFEST_COLUMNS), "JPEG manifest lacks required columns.")
    groups = {}
    for row in rows:
        groups.setdefault((row["image_id"], row["question_id"]), []).append(row)
    out = {}
    for sample, members in sorted(groups.items()):
        label = "/".join(sample)
        require(len(members) == 3, f"{label}: expected exactly 3 JPEG-manifest rows.")
        require(sorted(m["severity"] for m in members) == sorted(SEVERITIES),
                f"{label}: JPEG-manifest severities are not exactly mild/medium/severe.")
        paths = {m["source_image_path"] for m in members}
        hashes = {m["source_sha256"] for m in members}
        require(len(paths) == 1, f"{label}: conflicting source_image_path values.")
        require(len(hashes) == 1, f"{label}: conflicting source_sha256 values.")
        path, digest = paths.pop(), hashes.pop()
        require(path != "" and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
                f"{label}: malformed source path or hash.")
        require(path.lower().endswith(".jpg"), f"{label}: clean source is not a .jpg file.")
        out[sample] = (path, digest)
    require(len({p for p, _ in out.values()}) == len(out), "Two samples share one clean source path.")
    return out


def index_root(root: Path) -> dict:
    """Lower-cased entry name -> list of (relative POSIX path, is_regular_file) under root, recursively."""
    require(root.is_dir(), "The clean-image root is not a directory.")
    index = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            full = Path(dirpath) / name
            mode = os.lstat(full).st_mode
            rel = full.relative_to(root).as_posix()
            index.setdefault(name.lower(), []).append((rel, stat.S_ISREG(mode)))
    return index


def resolve_clean_image(root: Path, index: dict, canonical_path: str) -> Path:
    basename = Path(canonical_path).name
    candidates = index.get(basename.lower(), [])
    require(len(candidates) >= 1, f"No clean-image candidate for {basename}.")
    require(len(candidates) == 1, f"{len(candidates)} clean-image candidates for {basename}; exactly one required.")
    rel, regular = candidates[0]
    require(regular, f"The clean-image candidate for {basename} is not a regular file.")
    return root / rel


def verify_clean_images(root: Path, samples: dict) -> tuple:
    """Returns (verification rows, sample -> raw image bytes). Never mutates an image."""
    root = root.resolve()
    index = index_root(root)
    rows, images = [], {}
    for sample, (canonical_path, expected) in sorted(samples.items()):
        path = resolve_clean_image(root, index, canonical_path)
        data = path.read_bytes()
        actual = sha256_bytes(data)
        require(actual == expected, f"{'/'.join(sample)}: clean-image SHA-256 differs from the frozen value.")
        rows.append({"image_id": sample[0], "question_id": sample[1],
                     "canonical_source_image_path": canonical_path,
                     "resolved_relative_path": path.relative_to(root).as_posix(),
                     "expected_sha256": expected, "actual_sha256": actual, "byte_size": len(data)})
        images[sample] = data
    return rows, images


# --------------------------------------------------------------------------
# Output construction (deterministic; no file I/O)
# --------------------------------------------------------------------------

def build_outputs(paired_rows, normalize, verification_rows, sample_images, provenance) -> dict:
    items = build_review_items(paired_rows, normalize)
    for item in items:
        require((item["image_id"], item["question_id"]) in sample_images,
                "A review item has no verified clean image.")
    canonical_table = csv_bytes(CANONICAL_TABLE_FIELDS, [
        {**item, "mapped_condition_keys": encode_condition_keys(item["condition_keys"])} for item in items])
    perm = permute(len(items), provenance["random_seed"])
    assigned = assign_ids(items, perm)

    packet_rows = [{"review_item_id": rid, "image_file": f"{rid}.jpg", "question": item["question"],
                    "ground_truth": item["ground_truth"], "generated_answer": item["generated_answer"]}
                   for rid, item in assigned]
    check_packet_header(PACKET_FIELDS)
    all_keys = [k for item in items for k in item["condition_keys"]]
    check_packet_rows(packet_rows, all_keys)
    packet = csv_bytes(PACKET_FIELDS, packet_rows)

    mapping = csv_bytes(MAPPING_FIELDS, [
        {"review_item_id": rid, "image_id": item["image_id"], "question_id": item["question_id"],
         "generated_answer": item["generated_answer"],
         "mapped_condition_keys": encode_condition_keys(item["condition_keys"])} for rid, item in assigned])

    images, image_rows = {}, []
    for rid, item in assigned:
        data = sample_images[(item["image_id"], item["question_id"])]  # raw byte copy, never re-encoded
        images[f"{rid}.jpg"] = data
        source = sha256_bytes(data)
        copied = sha256_bytes(bytes(data))
        require(copied == source, f"{rid}: copied image SHA-256 differs from its source.")
        image_rows.append({"review_item_id": rid, "image_file": f"{rid}.jpg", "source_sha256": source,
                           "copied_file_sha256": copied, "byte_size": len(data)})
    image_manifest = csv_bytes(IMAGE_MANIFEST_FIELDS, image_rows)
    verification = csv_bytes(VERIFICATION_FIELDS, verification_rows)

    manifest = {
        **{k: v for k, v in provenance.items()},
        "dedup_key": ["image_id", "question_id", "generated_answer"],
        "canonical_sort": "Python str (Unicode code-point) order of (image_id, question_id, generated_answer)",
        "randomization": "numpy.random.Generator(numpy.random.PCG64(random_seed)).permutation(review_item_count); "
                         "canonical item perm[j] -> review position j -> review_item_id SR{j+1:03d}",
        "review_item_count": len(items),
        "human_review_condition_count": len(all_keys),
        "canonical_review_table_sha256": sha256_bytes(canonical_table),
        "permutation_sha256": sha256_bytes(permutation_bytes(perm)),
        "review_packet_sha256": sha256_bytes(packet),
        "clean_image_verification_sha256": sha256_bytes(verification),
        "clean_sample_count": len(verification_rows),
        "private_mapping_sha256": sha256_bytes(mapping),
        "private_mapping_row_count": len(assigned),
        "private_image_count": len(images),
        "private_image_manifest_sha256": sha256_bytes(image_manifest),
    }
    return {
        "public": {PACKET_FILE: packet, VERIFICATION_FILE: verification, MANIFEST_FILE: json_bytes(manifest)},
        "private": {MAPPING_FILE: mapping, IMAGE_MANIFEST_FILE: image_manifest},
        "images": images,
    }


# --------------------------------------------------------------------------
# Atomic first write / no overwrite (Checkpoint 18B1 section 10)
# --------------------------------------------------------------------------

def prepare_targets(repo_root: Path, private_target: Path) -> tuple:
    public_target = repo_root / PUBLIC_DIR
    require(not os.path.lexists(public_target), f"{PUBLIC_DIR} already exists; an official packet is never overwritten.")
    private_target = Path(os.path.abspath(private_target))
    require(not is_inside(private_target, repo_root), "--private-output-dir must lie outside the Git repository.")
    require(not os.path.lexists(private_target), "--private-output-dir already exists; it must not exist.")
    require(private_target.parent.is_dir(), "The parent of --private-output-dir does not exist.")
    require(not is_inside(private_target.parent, repo_root), "--private-output-dir must lie outside the Git repository.")
    return public_target, private_target


def write_tree(target: Path, files: dict) -> None:
    """Write {relative path: bytes} under a new directory, fsync each file, then verify every hash."""
    target.mkdir(parents=False, exist_ok=False)
    for rel, data in files.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    for rel, data in files.items():
        require(sha256_bytes((target / rel).read_bytes()) == sha256_bytes(data), f"Written file {rel} failed verification.")


def atomic_publish(repo_root: Path, private_target: Path, outputs: dict) -> None:
    public_target, private_target = prepare_targets(repo_root, private_target)
    public_parent_created = not public_target.parent.exists()
    public_target.parent.mkdir(parents=True, exist_ok=True)
    public_tmp = public_target.parent / f".{public_target.name}.tmp"
    private_tmp = private_target.parent / f".{private_target.name}.tmp"
    require(not os.path.lexists(public_tmp) and not os.path.lexists(private_tmp), "A temporary output directory already exists.")
    private_files = dict(outputs["private"])
    private_files.update({f"{IMAGES_DIR}/{name}": data for name, data in outputs["images"].items()})
    private_done = False
    try:
        write_tree(private_tmp, private_files)
        write_tree(public_tmp, outputs["public"])
        os.rename(private_tmp, private_target)
        private_done = True
        os.rename(public_tmp, public_target)
    except BaseException:
        if private_done and private_target.exists():
            shutil.rmtree(private_target, ignore_errors=True)
        for tmp in (private_tmp, public_tmp):
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        if public_parent_created and public_target.parent.exists() and not any(public_target.parent.iterdir()):
            public_target.parent.rmdir()
        raise


# --------------------------------------------------------------------------
# Real-repository gates
# --------------------------------------------------------------------------

def verify_repository_root() -> None:
    top = Path(git("rev-parse", "--show-toplevel").strip())
    require(same_path(top, REPO_ROOT), "The script is not inside the expected repository root.")


def verify_protocol() -> None:
    require(git_ok("cat-file", "-e", f"{PROTOCOL_COMMIT}^{{commit}}"), f"Protocol commit {PROTOCOL_COMMIT} not found.")
    require(git_ok("merge-base", "--is-ancestor", PROTOCOL_COMMIT, "HEAD"),
            f"Protocol commit {PROTOCOL_COMMIT[:7]} is not an ancestor of HEAD.")
    data = committed_bytes(PROTOCOL_PATH)
    require(sha256_bytes(data) == PROTOCOL_SHA256, "Protocol SHA-256 differs from the frozen value.")
    frozen = git("show", f"{PROTOCOL_COMMIT}:{PROTOCOL_PATH.as_posix()}").encode("utf-8")
    require(frozen == data, f"Protocol differs from its version in commit {PROTOCOL_COMMIT[:7]}.")
    require(f"Methods version: `{PROTOCOL_VERSION}`".encode() in data, "Protocol version string not found.")


def verify_pinned_inputs() -> None:
    for path in INPUT_SHA256:
        read_pinned(path)
        require("token_diagnostics" not in path.as_posix(), "A token-diagnostic file is pinned.")


def load_normalizer():
    read_pinned(NORMALIZER)
    spec = importlib.util.spec_from_file_location("frozen_normalizer", REPO_ROOT / NORMALIZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    normalize = getattr(module, "normalize_answer", None)
    require(callable(normalize), "Pinned module lacks normalize_answer.")
    for raw, expected in ((" The Cat. ", "the cat"), ("Yes,  it IS!", "yes it is"), ("2", "2")):
        require(normalize(raw) == expected, "Frozen normalize_answer fails its synthetic sanity check.")
    return normalize


def load_paired_structure() -> tuple:
    """Schema and identity checks that never enumerate, deduplicate or print answer text."""
    rows = parse_csv(read_pinned(PAIRED))
    require(len(rows) == N_CONDITIONS, "paired_conditions.csv does not have 260 rows.")
    require(all(c in rows[0] for c in PAIRED_COLUMNS), "paired_conditions.csv lacks required columns.")
    keys = [r["condition_key"] for r in rows]
    require(len(set(keys)) == N_CONDITIONS, "Condition keys are not unique.")
    expected_cells = {("clean", "clean"): N_SAMPLES}
    expected_cells.update({(f, s): N_SAMPLES for f in FAMILIES for s in SEVERITIES})
    cells = {}
    samples = {}
    for r in rows:
        ck = r["condition_key"]
        require(r["image_id"].isdigit() and r["question_id"].isdigit(), f"{ck}: non-digit sample identifier.")
        require(ck == f"{r['family']}/{r['severity']}/{r['image_id']}/{r['question_id']}", f"{ck}: malformed key.")
        require(r["model_7b_id"] == MODEL_7B_ID and r["model_7b_revision"] == MODEL_7B_REVISION,
                f"{ck}: 7B model identity or revision differs.")
        require(r["model_7b_is_correct"] in ("True", "False"), f"{ck}: model_7b_is_correct is not True/False.")
        cells[(r["family"], r["severity"])] = cells.get((r["family"], r["severity"]), 0) + 1
        sample = (r["image_id"], r["question_id"])
        samples.setdefault(sample, set()).add((r["question"], r["ground_truth"]))
    require(cells == expected_cells, "Family/severity condition counts differ from 20 clean + 4 x 3 x 20.")
    require(len(samples) == N_SAMPLES, "paired_conditions.csv does not have 20 samples.")
    require(all(len(v) == 1 for v in samples.values()), "A sample has more than one question or ground truth.")
    return rows, set(samples)


def gather_real_inputs(clean_root: Path) -> dict:
    verify_repository_root()
    verify_protocol()
    verify_pinned_inputs()
    normalize = load_normalizer()
    paired_rows, paired_samples = load_paired_structure()
    manifest_samples = validate_manifest_rows(parse_csv(read_pinned(JPEG_MANIFEST)))
    require(len(manifest_samples) == N_SAMPLES, "JPEG manifest does not describe 20 samples.")
    require(set(manifest_samples) == paired_samples, "JPEG-manifest samples differ from the paired-condition samples.")
    verification_rows, sample_images = verify_clean_images(clean_root, manifest_samples)
    require(len(verification_rows) == N_SAMPLES, "Not all 20 clean images were verified.")
    return {"normalize": normalize, "paired_rows": paired_rows, "verification_rows": verification_rows,
            "sample_images": sample_images}


def committed_generator() -> tuple:
    data = committed_bytes(THIS_SCRIPT)
    commit = git("log", "-1", "--format=%H", "--", THIS_SCRIPT.as_posix()).strip()
    require(len(commit) == 40, "Cannot determine the generator commit.")
    return commit, sha256_bytes(data)


def provenance_record(generator_commit: str, generator_sha: str) -> dict:
    return {
        "methods_version": PROTOCOL_VERSION,
        "protocol_path": PROTOCOL_PATH.as_posix(),
        "protocol_commit": PROTOCOL_COMMIT,
        "protocol_sha256": PROTOCOL_SHA256,
        "generator_path": THIS_SCRIPT.as_posix(),
        "generator_commit": generator_commit,
        "generator_sha256": generator_sha,
        "random_seed": SEED,
        "numpy_version": np.__version__,
        "model_7b_id": MODEL_7B_ID,
        "model_7b_revision": MODEL_7B_REVISION,
        "pinned_input_sha256": {p.as_posix(): h for p, h in sorted(INPUT_SHA256.items(), key=lambda kv: kv[0].as_posix())},
        "hash_convention": "SHA-256 of LF bytes for text inputs and outputs; raw bytes for images",
    }


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def run_check(repo_root: Path, rebuild) -> int:
    """Filesystem preflight first: before generation nothing is built and no real pool is constructed."""
    public = repo_root / PUBLIC_DIR
    if not os.path.lexists(public):
        print("CHECK: no frozen semantic review packet exists yet "
              f"({PUBLIC_DIR.as_posix()}/ is absent); nothing to compare. No real review-item pool was constructed.")
        return EXIT_NOTHING_TO_COMPARE
    return rebuild()


def full_check(clean_root, private_dir) -> int:
    public = REPO_ROOT / PUBLIC_DIR
    require(sorted(os.listdir(public)) == sorted(PUBLIC_FILES), f"{PUBLIC_DIR} does not contain exactly the 3 public files.")
    require(clean_root is not None and private_dir is not None,
            "--check after generation requires --clean-image-root and --private-output-dir.")
    private_dir = Path(os.path.abspath(private_dir))
    require(not is_inside(private_dir, REPO_ROOT), "--private-output-dir must lie outside the Git repository.")
    require(private_dir.is_dir(), "--private-output-dir does not exist.")
    real = gather_real_inputs(Path(clean_root))
    outputs = build_outputs(real["paired_rows"], real["normalize"], real["verification_rows"],
                            real["sample_images"], provenance_record(*committed_generator()))
    for name, data in outputs["public"].items():
        rel = PUBLIC_DIR / name
        require(lf_bytes(rel) == data, f"{rel} differs from a fresh generation.")
        if is_tracked(rel):
            require(not git("diff", "--name-only", "HEAD", "--", rel.as_posix()).strip(), f"{rel} differs from HEAD.")
    expected_private = set(outputs["private"]) | {IMAGES_DIR}
    require(set(os.listdir(private_dir)) == expected_private, "Private output directory contents differ.")
    for name, data in outputs["private"].items():
        require(sha256_bytes((private_dir / name).read_bytes()) == sha256_bytes(data), f"Private {name} hash differs.")
    image_dir = private_dir / IMAGES_DIR
    require(set(os.listdir(image_dir)) == set(outputs["images"]), "Private image set differs.")
    for name, data in outputs["images"].items():
        require(sha256_bytes((image_dir / name).read_bytes()) == sha256_bytes(data), f"Private image {name} hash differs.")
    print(f"CHECK OK: {len(PUBLIC_FILES)} public outputs are byte-identical to a fresh generation; private mapping, "
          f"private image manifest and {len(outputs['images'])} private images are hash-identical. Nothing was written.")
    return EXIT_OK


def generate(clean_root, private_dir) -> int:
    require(clean_root is not None and private_dir is not None,
            "--generate requires --clean-image-root and --private-output-dir.")
    prepare_targets(REPO_ROOT, Path(private_dir))  # refuse early, before the real pool is built
    provenance = provenance_record(*committed_generator())
    real = gather_real_inputs(Path(clean_root))
    outputs = build_outputs(real["paired_rows"], real["normalize"], real["verification_rows"],
                            real["sample_images"], provenance)
    atomic_publish(REPO_ROOT, Path(private_dir), outputs)
    manifest = json.loads(outputs["public"][MANIFEST_FILE])
    print(f"GENERATE OK: wrote {len(PUBLIC_FILES)} public files to {PUBLIC_DIR.as_posix()}/ and "
          f"{manifest['private_image_count']} private images plus 2 private files to --private-output-dir. "
          f"review_item_count = {manifest['review_item_count']}. No answer text was printed.")
    return EXIT_OK


def validate_only(clean_root) -> int:
    require(clean_root is not None, "--validate-only requires --clean-image-root.")
    real = gather_real_inputs(Path(clean_root))  # builds no review pool
    n_tests = run_synthetic_tests()
    script_state = "committed" if is_tracked(THIS_SCRIPT) else "not yet committed"
    print("VALIDATE-ONLY OK: repository root verified; protocol commit "
          f"{PROTOCOL_COMMIT[:7]} and SHA-256 {PROTOCOL_SHA256[:12]}... verified; {len(INPUT_SHA256)} pinned inputs "
          f"verified; 7B model identity and revision verified; paired-condition schema verified "
          f"({N_CONDITIONS} unique condition keys, {N_SAMPLES} samples); JPEG manifest structure verified "
          f"({N_SAMPLES} samples x 3 rows, one clean source path and hash each); clean images verified "
          f"{len(real['verification_rows'])}/{N_SAMPLES} under the supplied root; packet schema and blinding gates "
          f"verified; {n_tests} synthetic unit tests passed. Generator ({script_state}) SHA-256 of LF bytes: "
          f"{sha256_bytes(lf_bytes(THIS_SCRIPT))}. No real review pool, review-item count, permutation, mapping "
          "or answer text was constructed or printed. No file was written.")
    return EXIT_OK


# --------------------------------------------------------------------------
# Synthetic unit tests (toy data only; temporary files live in the OS temp directory and are removed)
# --------------------------------------------------------------------------

def _toy_normalize(text: str) -> str:
    import re
    import string
    text = text.lower().strip().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text)


def _toy_row(family, severity, image_id, question_id, answer, gt="red", question="What color is it?"):
    pred, ngt = _toy_normalize(answer), _toy_normalize(gt)
    return {"condition_key": f"{family}/{severity}/{image_id}/{question_id}", "family": family, "severity": severity,
            "image_id": image_id, "question_id": question_id, "question": question, "ground_truth": gt,
            "model_7b_generated_answer": answer, "model_7b_normalized_prediction": pred,
            "model_7b_normalized_ground_truth": ngt, "model_7b_is_correct": str(pred == ngt)}


def _expect_error(fn, *args) -> None:
    try:
        fn(*args)
    except PacketError:
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise PacketError")


def _toy_manifest(image_id="11", question_id="01", path="data/pilot/final_images/11.jpg", digest="a" * 64):
    return [{"image_id": image_id, "question_id": question_id, "severity": s, "source_image_path": path,
             "source_sha256": digest} for s in SEVERITIES]


def run_synthetic_tests() -> int:
    tests = []

    def test(fn):
        tests.append(fn)
        return fn

    @test
    def exact_match_correct_excluded():
        rows = [_toy_row("clean", "clean", "11", "01", "Red"), _toy_row("blur", "mild", "11", "01", "Blue")]
        items = build_review_items(rows, _toy_normalize)
        assert [i["condition_keys"] for i in items] == [["blur/mild/11/01"]]

    @test
    def exact_match_incorrect_included():
        rows = [_toy_row("blur", "mild", "11", "01", "Blue"), _toy_row("dark", "mild", "11", "01", "Green")]
        assert len(build_review_items(rows, _toy_normalize)) == 2

    @test
    def identical_raw_key_deduplicates():
        rows = [_toy_row("jpeg", "severe", "11", "01", "It is blue."), _toy_row("blur", "mild", "11", "01", "It is blue.")]
        items = build_review_items(rows, _toy_normalize)
        assert len(items) == 1 and items[0]["condition_keys"] == ["blur/mild/11/01", "jpeg/severe/11/01"]

    @test
    def raw_variants_remain_distinct():
        rows = [_toy_row("blur", "mild", "11", "01", "Blue"), _toy_row("blur", "medium", "11", "01", "blue."),
                _toy_row("blur", "severe", "11", "01", "Blue ")]
        assert len(build_review_items(rows, _toy_normalize)) == 3

    @test
    def same_answer_other_sample_distinct():
        rows = [_toy_row("blur", "mild", "11", "01", "Blue"), _toy_row("blur", "mild", "12", "02", "Blue")]
        assert len(build_review_items(rows, _toy_normalize)) == 2

    @test
    def mapped_keys_sorted_and_encoded():
        assert encode_condition_keys(["noise/mild/1/2", "blur/severe/1/2", "clean/clean/1/2"]) == \
            "blur/severe/1/2;clean/clean/1/2;noise/mild/1/2"
        _expect_error(encode_condition_keys, ["a;b"])

    @test
    def inconsistent_group_rejected():
        a = _toy_row("blur", "mild", "11", "01", "Blue")
        b = _toy_row("dark", "mild", "11", "01", "Blue", question="Which color?")
        _expect_error(build_review_items, [a, b], _toy_normalize)

    @test
    def exact_match_flag_must_follow_frozen_rule():
        row = _toy_row("blur", "mild", "11", "01", "Red.")
        row["model_7b_is_correct"] = "False"
        _expect_error(build_review_items, [row], _toy_normalize)

    @test
    def canonical_string_sort():
        rows = [_toy_row("blur", "mild", "713470", "1", "b"), _toy_row("blur", "mild", "2410522", "1", "b"),
                _toy_row("blur", "medium", "2410522", "1", "B"), _toy_row("blur", "severe", "2410522", "1", "a")]
        items = build_review_items(rows, _toy_normalize)
        assert [(i["image_id"], i["generated_answer"]) for i in items] == \
            [("2410522", "B"), ("2410522", "a"), ("2410522", "b"), ("713470", "b")]

    @test
    def pcg64_permutation_reproducible():
        assert permute(6, 7) == [5, 2, 0, 4, 1, 3]  # synthetic seed; never the frozen seed
        assert permute(6, 7) == permute(6, 7)
        assert permute(6, 7) == np.random.Generator(np.random.PCG64(7)).permutation(6).tolist()
        assert SEED == 20261004
        _expect_error(permute, 0, 7)

    @test
    def opaque_id_assignment():
        assert review_id(0) == "SR001" and review_id(41) == "SR042" and review_id(998) == "SR999"
        _expect_error(review_id, 999)
        items = [{"k": c} for c in "abcdef"]
        assigned = assign_ids(items, [5, 2, 0, 4, 1, 3])
        assert [(rid, it["k"]) for rid, it in assigned] == \
            [("SR001", "f"), ("SR002", "c"), ("SR003", "a"), ("SR004", "e"), ("SR005", "b"), ("SR006", "d")]

    @test
    def permitted_packet_schema():
        check_packet_header(PACKET_FIELDS)

    @test
    def forbidden_packet_fields_rejected():
        for bad in (PACKET_FIELDS + ("family",), PACKET_FIELDS[:-1], ("review_item_id", "image_file", "question",
                    "ground_truth", "generated_answer_token_count"), ("review_item_id", "image_id", "question",
                    "ground_truth", "generated_answer")):
            _expect_error(check_packet_header, bad)
        for fragment in ("correct", "exact", "severity", "nll", "condition", "question_id", "score"):
            _expect_error(check_packet_header, ("review_item_id", "image_file", "question", "ground_truth", f"x_{fragment}"))

    @test
    def packet_rows_never_expose_condition_keys():
        row = {"review_item_id": "SR001", "image_file": "SR001.jpg", "question": "q", "ground_truth": "g",
               "generated_answer": "see blur/mild/11/01"}
        _expect_error(check_packet_rows, [row], ["blur/mild/11/01"])
        row["generated_answer"] = "fine"
        check_packet_rows([row], ["blur/mild/11/01"])
        row["image_file"] = "11.jpg"
        _expect_error(check_packet_rows, [row], [])

    @test
    def manifest_three_rows_consistent():
        out = validate_manifest_rows(_toy_manifest())
        assert out == {("11", "01"): ("data/pilot/final_images/11.jpg", "a" * 64)}
        _expect_error(validate_manifest_rows, _toy_manifest()[:2])
        dup = _toy_manifest()
        dup[2]["severity"] = "mild"
        _expect_error(validate_manifest_rows, dup)

    @test
    def manifest_conflicting_source_path_rejected():
        rows = _toy_manifest()
        rows[1]["source_image_path"] = "data/pilot/final_images/other.jpg"
        _expect_error(validate_manifest_rows, rows)

    @test
    def manifest_conflicting_source_hash_rejected():
        rows = _toy_manifest()
        rows[2]["source_sha256"] = "b" * 64
        _expect_error(validate_manifest_rows, rows)

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        @test
        def clean_image_resolves_and_verifies():
            root = tmp / "ok"
            (root / "sub").mkdir(parents=True)
            data = b"\xff\xd8synthetic-jpeg-bytes"
            (root / "sub" / "11.jpg").write_bytes(data)
            rows, images = verify_clean_images(root, {("11", "01"): ("data/pilot/final_images/11.jpg", sha256_bytes(data))})
            assert rows[0]["resolved_relative_path"] == "sub/11.jpg" and images[("11", "01")] == data
            assert rows[0]["actual_sha256"] == rows[0]["expected_sha256"] and rows[0]["byte_size"] == len(data)

        @test
        def zero_candidates_rejected():
            root = tmp / "empty"
            root.mkdir()
            _expect_error(verify_clean_images, root, {("11", "01"): ("x/11.jpg", "a" * 64)})

        @test
        def multiple_candidates_rejected():
            root = tmp / "dup"
            (root / "a").mkdir(parents=True)
            (root / "b").mkdir()
            (root / "a" / "11.jpg").write_bytes(b"one")
            (root / "b" / "11.JPG").write_bytes(b"one")  # case variant also counts
            _expect_error(verify_clean_images, root, {("11", "01"): ("x/11.jpg", sha256_bytes(b"one"))})

        @test
        def hash_mismatch_rejected():
            root = tmp / "bad"
            root.mkdir()
            (root / "11.jpg").write_bytes(b"tampered")
            _expect_error(verify_clean_images, root, {("11", "01"): ("x/11.jpg", sha256_bytes(b"original"))})

        @test
        def raw_byte_copy_preserves_sha():
            data = bytes(range(256)) * 3
            target = tmp / "copy"
            write_tree(target, {"images/SR001.jpg": data})
            assert sha256_bytes((target / "images" / "SR001.jpg").read_bytes()) == sha256_bytes(data)
            try:
                write_tree(target, {"x": b""})
            except FileExistsError:
                pass
            else:
                raise AssertionError("write_tree overwrote an existing directory")

        @test
        def private_path_inside_repo_rejected():
            repo = tmp / "repo"
            repo.mkdir()
            _expect_error(prepare_targets, repo, repo / "private")
            _expect_error(prepare_targets, repo, repo / "a" / "b")
            assert not is_inside(tmp / "outside", repo) and is_inside(repo / "x", repo)

        @test
        def public_or_private_overwrite_rejected():
            repo = tmp / "repo2"
            (repo / PUBLIC_DIR).mkdir(parents=True)
            _expect_error(prepare_targets, repo, tmp / "fresh_private")
            repo3 = tmp / "repo3"
            repo3.mkdir()
            existing = tmp / "existing_private"
            existing.mkdir()
            _expect_error(prepare_targets, repo3, existing)
            prepare_targets(repo3, tmp / "fresh_private")  # both absent: accepted, nothing created
            assert not (tmp / "fresh_private").exists() and not (repo3 / PUBLIC_DIR).exists()

        @test
        def pre_generation_check_builds_nothing():
            repo = tmp / "repo4"
            repo.mkdir()

            def must_not_run():
                raise AssertionError("real pool constructed before the preflight")
            silent = io.StringIO()
            stdout, sys.stdout = sys.stdout, silent
            try:
                code = run_check(repo, must_not_run)
            finally:
                sys.stdout = stdout
            assert code == EXIT_NOTHING_TO_COMPARE and "No real review-item pool" in silent.getvalue()

        @test
        def deterministic_csv_bytes():
            rows = [{"a": "x,y", "b": 'say "hi"'}, {"a": "plain", "b": "3"}]
            first, second = csv_bytes(("a", "b"), rows), csv_bytes(("a", "b"), rows)
            assert first == second == b'a,b\n"x,y","say ""hi"""\nplain,3\n'
            assert b"\r" not in first
            _expect_error(csv_bytes, ("a",), [{"a": "line\nbreak"}])

        @test
        def deterministic_json_bytes():
            a = json_bytes({"b": 1, "a": {"y": [2, 1], "x": "é"}})
            b = json_bytes({"a": {"x": "é", "y": [2, 1]}, "b": 1})
            assert a == b and a.endswith(b"\n") and b"\r" not in a and a.decode("ascii")

        @test
        def end_to_end_synthetic_packet():
            rows = [_toy_row("clean", "clean", "11", "01", "Red"), _toy_row("blur", "mild", "11", "01", "Red, maybe."),
                    _toy_row("dark", "mild", "11", "01", "Red, maybe."), _toy_row("blur", "severe", "12", "02", "Two",
                    gt="3", question="How many?")]
            images = {("11", "01"): b"img-11", ("12", "02"): b"img-12"}
            verification = [{"image_id": s[0], "question_id": s[1], "canonical_source_image_path": f"p/{s[0]}.jpg",
                             "resolved_relative_path": f"{s[0]}.jpg", "expected_sha256": sha256_bytes(d),
                             "actual_sha256": sha256_bytes(d), "byte_size": len(d)} for s, d in sorted(images.items())]
            prov = provenance_record("0" * 40, "f" * 64)
            prov["random_seed"] = 7  # synthetic seed
            out1 = build_outputs(rows, _toy_normalize, verification, images, prov)
            out2 = build_outputs(list(reversed(rows)), _toy_normalize, verification, images, prov)
            assert out1 == out2  # input order never changes any byte
            packet = parse_csv(out1["public"][PACKET_FILE])
            assert tuple(packet[0].keys()) == PACKET_FIELDS and len(packet) == 2
            assert b"blur" not in out1["public"][PACKET_FILE] and b"clean/" not in out1["public"][PACKET_FILE]
            manifest = json.loads(out1["public"][MANIFEST_FILE])
            assert manifest["review_item_count"] == 2 and manifest["private_image_count"] == 2
            assert manifest["human_review_condition_count"] == 3
            assert manifest["review_packet_sha256"] == sha256_bytes(out1["public"][PACKET_FILE])
            assert manifest["private_mapping_sha256"] == sha256_bytes(out1["private"][MAPPING_FILE])
            mapping = parse_csv(out1["private"][MAPPING_FILE])
            assert {m["mapped_condition_keys"] for m in mapping} == {"blur/mild/11/01;dark/mild/11/01", "blur/severe/12/02"}
            for m, p in zip(mapping, packet):
                assert m["review_item_id"] == p["review_item_id"]
                assert out1["images"][p["image_file"]] == images[(m["image_id"], m["question_id"])]
            for r in parse_csv(out1["private"][IMAGE_MANIFEST_FILE]):
                assert r["source_sha256"] == r["copied_file_sha256"] == sha256_bytes(out1["images"][r["image_file"]])

        for fn in tests:
            try:
                fn()
            except AssertionError as exc:
                raise PacketError(f"Synthetic unit test {fn.__name__} failed: {exc}") from None
    return len(tests)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--clean-image-root", default=None)
    parser.add_argument("--private-output-dir", default=None)
    args = parser.parse_args()
    try:
        if args.validate_only:
            return validate_only(args.clean_image_root)
        if args.generate:
            return generate(args.clean_image_root, args.private_output_dir)
        return run_check(REPO_ROOT, lambda: full_check(args.clean_image_root, args.private_output_dir))
    except PacketError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
