"""Structural validator for one independent 7B semantic-rater file (Checkpoint 18C0).

Rules come from the protocol frozen in commit 332e69c:
    docs/research_freeze/7B_SEMANTIC_CORRECTNESS_SENSITIVITY_PROTOCOL.md   (sections 7, 9, 11)
and its operational restatement docs/research_freeze/7B_SEMANTIC_RATER_INSTRUCTIONS.md.

Modes (run from the repository root):
    --rater-file PATH   validate one completed independent-rater CSV (inside or outside the repository).
                        On success prints only "VALID RATER FILE", the row count and the file SHA-256.
    --check-template    verify the blank response template byte-for-byte against its frozen form.
    --self-test         run the synthetic unit tests (synthetic label files only).

Every mode first verifies the frozen protocol and review packet. From the packet only the header and
the review_item_id column are read; question, ground truth and generated answer are never read.
The validator never counts, summarizes or prints labels, reason codes or flags, never compares
raters, never calculates agreement and never modifies the file it validates.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Pins
# --------------------------------------------------------------------------

PROTOCOL_PATH = Path("docs/research_freeze/7B_SEMANTIC_CORRECTNESS_SENSITIVITY_PROTOCOL.md")
PROTOCOL_COMMIT = "332e69cf790c3dd918831787df3eed483c73dad5"
PROTOCOL_SHA256 = "cf39d141df0e777d09003b7530ad11fd873644a6c544582b92e241dab35a917f"
PACKET_PATH = Path("results/7b_semantic_sensitivity/review_packet/review_packet.csv")
PACKET_COMMIT = "3fe93a7575ca70088ebeb40c0aa9c6cb836c9500"
PACKET_SHA256 = "e2c47b51cc14dd7f369dea74efd38b29ab773f75e3d2593498cfade12dffd5f3"
PACKET_FIELDS = ("review_item_id", "image_file", "question", "ground_truth", "generated_answer")
TEMPLATE_PATH = Path("results/7b_semantic_sensitivity/rater_setup/rater_response_template.csv")
TEMPLATE_SHA256 = "3b5876f7e2c60740f8cc0010ec80d086ba992fc2a93f964f960adcfaadeec229"

N_ITEMS = 33
EXPECTED_IDS = tuple(f"SR{i:03d}" for i in range(1, N_ITEMS + 1))
RATER_FIELDS = ("review_item_id", "semantic_label", "reason_code", "gt_concern",
                "recognized_from_prior_documents", "note")

# Protocol section 9: independent-rater reason codes by label.
REASON_CODES = {
    "CORRECT": ("SEMANTIC_EQUIVALENT", "FORMAT_EXPANSION", "SYNONYM", "GRAMMATICAL_VARIANT",
                "ACCEPTABLE_GRANULARITY"),
    "INCORRECT": ("WRONG_ENTITY_OR_ATTRIBUTE", "WRONG_RELATION", "WRONG_COUNT", "WRONG_POLARITY",
                  "UNACCEPTABLE_GRANULARITY", "CONTRADICTORY_EXTRA_CONTENT", "NO_COMMITTED_ANSWER",
                  "OTHER_INCORRECT"),
    "AMBIGUOUS": ("AMBIGUOUS_GRANULARITY", "AMBIGUOUS_GROUND_TRUTH", "GENUINELY_AMBIGUOUS"),
}
CONSENSUS_ONLY_CODE = "UNRESOLVED_RATER_DISAGREEMENT"  # protocol sections 9 and 11: never in a rater file
NOTE_REQUIRED = ("OTHER_INCORRECT", "GENUINELY_AMBIGUOUS")
BOOLEANS = ("True", "False")
BOM = b"\xef\xbb\xbf"

EXIT_OK, EXIT_INVALID = 0, 1


class RaterFileError(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RaterFileError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Frozen protocol and packet gates (never read packet semantic content)
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, cwd=REPO_ROOT)
    require(proc.returncode == 0, f"git {' '.join(args)} failed.")
    return proc.stdout.decode("utf-8")


def git_bytes(*args: str) -> bytes:
    proc = subprocess.run(["git", *args], capture_output=True, cwd=REPO_ROOT)
    require(proc.returncode == 0, f"git {' '.join(args)} failed.")
    return proc.stdout


def verify_frozen_inputs() -> None:
    for commit in (PROTOCOL_COMMIT, PACKET_COMMIT):
        git("cat-file", "-e", f"{commit}^{{commit}}")
        git("merge-base", "--is-ancestor", commit, "HEAD")
    protocol = git_bytes("show", f"HEAD:{PROTOCOL_PATH.as_posix()}")
    require(sha256_bytes(protocol) == PROTOCOL_SHA256, "Protocol SHA-256 at HEAD differs from the frozen value.")
    require(git_bytes("show", f"{PROTOCOL_COMMIT}:{PROTOCOL_PATH.as_posix()}") == protocol,
            "Protocol at HEAD differs from its frozen commit.")
    packet = git_bytes("show", f"{PACKET_COMMIT}:{PACKET_PATH.as_posix()}")
    require(sha256_bytes(packet) == PACKET_SHA256, "Frozen review packet SHA-256 differs from the pinned value.")
    require(git_bytes("show", f"HEAD:{PACKET_PATH.as_posix()}") == packet, "Review packet at HEAD differs from its frozen commit.")
    working = (REPO_ROOT / PACKET_PATH).read_bytes().replace(b"\r\n", b"\n")
    require(working == packet, "Working-tree review packet differs from the frozen packet.")
    reader = csv.reader(io.StringIO(packet.decode("utf-8"), newline=""))
    require(tuple(next(reader)) == PACKET_FIELDS, "Review-packet header differs from the frozen header.")
    ids = tuple(row[0] for row in reader)  # only the review_item_id column is read
    require(ids == EXPECTED_IDS, "Review-packet IDs are not exactly SR001-SR033 in order.")


# --------------------------------------------------------------------------
# Template
# --------------------------------------------------------------------------

def expected_template_bytes() -> bytes:
    lines = [",".join(RATER_FIELDS)] + [f"{rid},,,,," for rid in EXPECTED_IDS]
    return ("\n".join(lines) + "\n").encode("ascii")


def check_template_bytes(data: bytes) -> None:
    rows = parse_rows(data)
    require(tuple(rows[0]) == RATER_FIELDS, "Template header differs.")
    body = rows[1:]
    require(len(body) == N_ITEMS, "Template does not have 33 data rows.")
    require(tuple(r[0] for r in body) == EXPECTED_IDS, "Template IDs are not SR001-SR033 in order.")
    require(all(len(r) == len(RATER_FIELDS) and all(v == "" for v in r[1:]) for r in body),
            "Template contains a non-empty response cell.")
    require(data == expected_template_bytes(), "Template bytes differ from the frozen template.")
    require(sha256_bytes(data) == TEMPLATE_SHA256, "Template SHA-256 differs from the pinned value.")


# --------------------------------------------------------------------------
# Completed rater file
# --------------------------------------------------------------------------

def parse_rows(data: bytes) -> list:
    require(not data.startswith(BOM), "File starts with a UTF-8 byte-order mark; save as UTF-8 without BOM.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise RaterFileError("File is not valid UTF-8.") from None
    require("\r" not in text, "File contains a carriage return (CRLF line endings or a CR inside a note); use LF only.")
    require(text.endswith("\n"), "File does not end with a line break.")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    require(len(rows) >= 1, "File is empty.")
    return rows


def validate_rater_bytes(data: bytes) -> int:
    """Raises RaterFileError (naming row IDs and fields only, never values); returns the row count."""
    rows = parse_rows(data)
    require(tuple(rows[0]) == RATER_FIELDS, "Header must be exactly: " + ",".join(RATER_FIELDS) + ".")
    body = rows[1:]
    for index, row in enumerate(body, start=1):
        require(len(row) == len(RATER_FIELDS), f"Data row {index} has {len(row)} fields; exactly 6 are required.")
    ids = [row[0] for row in body]
    unknown = [i for i in ids if i not in EXPECTED_IDS]
    require(not unknown, f"Unknown review_item_id value(s) in data row(s) {[ids.index(u) + 1 for u in unknown]}.")
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    require(not duplicates, f"Duplicate review_item_id: {duplicates}.")
    missing = [i for i in EXPECTED_IDS if i not in ids]
    require(not missing, f"Missing review_item_id: {missing}.")
    require(len(body) == N_ITEMS, f"Expected exactly {N_ITEMS} data rows.")
    require(tuple(ids) == EXPECTED_IDS, "Rows are not in the frozen order SR001-SR033.")
    for rid, label, code, gt_concern, recognized, note in body:
        require(label != "", f"{rid}: semantic_label is blank.")
        require(label in REASON_CODES, f"{rid}: semantic_label is not CORRECT, INCORRECT or AMBIGUOUS.")
        require(code != "", f"{rid}: reason_code is blank.")
        require(code != CONSENSUS_ONLY_CODE, f"{rid}: {CONSENSUS_ONLY_CODE} is consensus-only and invalid in a rater file.")
        require(code in REASON_CODES[label], f"{rid}: reason_code is not an allowed code for the chosen semantic_label.")
        require(gt_concern != "", f"{rid}: gt_concern is blank.")
        require(gt_concern in BOOLEANS, f"{rid}: gt_concern must be exactly True or False.")
        require(recognized != "", f"{rid}: recognized_from_prior_documents is blank.")
        require(recognized in BOOLEANS, f"{rid}: recognized_from_prior_documents must be exactly True or False.")
        require("\n" not in note and "\r" not in note, f"{rid}: note contains a line break.")
        if code in NOTE_REQUIRED:
            require(note.strip() != "", f"{rid}: a note is required for this reason_code.")
    return len(body)


def report_valid(data: bytes) -> None:
    rows = validate_rater_bytes(data)
    print("VALID RATER FILE")
    print(f"rows = {rows}")
    print(f"SHA-256 = {sha256_bytes(data)}")


# --------------------------------------------------------------------------
# Synthetic unit tests (synthetic label files only)
# --------------------------------------------------------------------------

def _synthetic_rows() -> list:
    combos = [("CORRECT", "FORMAT_EXPANSION", ""), ("INCORRECT", "WRONG_COUNT", ""),
              ("AMBIGUOUS", "AMBIGUOUS_GRANULARITY", "synthetic note"), ("CORRECT", "SYNONYM", ""),
              ("INCORRECT", "OTHER_INCORRECT", "synthetic reason, with comma"),
              ("AMBIGUOUS", "GENUINELY_AMBIGUOUS", 'synthetic "quoted" note')]
    rows = []
    for i, rid in enumerate(EXPECTED_IDS):
        label, code, note = combos[i % len(combos)]
        rows.append([rid, label, code, BOOLEANS[i % 2], BOOLEANS[(i // 2) % 2], note])
    return rows


def _to_bytes(rows, header=RATER_FIELDS) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _rejects(data: bytes) -> bool:
    try:
        validate_rater_bytes(data)
    except RaterFileError:
        return True
    return False


def _with(rows, index, field, value) -> list:
    out = [list(r) for r in rows]
    out[index][RATER_FIELDS.index(field)] = value
    return out


def run_synthetic_tests() -> int:
    base = _synthetic_rows()
    valid = _to_bytes(base)
    tests = []

    def test(fn):
        tests.append(fn)
        return fn

    @test
    def valid_file_passes():
        assert validate_rater_bytes(valid) == N_ITEMS

    @test
    def missing_row_rejected():
        assert _rejects(_to_bytes(base[:-1]))

    @test
    def duplicate_id_rejected():
        assert _rejects(_to_bytes(_with(base, 1, "review_item_id", "SR001")))

    @test
    def wrong_order_rejected():
        swapped = [list(r) for r in base]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        assert _rejects(_to_bytes(swapped))

    @test
    def unknown_id_rejected():
        assert _rejects(_to_bytes(_with(base, 32, "review_item_id", "SR034")))
        assert _rejects(_to_bytes(base + [["SR034", "CORRECT", "SYNONYM", "True", "False", ""]]))

    @test
    def blank_label_rejected():
        assert _rejects(_to_bytes(_with(base, 0, "semantic_label", "")))

    @test
    def invalid_label_rejected():
        for bad in ("correct", "PARTIAL", "CORRECT "):
            assert _rejects(_to_bytes(_with(base, 0, "semantic_label", bad)))

    @test
    def valid_correct_codes_accepted():
        for code in REASON_CODES["CORRECT"]:
            rows = _with(_with(base, 0, "semantic_label", "CORRECT"), 0, "reason_code", code)
            assert validate_rater_bytes(_to_bytes(rows)) == N_ITEMS

    @test
    def correct_with_incorrect_code_rejected():
        rows = _with(_with(base, 0, "semantic_label", "CORRECT"), 0, "reason_code", "WRONG_COUNT")
        assert _rejects(_to_bytes(rows))
        rows = _with(_with(base, 0, "semantic_label", "INCORRECT"), 0, "reason_code", "AMBIGUOUS_GRANULARITY")
        assert _rejects(_to_bytes(rows))

    @test
    def valid_incorrect_codes_accepted():
        for code in REASON_CODES["INCORRECT"]:
            rows = _with(_with(_with(base, 0, "semantic_label", "INCORRECT"), 0, "reason_code", code), 0, "note", "n")
            assert validate_rater_bytes(_to_bytes(rows)) == N_ITEMS

    @test
    def valid_ambiguous_codes_accepted():
        for code in REASON_CODES["AMBIGUOUS"]:
            rows = _with(_with(_with(base, 0, "semantic_label", "AMBIGUOUS"), 0, "reason_code", code), 0, "note", "n")
            assert validate_rater_bytes(_to_bytes(rows)) == N_ITEMS

    @test
    def consensus_only_code_rejected():
        rows = _with(_with(base, 0, "semantic_label", "AMBIGUOUS"), 0, "reason_code", CONSENSUS_ONLY_CODE)
        assert _rejects(_to_bytes(rows))
        assert all(CONSENSUS_ONLY_CODE not in codes for codes in REASON_CODES.values())

    @test
    def invalid_boolean_rejected():
        for field in ("gt_concern", "recognized_from_prior_documents"):
            for bad in ("true", "TRUE", "1", "yes", "False "):
                assert _rejects(_to_bytes(_with(base, 3, field, bad)))

    @test
    def blank_gt_concern_rejected():
        assert _rejects(_to_bytes(_with(base, 0, "gt_concern", "")))

    @test
    def blank_recognized_rejected():
        assert _rejects(_to_bytes(_with(base, 0, "recognized_from_prior_documents", "")))

    @test
    def other_incorrect_without_note_rejected():
        assert base[4][2] == "OTHER_INCORRECT"
        assert _rejects(_to_bytes(_with(base, 4, "note", "")))
        assert _rejects(_to_bytes(_with(base, 4, "note", "   ")))

    @test
    def other_incorrect_with_note_accepted():
        assert validate_rater_bytes(_to_bytes(_with(base, 4, "note", "x"))) == N_ITEMS

    @test
    def genuinely_ambiguous_without_note_rejected():
        assert base[5][2] == "GENUINELY_AMBIGUOUS"
        assert _rejects(_to_bytes(_with(base, 5, "note", "")))

    @test
    def genuinely_ambiguous_with_note_accepted():
        assert validate_rater_bytes(_to_bytes(_with(base, 5, "note", "y"))) == N_ITEMS

    @test
    def line_break_in_note_rejected():
        assert _rejects(_to_bytes(_with(base, 0, "note", "two\nlines")))
        assert _rejects(_to_bytes(_with(base, 0, "note", "two\rlines")))

    @test
    def extra_or_missing_column_rejected():
        assert _rejects(_to_bytes([r + ["x"] for r in base], RATER_FIELDS + ("extra",)))
        assert _rejects(_to_bytes([r[:-1] for r in base], RATER_FIELDS[:-1]))
        assert _rejects(_to_bytes([r + ["x"] for r in base]))

    @test
    def encoding_and_line_endings_enforced():
        assert _rejects(BOM + valid)
        assert _rejects(valid.replace(b"\n", b"\r\n"))
        assert _rejects(valid[:-1])
        assert _rejects(b"\xff\xfe" + valid)

    @test
    def blank_template_fails_completed_validation_and_passes_template_check():
        template = expected_template_bytes()
        assert _rejects(template)
        check_template_bytes(template)
        try:
            check_template_bytes(_to_bytes(base))
        except RaterFileError:
            pass
        else:
            raise AssertionError("a completed file passed the template check")

    with tempfile.TemporaryDirectory() as tmp_name:
        path = Path(tmp_name) / "synthetic_rater.csv"
        path.write_bytes(valid)

        @test
        def deterministic_sha_and_file_unchanged():
            outputs = []
            for _ in range(2):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    report_valid(path.read_bytes())
                outputs.append(buffer.getvalue())
            assert outputs[0] == outputs[1]
            assert f"SHA-256 = {sha256_bytes(valid)}" in outputs[0]
            assert path.read_bytes() == valid

        @test
        def output_has_no_label_summary():
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                report_valid(path.read_bytes())
            lines = buffer.getvalue().splitlines()
            assert lines == ["VALID RATER FILE", f"rows = {N_ITEMS}", f"SHA-256 = {sha256_bytes(valid)}"]
            text = buffer.getvalue()
            for word in list(REASON_CODES) + [c for cs in REASON_CODES.values() for c in cs] + list(BOOLEANS):
                assert word not in text

        for fn in tests:
            try:
                fn()
            except AssertionError as exc:
                raise RaterFileError(f"Synthetic test {fn.__name__} failed: {exc}") from None
    return len(tests)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rater-file", type=Path)
    mode.add_argument("--check-template", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        verify_frozen_inputs()
        if args.self_test:
            print(f"SELF-TEST OK: {run_synthetic_tests()} synthetic tests passed (synthetic label files only).")
        elif args.check_template:
            check_template_bytes((REPO_ROOT / TEMPLATE_PATH).read_bytes())
            print(f"TEMPLATE OK: {TEMPLATE_PATH.as_posix()} has the exact header, {N_ITEMS} rows SR001-SR{N_ITEMS:03d} "
                  f"and no response values; SHA-256 = {TEMPLATE_SHA256}")
        else:
            require(args.rater_file.is_file(), "Rater file not found.")
            report_valid(args.rater_file.read_bytes())
    except RaterFileError as exc:
        print(f"INVALID RATER FILE: {exc}" if args.rater_file else f"FAILED: {exc}", file=sys.stderr)
        return EXIT_INVALID
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
