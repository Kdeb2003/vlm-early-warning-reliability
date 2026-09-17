import csv
from pathlib import Path
from html import escape

BATCH1_REVIEW = Path("data/pilot/gqa_candidate_review_batch1.csv")
BATCH2_REVIEW = Path("data/pilot/gqa_candidate_review_batch2.csv")

OUTPUT_FILE = Path("data/pilot/gqa_final_selection.html")


# --------------------------------------------------
# Read KEEP samples from both batches
# --------------------------------------------------

accepted = []

with BATCH1_REVIEW.open(newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["decision"].strip().lower() == "keep":
            row["batch"] = "batch1"
            row["image_folder"] = "candidate_images"
            accepted.append(row)


with BATCH2_REVIEW.open(newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["decision"].strip().lower() == "keep":
            row["batch"] = "batch2"
            row["image_folder"] = "candidate_images_batch2"
            accepted.append(row)


print(f"Accepted samples found: {len(accepted)}")


# --------------------------------------------------
# Build HTML
# --------------------------------------------------

html_parts = [
    """
<!DOCTYPE html>
<html>
<head>

<meta charset="UTF-8">

<title>GQA Final Pilot Selection</title>

<style>

body {
    font-family: Arial, sans-serif;
    max-width: 900px;
    margin: 40px auto;
    padding: 20px;
}

.candidate {
    border-bottom: 2px solid #ccc;
    padding: 30px 0;
}

img {
    max-width: 600px;
    max-height: 450px;
}

.info {
    margin-top: 15px;
    line-height: 1.7;
}

.selection {
    background: #f3f3f3;
    padding: 15px;
    margin-top: 15px;
}

label {
    margin-right: 25px;
    cursor: pointer;
}

#status-box {
    position: sticky;
    bottom: 0;
    background: white;
    border-top: 2px solid #333;
    padding: 15px;
    margin-top: 30px;
}

#counter {
    font-size: 18px;
    font-weight: bold;
    margin-right: 25px;
}

button {
    font-size: 16px;
    padding: 10px 18px;
    cursor: pointer;
}

</style>

</head>

<body>

<h1>GQA Final Pilot Selection</h1>

<p>
These samples already passed manual quality screening.
Now select exactly <strong>20</strong> for the final pilot.
</p>

<p>
Try to prefer clear samples while maintaining reasonable
question-type diversity.
</p>
"""
]


# --------------------------------------------------
# Candidate blocks
# --------------------------------------------------

for number, row in enumerate(accepted, start=1):

    image_id = row["image_id"]
    image_folder = row["image_folder"]

    html_parts.append(
        f"""
<div class="candidate"
     data-number="{number}"
     data-image-id="{escape(image_id)}"
     data-question-id="{escape(row["question_id"])}"
     data-question="{escape(row["question"])}"
     data-ground-truth="{escape(row["ground_truth"])}"
     data-question-type="{escape(row["question_type"])}"
     data-batch="{escape(row["batch"])}">

<h2>Accepted Candidate {number}</h2>

<img
    src="{image_folder}/{escape(image_id)}.jpg"
    alt="GQA image {escape(image_id)}"
>

<div class="info">

<strong>Batch:</strong>
{escape(row["batch"])}
<br>

<strong>Image ID:</strong>
{escape(image_id)}
<br>

<strong>Question ID:</strong>
{escape(row["question_id"])}
<br>

<strong>Question:</strong>
{escape(row["question"])}
<br>

<strong>Ground Truth:</strong>
{escape(row["ground_truth"])}
<br>

<strong>Question Type:</strong>
{escape(row["question_type"])}

</div>


<div class="selection">

<strong>Final pilot:</strong>

<label>
<input
    type="radio"
    name="final_{number}"
    value="final"
>
FINAL
</label>

<label>
<input
    type="radio"
    name="final_{number}"
    value="not_final"
>
NOT FINAL
</label>

</div>

</div>
"""
    )


# --------------------------------------------------
# JavaScript
# --------------------------------------------------

html_parts.append(
    """

<div id="status-box">

<span id="counter">
Final selected: 0 / 20
</span>

<button onclick="exportFinalSelection()">
Export Final Selection
</button>

<span id="save-status">
Auto-save enabled
</span>

</div>


<script>

const STORAGE_KEY = "gqa_final_selection_v1";


function updateCounter() {

    const selected = document.querySelectorAll(
        'input[value="final"]:checked'
    ).length;

    const counter = document.getElementById("counter");

    counter.textContent =
        `Final selected: ${selected} / 20`;

    if (selected === 20) {
        counter.style.color = "green";
    } else if (selected > 20) {
        counter.style.color = "red";
    } else {
        counter.style.color = "black";
    }
}


function collectSelections() {

    const selections = {};

    document.querySelectorAll(".candidate").forEach(candidate => {

        const number = candidate.dataset.number;

        const selection =
            candidate.querySelector(
                `input[name="final_${number}"]:checked`
            )?.value || "";

        selections[number] = selection;

    });

    return selections;
}


function saveSelections() {

    localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(collectSelections())
    );

    document.getElementById("save-status").textContent =
        "Saved automatically ✓";

    updateCounter();
}


function loadSelections() {

    const stored = localStorage.getItem(STORAGE_KEY);

    if (!stored) {
        updateCounter();
        return;
    }

    const selections = JSON.parse(stored);

    Object.entries(selections).forEach(
        ([number, selection]) => {

            if (!selection) {
                return;
            }

            const element =
                document.querySelector(
                    `input[name="final_${number}"][value="${selection}"]`
                );

            if (element) {
                element.checked = true;
            }

        }
    );

    document.getElementById("save-status").textContent =
        "Previous selections restored ✓";

    updateCounter();
}


function csvEscape(value) {

    const text = String(value ?? "");

    return '"' + text.replaceAll('"', '""') + '"';
}


function exportFinalSelection() {

    saveSelections();

    const finalCandidates =
        [...document.querySelectorAll(".candidate")]
        .filter(candidate => {

            const number = candidate.dataset.number;

            return candidate.querySelector(
                `input[name="final_${number}"][value="final"]`
            )?.checked;

        });


    if (finalCandidates.length !== 20) {

        alert(
            `Please select exactly 20 FINAL samples. ` +
            `Currently selected: ${finalCandidates.length}`
        );

        return;
    }


    const rows = [];

    rows.push([
        "image_id",
        "question_id",
        "question",
        "ground_truth",
        "question_type",
        "split",
        "source",
        "pilot_safe",
        "status"
    ]);


    finalCandidates.forEach(candidate => {

        rows.push([
            candidate.dataset.imageId,
            candidate.dataset.questionId,
            candidate.dataset.question,
            candidate.dataset.groundTruth,
            candidate.dataset.questionType,
            "val",
            "lmms-lab-encoder/GQA",
            "yes",
            "final"
        ]);

    });


    const csv =
        rows
        .map(row =>
            row.map(csvEscape).join(",")
        )
        .join("\\n");


    const blob = new Blob(
        [csv],
        {type: "text/csv;charset=utf-8;"}
    );


    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "gqa_pilot_manifest.csv";

    document.body.appendChild(link);

    link.click();

    document.body.removeChild(link);

    URL.revokeObjectURL(url);

    document.getElementById("save-status").textContent =
        "Final manifest exported ✓";
}


document.addEventListener(
    "change",
    saveSelections
);


window.addEventListener(
    "DOMContentLoaded",
    loadSelections
);

</script>


</body>
</html>
"""
)


# --------------------------------------------------
# Write HTML
# --------------------------------------------------

OUTPUT_FILE.write_text(
    "".join(html_parts),
    encoding="utf-8"
)

print(f"Final selection page created: {OUTPUT_FILE}")
print(f"Accepted candidates included: {len(accepted)}")