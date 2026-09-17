import csv
from pathlib import Path
from html import escape
import json

CSV_FILE = Path("data/pilot/gqa_candidate_pool_batch2.csv")
OUTPUT_FILE = Path("data/pilot/gqa_candidate_review_batch2.html")

# Read candidate CSV
with CSV_FILE.open(newline="", encoding="utf-8") as file:
    candidates = list(csv.DictReader(file))

html_parts = [
    """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>GQA Candidate Review</title>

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

        .review {
            background: #f3f3f3;
            padding: 15px;
            margin-top: 15px;
            line-height: 1.8;
        }

        label {
            margin-right: 20px;
            cursor: pointer;
        }

        textarea {
            margin-top: 8px;
            width: 90%;
            max-width: 650px;
        }

        #save-section {
            position: sticky;
            bottom: 0;
            background: white;
            border-top: 2px solid #333;
            padding: 15px;
            margin-top: 30px;
        }

        button {
            font-size: 16px;
            padding: 10px 18px;
            cursor: pointer;
        }

        #save-status {
            margin-left: 15px;
            font-weight: bold;
        }
    </style>
</head>

<body>

<h1>GQA Pilot Candidate Review</h1>

<p>Total candidates: 40</p>

<p>
For each candidate check:
<br>
1. Is the ground-truth answer clear and objective?
<br>
2. Is the sample safe for blur, noise, JPEG compression and downsampling?
</p>

<p>
Your choices are automatically saved in this browser.
When finished, use <strong>Export Reviews to CSV</strong>.
</p>
"""
]

# Candidate blocks
for number, row in enumerate(candidates, start=1):

    image_id = row["image_id"]

    html_parts.append(
        f"""
        <div class="candidate"
             data-number="{number}"
             data-image-id="{escape(image_id)}"
             data-question-id="{escape(row["question_id"])}"
             data-question="{escape(row["question"])}"
             data-ground-truth="{escape(row["ground_truth"])}"
             data-question-type="{escape(row["question_type"])}">

            <h2>Candidate {number}</h2>

            <img
                src="candidate_images_batch2/{escape(image_id)}.jpg"
                alt="Candidate image {escape(image_id)}"
            >

            <div class="info">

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

            <div class="review">

                <strong>Decision:</strong>

                <label>
                    <input type="radio"
                           name="decision_{number}"
                           value="keep">
                    KEEP
                </label>

                <label>
                    <input type="radio"
                           name="decision_{number}"
                           value="reject">
                    REJECT
                </label>

                <br><br>

                <strong>Answer clear/objective?</strong>

                <label>
                    <input type="radio"
                           name="clear_{number}"
                           value="yes">
                    YES
                </label>

                <label>
                    <input type="radio"
                           name="clear_{number}"
                           value="no">
                    NO
                </label>

                <br><br>

                <strong>Pilot safe?</strong>

                <label>
                    <input type="radio"
                           name="safe_{number}"
                           value="yes">
                    YES
                </label>

                <label>
                    <input type="radio"
                           name="safe_{number}"
                           value="no">
                    NO
                </label>

                <br><br>

                <strong>Notes:</strong>
                <br>

                <textarea
                    id="notes_{number}"
                    rows="3"
                    placeholder="Write the reason for keeping or rejecting this sample..."
                ></textarea>

            </div>

        </div>
        """
    )

# JavaScript for automatic saving and CSV export
html_parts.append(
    """
<div id="save-section">

    <button onclick="exportReviews()">
        Export Reviews to CSV
    </button>

    <span id="save-status">
        Auto-save enabled
    </span>

</div>


<script>

const STORAGE_KEY = "gqa_candidate_reviews_batch2_v1";


function collectReviews() {

    const reviews = {};

    document.querySelectorAll(".candidate").forEach(candidate => {

        const number = candidate.dataset.number;

        const decision =
            candidate.querySelector(
                `input[name="decision_${number}"]:checked`
            )?.value || "";

        const clear =
            candidate.querySelector(
                `input[name="clear_${number}"]:checked`
            )?.value || "";

        const safe =
            candidate.querySelector(
                `input[name="safe_${number}"]:checked`
            )?.value || "";

        const notes =
            document.getElementById(`notes_${number}`).value;

        reviews[number] = {
            decision: decision,
            answer_clear: clear,
            pilot_safe: safe,
            notes: notes
        };

    });

    return reviews;
}


function saveReviews() {

    const reviews = collectReviews();

    localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(reviews)
    );

    document.getElementById("save-status").textContent =
        "Saved automatically ✓";
}


function loadReviews() {

    const stored = localStorage.getItem(STORAGE_KEY);

    if (!stored) {
        return;
    }

    const reviews = JSON.parse(stored);

    Object.entries(reviews).forEach(([number, review]) => {

        if (review.decision) {

            const element = document.querySelector(
                `input[name="decision_${number}"][value="${review.decision}"]`
            );

            if (element) {
                element.checked = true;
            }
        }


        if (review.answer_clear) {

            const element = document.querySelector(
                `input[name="clear_${number}"][value="${review.answer_clear}"]`
            );

            if (element) {
                element.checked = true;
            }
        }


        if (review.pilot_safe) {

            const element = document.querySelector(
                `input[name="safe_${number}"][value="${review.pilot_safe}"]`
            );

            if (element) {
                element.checked = true;
            }
        }


        const notes = document.getElementById(`notes_${number}`);

        if (notes) {
            notes.value = review.notes || "";
        }

    });

    document.getElementById("save-status").textContent =
        "Previous reviews restored ✓";
}


function csvEscape(value) {

    const text = String(value ?? "");

    return '"' + text.replaceAll('"', '""') + '"';
}


function exportReviews() {

    saveReviews();

    const rows = [];

    rows.push([
        "image_id",
        "question_id",
        "question",
        "ground_truth",
        "question_type",
        "decision",
        "answer_clear",
        "pilot_safe",
        "notes"
    ]);


    document.querySelectorAll(".candidate").forEach(candidate => {

        const number = candidate.dataset.number;

        const decision =
            candidate.querySelector(
                `input[name="decision_${number}"]:checked`
            )?.value || "";

        const clear =
            candidate.querySelector(
                `input[name="clear_${number}"]:checked`
            )?.value || "";

        const safe =
            candidate.querySelector(
                `input[name="safe_${number}"]:checked`
            )?.value || "";

        const notes =
            document.getElementById(`notes_${number}`).value;


        rows.push([
            candidate.dataset.imageId,
            candidate.dataset.questionId,
            candidate.dataset.question,
            candidate.dataset.groundTruth,
            candidate.dataset.questionType,
            decision,
            clear,
            safe,
            notes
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

    link.download = "gqa_candidate_review_batch2.csv";

    document.body.appendChild(link);

    link.click();

    document.body.removeChild(link);

    URL.revokeObjectURL(url);

    document.getElementById("save-status").textContent =
        "Review CSV exported ✓";
}


// Automatically save whenever something changes
document.addEventListener("change", saveReviews);
document.addEventListener("input", saveReviews);


// Restore previous answers when page opens
window.addEventListener("DOMContentLoaded", loadReviews);

</script>


</body>
</html>
"""
)

OUTPUT_FILE.write_text(
    "".join(html_parts),
    encoding="utf-8"
)

print(f"Review page created: {OUTPUT_FILE}")
print(f"Candidates included: {len(candidates)}")