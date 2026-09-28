Targeted regression-test result, preserved outside the final full-run
directory so it is not mixed with the fresh 60-condition pilot.

Condition: image_id=2385984, question_id=12278988, severity=medium
Purpose: verified the greedy-decoding validation fix (commit c684937,
process_sample now checks argmax(outputs.scores) instead of
argmax(outputs.logits)) against the exact condition that previously failed
in Slurm job 4290488.
Result: passed, no RuntimeError, generated_answer='Succulent plant'.

This file is NOT part of the validated 60-condition dataset and must not be
counted as one of the 60 full-run results.
