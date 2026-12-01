# VLM Early-Warning Reliability

An ongoing collaborative pilot investigating whether uncertainty signals can warn of vision-language model failures under controlled image degradation.

## Study design

- Models: Qwen2.5-VL-3B-Instruct and Qwen2.5-VL-7B-Instruct.
- Dataset: 20 selected GQA image–question pairs.
- Conditions: clean images and Gaussian blur, Gaussian noise, brightness reduction, and JPEG compression at three severity levels.
- Evaluations: 260 per model, 520 in total (not independent observations).
- Signals: generated-token probability, predictive entropy, negative log-likelihood, and token-level margins.

## Research materials

The active experimental work is maintained on separate branches. The following links point to existing research materials and preserve their original development history.

| Research material | Location |
| --- | --- |
| Gaussian blur analysis | [Analysis branch](../../tree/ashmita-blur-analysis) |
| Gaussian noise analysis | [Analysis branch](../../tree/ashmita-noise-analysis) |
| Brightness reduction analysis | [Analysis branch](../../tree/ashmita-dark-analysis) |
| JPEG compression analysis | [Analysis branch](../../tree/ashmita-jpeg-analysis) |
| 3B/7B exploratory comparison | [Comparison branch](../../tree/ashmita_comp_btwn_3B_7B) |
| 7B inference | [Inference branch](../../tree/kushal-7b-inference) |
| Token diagnostics | [Diagnostics branch](../../tree/kushal-token-diagnostics) |
| Blur early-warning analysis script | [Python script](../../blob/ashmita-blur-analysis/scripts/analyse_early_warning.py) |
| Noise failure-group analysis script | [Python script](../../blob/ashmita-noise-analysis/scripts/split_noise_failure_groups.py) |
| Aggregate exact-match results | [CSV](results/ashmita_3b_7b_analysis/correctness_by_family_severity.csv) |

## Contributors

- **Ashmita Chakrabarty** ([@AshChak-create](https://github.com/AshChak-create)): research question formulation, pilot sample selection, exploratory trajectory analysis, failure-group comparisons and interpretation.
- **Kushal Deb** ([@Kdeb2003](https://github.com/Kdeb2003)): model inference, experimental infrastructure, token-level diagnostics, matched model comparisons and formal warning-score evaluation.

## Status and limitations

This is ongoing exploratory research, not a peer-reviewed or validated early-warning system. The pilot uses a small, manually selected sample. Exact-match correctness is sensitive to answer wording, and repeated conditions share the same underlying samples. Preliminary observations include cases of rising confidence before failure and low confidence despite correct answers. These observations do not establish predictive performance. The aggregate CSV reports exact-match results, not a validated comparison of model understanding.

Further work includes consistent correctness review, evaluation on independent images, and testing warning scores against clean-image uncertainty baselines. Branch-specific files may be work in progress.

## References

- Hudson and Manning, GQA: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering (CVPR 2019).
- Qwen Team, Qwen2.5-VL Technical Report (arXiv:2502.13923).
