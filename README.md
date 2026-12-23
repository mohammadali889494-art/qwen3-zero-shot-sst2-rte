# Zero-Shot Scaling Behavior of Small Language Models

Code and per-item outputs for the paper "Zero-Shot Scaling Behavior of Small Language Models: A Two-Model Qwen3 Pilot on Sentiment and Entailment Tasks" (INDIACom-2027, Paper Id 2909).

Authors: Syeda Aleema Abbas Zaidi, Suhel Mustajab, Mohammad Ali and Riddhima Pathak, Department of Computer Science, Aligarh Muslim University.

The study compares Qwen3-0.6B and Qwen3-1.7B on the full SST-2 (872 items) and RTE (277 items) validation sets, with 4-bit NF4 quantization, greedy decoding and a 5-token budget.

## Contents

| Path | Purpose |
|---|---|
| `slm_zero_shot_experiment.py` | Main experiment, including all 12 prompts and the parser. Needs a GPU. |
| `analysis/analysis_accuracy_mcnemar_typology.py` | Accuracy, bootstrap intervals, majority-class tests, McNemar tests, failure types |
| `analysis/analysis_prompts_length_efficiency.py` | Per-prompt results, length diagnostic, efficiency ratios |
| `analysis/analyze_raw_outputs.py` | Parse-failure counts and accuracy on parseable outputs |
| `analysis/complete_table_v.py` | Table V, with paired 95% intervals |
| `analysis/make_figures.py` | Raw versus chat accuracy (Fig. 2) and a per-prompt plot |
| `results/results_0.6B.json`, `results/results_1.7B.json` | Outputs for each model |
| `results/all_raw_results.json` | Both models in one file |
| `results/*.csv` | Summary tables |

In the JSON files, `idx` is the dataset item, `gold` the true label, `pred` the parsed label (`null` is a parse failure) and `raw` the generated text. The robustness blocks hold the parsed labels only.

## Repeat the analysis (no GPU)

Run from the top folder.

```
pip install -r requirements.txt
python analysis/analysis_accuracy_mcnemar_typology.py
python analysis/analysis_prompts_length_efficiency.py
python analysis/analyze_raw_outputs.py --results_dir results
python analysis/complete_table_v.py results/all_raw_results.json
python analysis/make_figures.py
```

## Repeat the experiment (GPU)

The paper used one Tesla T4 in Google Colab. The SST-2 and RTE validation sets are part of GLUE and are not included here. Save each one as an .xlsx file first.

```
python slm_zero_shot_experiment.py --sst2_val sst2_validation.xlsx --rte_val rte_validation.xlsx \
  --model_sizes 0.6B 1.7B --quantize_4bit --robust_frac 1.0 --chat_run --length_diag 60 --output_dir results_new
```
