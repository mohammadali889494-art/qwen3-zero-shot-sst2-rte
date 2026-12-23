#!/usr/bin/env python3
"""
SLM vs. LLM Zero-Shot Scaling Study — Qwen3 Family (SST-2 & RTE)
==================================================================
Standalone script version (no Colab dependency) of the notebook pipeline.
Reproducible experimental pipeline implementing the finalized methodology:
  - Single model family (Qwen3, dense variants, 0.6B-32B) - parameter count
    is the only manipulated variable.
  - Zero-shot classification on SST-2 (sentiment) and RTE (entailment)
    validation splits (the only splits with usable gold labels).
  - Fixed, versioned prompts; greedy decoding; identical protocol across
    all models.
  - Parse-failure tracking, bootstrap CIs, McNemar tests, trend tests,
    prompt-robustness checks.

USAGE
-----
    python slm_llm_zero_shot_experiment.py \\
        --sst2_val /path/to/sst2_validation.xlsx \\
        --rte_val  /path/to/rte_validation.xlsx \\
        --model_sizes 0.6B 1.7B 4B \\
        --quantize_4bit \\
        --output_dir ./results

Start with a small `--model_sizes` subset (and optionally `--debug_n 50`)
to validate the pipeline before committing GPU time to the full sweep.
Designed to be run under `screen`/`tmux`/SLURM (checkpoints results to
disk per model size so a job that gets killed mid-sweep can be resumed).
"""

import os
import re
import json
import random
import argparse
import gc
import time
import itertools

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest
from scipy.stats import chi2_contingency, wilcoxon, mannwhitneyu
import statsmodels.api as sm

SEED = 42

# SLM/LLM group boundary used for aggregate (not just adjacent-pair) comparisons.
# Models strictly below this parameter count are treated as the SLM group,
# at/above it as the LLM group. Adjust if your field uses a different cutoff.
SLM_LLM_BOUNDARY_PARAMS = 7e9

# ============================================================
# 3. Model registry, decoding config, and prompt templates (frozen, versioned)
# ============================================================

MODEL_REGISTRY = {
    "0.6B": "Qwen/Qwen3-0.6B",
    "1.7B": "Qwen/Qwen3-1.7B",
    "4B":   "Qwen/Qwen3-4B",
    "8B":   "Qwen/Qwen3-8B",
    "14B":  "Qwen/Qwen3-14B",
    "32B":  "Qwen/Qwen3-32B",
}

# Pin exact commit hashes here before a real/final run for full reproducibility
# (replace "main" with the specific commit SHA from each model's HF "Files" tab).
MODEL_REVISIONS = {size: "main" for size in MODEL_REGISTRY}

PARAM_COUNTS = {"0.6B": 0.6e9, "1.7B": 1.7e9, "4B": 4e9, "8B": 8e9, "14B": 14e9, "32B": 32e9}

MAX_NEW_TOKENS = 5
BATCH_SIZE = 16

# ---- Prompt templates: FROZEN before evaluation begins (v1). Do not edit after seeing results. ----

SST2_CANONICAL = (
    'Classify the sentiment of the following sentence as either "positive" or "negative".\n'
    'Respond with exactly one word.\n\n'
    'Sentence: {sentence}\n'
    'Sentiment:'
)

SST2_PARAPHRASE_A = (
    'Is the sentiment expressed in this sentence positive or negative? Answer with one word only.\n\n'
    '"{sentence}"\n'
    'Answer:'
)

SST2_PARAPHRASE_B = (
    'Read the sentence and decide its overall tone.\n'
    'Choices: positive, negative.\n\n'
    'Sentence: {sentence}\n'
    'Your choice:'
)

RTE_CANONICAL = (
    'Given the premise, determine whether the hypothesis is entailed by it.\n'
    'Respond with exactly one word: "entailment" or "not_entailment".\n\n'
    'Premise: {sentence1}\n'
    'Hypothesis: {sentence2}\n'
    'Answer:'
)

RTE_LABEL_SWAPPED = (
    'Given the premise, determine whether the hypothesis is entailed by it.\n'
    'Respond with exactly one word: "not_entailment" or "entailment".\n\n'
    'Premise: {sentence1}\n'
    'Hypothesis: {sentence2}\n'
    'Answer:'
)

RTE_PARAPHRASE_A = (
    'Does the premise logically support the hypothesis? Reply "entailment" if yes, "not_entailment" if no.\n\n'
    'Premise: {sentence1}\n'
    'Hypothesis: {sentence2}\n'
    'Reply:'
)


# ---- Additional paraphrases (added in the revision to reach >= 5 prompts per task). ----
SST2_PARAPHRASE_C = (
    'What is the sentiment of this movie-review snippet? Reply with positive or negative only.\n\n'
    'Text: {sentence}\n'
    'Sentiment label:'
)
SST2_PARAPHRASE_D = (
    'Sentence: {sentence}\n\n'
    'Question: Is the writer expressing a positive or a negative opinion?\n'
    'One-word answer:'
)
SST2_PARAPHRASE_E = (
    'You are a sentiment classifier. Output exactly one label, positive or negative, for the text below.\n\n'
    'Text: {sentence}\n'
    'Label:'
)
RTE_PARAPHRASE_B = (
    'Premise: {sentence1}\n'
    'Hypothesis: {sentence2}\n\n'
    'If the premise guarantees the hypothesis, answer "entailment". Otherwise answer "not_entailment". Give one word.\n'
    'Answer:'
)
RTE_PARAPHRASE_C = (
    'Read the two statements. Does the first one entail the second?\n\n'
    'Statement 1: {sentence1}\n'
    'Statement 2: {sentence2}\n\n'
    'Reply with one word, either "entailment" or "not_entailment".\n'
    'Reply:'
)
RTE_PARAPHRASE_D = (
    'You are given a premise and a hypothesis.\n'
    'Premise: {sentence1}\n'
    'Hypothesis: {sentence2}\n'
    'Output exactly one label from: entailment, not_entailment.\n'
    'Label:'
)

# Perturbation sets. Result keys are "<name>_pred".
SST2_VARIANTS = {"paraphrase_a": SST2_PARAPHRASE_A, "paraphrase_b": SST2_PARAPHRASE_B,
                 "paraphrase_c": SST2_PARAPHRASE_C, "paraphrase_d": SST2_PARAPHRASE_D,
                 "paraphrase_e": SST2_PARAPHRASE_E}
RTE_VARIANTS = {"label_swapped": RTE_LABEL_SWAPPED, "paraphrase_a": RTE_PARAPHRASE_A,
                "paraphrase_b": RTE_PARAPHRASE_B, "paraphrase_c": RTE_PARAPHRASE_C,
                "paraphrase_d": RTE_PARAPHRASE_D}
LENGTH_DIAG_MAX_NEW_TOKENS = 64

SST2_LABELS = {0: "negative", 1: "positive"}
RTE_LABELS = {0: "entailment", 1: "not_entailment"}


# ============================================================
# 2. Data loading and cleaning
# ============================================================

def load_and_clean(path, text_cols, label_col="label"):
    df = pd.read_excel(path)
    n0 = len(df)
    df = df.dropna(subset=text_cols).copy()
    df = df.drop_duplicates(subset=text_cols).copy()
    df = df[df[label_col] != -1].copy()  # defensive: drop any unlabeled rows
    df = df.reset_index(drop=True)
    print(f"{os.path.basename(path)}: {n0} -> {len(df)} rows after cleaning "
          f"(dropped {n0 - len(df)})")
    return df


def stratified_subsample(df, frac=0.10, label_col="label", seed=SEED):
    # Same per-class sampling as before (identical rows for a given seed), written
    # without groupby.apply so it also works on pandas versions that drop the
    # grouping column inside apply().
    parts = [g.sample(frac=frac, random_state=seed) for _, g in df.groupby(label_col)]
    return pd.concat(parts).reset_index(drop=True)


# ============================================================
# 4. Prompt construction and output parsing
# ============================================================

def build_sst2_prompt(row, template):
    return template.format(sentence=row["sentence"])


def build_rte_prompt(row, template):
    return template.format(sentence1=row["sentence1"], sentence2=row["sentence2"])


def parse_sst2_output(text):
    """Returns predicted label id (0/1) or None on parse failure."""
    t = text.strip().lower()
    has_pos = "positive" in t
    has_neg = "negative" in t
    if has_pos and not has_neg:
        return 1
    if has_neg and not has_pos:
        return 0
    return None


def parse_rte_output(text):
    """Returns predicted label id (0=entailment, 1=not_entailment) or None on parse failure."""
    t = text.strip().lower()
    has_not = "not_entailment" in t or "not entailment" in t
    has_ent = "entailment" in t
    if has_not:
        return 1
    if has_ent and not has_not:
        return 0
    return None


# ============================================================
# 5. Model loading and batched greedy-decoding inference
# ============================================================

def load_model(size, quantize_4bit):
    model_id = MODEL_REGISTRY[size]
    revision = MODEL_REVISIONS[size]
    print(f"Loading {model_id} (revision={revision})...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for correct batched causal-LM generation

    quant_kwargs = {}
    if quantize_4bit:
        from transformers import BitsAndBytesConfig
        quant_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        **quant_kwargs,
    )
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate_batch(tokenizer, model, prompts, max_new_tokens=MAX_NEW_TOKENS):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=512).to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy decoding - deterministic, no temperature
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_only = out[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(gen_only, skip_special_tokens=True)


def run_inference(tokenizer, model, prompts, batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS):
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        outputs.extend(generate_batch(tokenizer, model, batch, max_new_tokens))
        if (i // batch_size) % 10 == 0:
            print(f"  {i + len(batch)}/{len(prompts)}")
    return outputs


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# 5b. Efficiency benchmarking (latency, throughput, memory, params, FLOPs estimate)
# ============================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def estimate_flops_per_example(n_params, n_prompt_tokens, n_gen_tokens):
    """Analytic FLOPs estimate using the standard 2*N*T approximation
    (Kaplan et al. 2020 scaling-law convention: ~2 FLOPs per parameter per
    token for a forward pass). This is a well-established analytic estimate,
    not a measured hardware FLOP count -- true measured FLOPs vary with
    quantization/kernel choice and are reported here as an estimate only."""
    total_tokens = n_prompt_tokens + n_gen_tokens
    return 2.0 * n_params * total_tokens


def benchmark_efficiency(tokenizer, model, calibration_prompts, n_params,
                          n_latency_trials=20, throughput_batch_size=BATCH_SIZE):
    """Runs on a small fixed calibration set, SEPARATELY from the task-inference
    loop, so task timing isn't contaminated by benchmarking overhead and vice versa.
    Requires a CUDA device for meaningful latency/memory numbers; falls back to
    wall-clock-only on CPU with memory reported as unavailable."""
    device = model.device
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # --- Latency: batch size 1, repeated trials, GPU-synchronized timing ---
    single_prompts = calibration_prompts[:min(n_latency_trials, len(calibration_prompts))]
    latencies_sec = []
    prompt_token_counts = []
    gen_token_counts = []
    for p in single_prompts:
        inputs = tokenizer([p], return_tensors="pt", truncation=True, max_length=512).to(device)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  num_beams=1, pad_token_id=tokenizer.pad_token_id)
        if is_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_sec.append(t1 - t0)
        prompt_token_counts.append(inputs["input_ids"].shape[1])
        gen_token_counts.append(out.shape[1] - inputs["input_ids"].shape[1])

    latencies_ms = np.array(latencies_sec) * 1000.0

    # --- Throughput: larger batch, examples/sec ---
    throughput_prompts = calibration_prompts[:min(throughput_batch_size, len(calibration_prompts))]
    inputs = tokenizer(throughput_prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=512).to(device)
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                        num_beams=1, pad_token_id=tokenizer.pad_token_id)
    if is_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    throughput_examples_per_sec = len(throughput_prompts) / (t1 - t0)

    peak_mem_bytes = torch.cuda.max_memory_allocated(device) if is_cuda else None

    avg_prompt_tokens = float(np.mean(prompt_token_counts))
    avg_gen_tokens = float(np.mean(gen_token_counts))
    flops_estimate = estimate_flops_per_example(n_params, avg_prompt_tokens, avg_gen_tokens)

    return {
        "n_parameters": int(n_params),
        "latency_ms_mean": float(np.mean(latencies_ms)),
        "latency_ms_median": float(np.median(latencies_ms)),
        "latency_ms_sd": float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0,
        "latency_ms_ci95": bootstrap_ci(latencies_ms, latencies_ms,
                                         lambda t, p: np.mean(p), n_boot=2000) if len(latencies_ms) > 1 else None,
        "n_latency_trials": len(latencies_ms),
        "throughput_examples_per_sec": float(throughput_examples_per_sec),
        "throughput_batch_size": len(throughput_prompts),
        "peak_vram_bytes": int(peak_mem_bytes) if peak_mem_bytes is not None else None,
        "peak_vram_gb": float(peak_mem_bytes / 1e9) if peak_mem_bytes is not None else None,
        "avg_prompt_tokens": avg_prompt_tokens,
        "avg_generated_tokens": avg_gen_tokens,
        "flops_per_example_estimate": float(flops_estimate),
        "device_type": device.type,
    }


def evaluate_model_on_task(tokenizer, model, df, build_prompt_fn, parse_fn, template):
    prompts = [build_prompt_fn(row, template) for _, row in df.iterrows()]
    raw_outputs = run_inference(tokenizer, model, prompts)
    preds = [parse_fn(o) for o in raw_outputs]
    return raw_outputs, preds


# ============================================================
# 6. Main evaluation loop
# ============================================================

def run_efficiency_benchmark(tokenizer, model, sst2_eval_set):
    calibration_prompts = [build_sst2_prompt(row, SST2_CANONICAL)
                            for _, row in sst2_eval_set.head(max(BATCH_SIZE, 20)).iterrows()]
    n_params = count_parameters(model)
    eff = benchmark_efficiency(tokenizer, model, calibration_prompts, n_params)
    print(f"  params={n_params:,} | latency={eff['latency_ms_mean']:.1f}ms "
          f"| throughput={eff['throughput_examples_per_sec']:.2f}/s "
          f"| peak_vram={eff['peak_vram_gb']}")
    return eff


def to_chat_prompts(tokenizer, prompts):
    """Wrap each prompt in the model's chat template with thinking disabled."""
    return [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
            for p in prompts]


def evaluate_prompt_list(tokenizer, model, prompts, parse_fn, chat=False,
                         max_new_tokens=MAX_NEW_TOKENS):
    if chat:
        prompts = to_chat_prompts(tokenizer, prompts)
    raw = run_inference(tokenizer, model, prompts, max_new_tokens=max_new_tokens)
    return raw, [parse_fn(o) for o in raw]


def timed_single_generation(tokenizer, model, prompt, max_new_tokens):
    """Batch-1 generation with GPU-synchronized timing. Returns (text, n_generated_tokens
    before the first end-of-sequence token, n_prompt_tokens, latency_ms)."""
    device = model.device
    is_cuda = device.type == "cuda"
    inputs = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=512).to(device)
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             num_beams=1, pad_token_id=tokenizer.pad_token_id)
    if is_cuda:
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    n_prompt = inputs["input_ids"].shape[1]
    gen = out[0, n_prompt:].tolist()
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = set(eos) if isinstance(eos, (list, tuple)) else ({eos} if eos is not None else set())
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    n_gen = next((i for i, t in enumerate(gen) if t in eos_ids), len(gen))
    return tokenizer.decode(gen, skip_special_tokens=True), n_gen, n_prompt, dt_ms


def length_diagnostic(tokenizer, model, df, build_fn, parse_fn, template, n):
    """Uncapped-style diagnostic: canonical prompts, batch 1, up to LENGTH_DIAG_MAX_NEW_TOKENS
    new tokens. Records response length in tokens and response time per example."""
    sub = df.sample(n=min(n, len(df)), random_state=SEED)
    rec = {"idx": [], "gold": [], "raw": [], "pred": [], "gen_tokens": [],
           "prompt_tokens": [], "latency_ms": [], "max_new_tokens": LENGTH_DIAG_MAX_NEW_TOKENS}
    for _, row in sub.iterrows():
        text, n_gen, n_prompt, ms = timed_single_generation(
            tokenizer, model, build_fn(row, template), LENGTH_DIAG_MAX_NEW_TOKENS)
        rec["idx"].append(int(row["idx"])); rec["gold"].append(int(row["label"]))
        rec["raw"].append(text); rec["pred"].append(parse_fn(text))
        rec["gen_tokens"].append(int(n_gen)); rec["prompt_tokens"].append(int(n_prompt))
        rec["latency_ms"].append(float(ms))
    return rec


def compute_robustness_block(tokenizer, model, df, build_fn, parse_fn, canonical_tpl, variants, frac):
    blk = {"idx": df["idx"].tolist(), "gold": df["label"].tolist(), "frac": frac}
    _, blk["canonical_pred"] = evaluate_model_on_task(tokenizer, model, df, build_fn, parse_fn, canonical_tpl)
    for name, tpl in variants.items():
        print(f"  variant {name}")
        _, blk[f"{name}_pred"] = evaluate_model_on_task(tokenizer, model, df, build_fn, parse_fn, tpl)
    return blk


def robustness_block_ok(blk, df, variants, frac):
    return (blk is not None and blk.get("frac") == frac and len(blk.get("idx", [])) == len(df)
            and "canonical_pred" in blk and all(f"{k}_pred" in blk for k in variants))


def run_evaluation_sweep(model_sizes, sst2_val, rte_val, output_dir,
                          quantize_4bit, debug_n=None, robust_frac=0.10,
                          chat_run=False, length_diag=0):
    """Per size, computes whatever parts are missing from results_<size>.json
    (efficiency, canonical runs, robustness block, optional chat-template run, optional
    length diagnostic). A fully cached size is not reloaded. A partly cached size loads the
    model once and fills in only the missing parts, so interrupted runs resume safely."""
    os.makedirs(output_dir, exist_ok=True)

    def maybe_debug(df):
        if debug_n is not None:
            return df.sample(n=min(debug_n, len(df)), random_state=SEED).reset_index(drop=True)
        return df

    # robust_frac=1.0 evaluates every perturbation on the FULL validation sets
    sst2_robust = maybe_debug(stratified_subsample(sst2_val, frac=robust_frac))
    rte_robust = maybe_debug(stratified_subsample(rte_val, frac=robust_frac))
    sst2_eval_set = maybe_debug(sst2_val)
    rte_eval_set = maybe_debug(rte_val)

    all_results = {}
    for size in model_sizes:
        print("=" * 70)
        print(f"MODEL SIZE: {size}")
        result_path = os.path.join(output_dir, f"results_{size}.json")
        res = {}
        if os.path.exists(result_path):
            with open(result_path) as f:
                res = json.load(f)
            print(f"Found cached results for {size}.")

        rf = robust_frac
        todo = []
        if "efficiency" not in res: todo.append("efficiency")
        if "sst2_canonical" not in res: todo.append("sst2_canonical")
        if "rte_canonical" not in res: todo.append("rte_canonical")
        if not robustness_block_ok(res.get("sst2_robustness"), sst2_robust, SST2_VARIANTS, rf):
            todo.append("sst2_robustness")
        if not robustness_block_ok(res.get("rte_robustness"), rte_robust, RTE_VARIANTS, rf):
            todo.append("rte_robustness")
        if chat_run:
            for k in ("sst2_chat", "rte_chat"):
                if k not in res: todo.append(k)
        if length_diag > 0:
            for k in ("sst2_len", "rte_len"):
                if k not in res: todo.append(k)

        if not todo:
            print("  nothing to compute.")
            all_results[size] = res
            continue
        print("  to compute:", todo)

        tokenizer, model = load_model(size, quantize_4bit)

        def save():
            with open(result_path, "w") as f:
                json.dump(res, f)

        if "efficiency" in todo:
            print("Benchmarking efficiency (latency/throughput/memory/params)...")
            res["efficiency"] = run_efficiency_benchmark(tokenizer, model, sst2_eval_set); save()
        for key, df, bfn, pfn, tpl in (("sst2_canonical", sst2_eval_set, build_sst2_prompt, parse_sst2_output, SST2_CANONICAL),
                                       ("rte_canonical", rte_eval_set, build_rte_prompt, parse_rte_output, RTE_CANONICAL)):
            if key in todo:
                print(f"{key} run...")
                raw, pred = evaluate_model_on_task(tokenizer, model, df, bfn, pfn, tpl)
                res[key] = {"idx": df["idx"].tolist(), "gold": df["label"].tolist(), "raw": raw, "pred": pred}
                save()
        if "sst2_robustness" in todo:
            print("SST-2 robustness block...")
            res["sst2_robustness"] = compute_robustness_block(
                tokenizer, model, sst2_robust, build_sst2_prompt, parse_sst2_output,
                SST2_CANONICAL, SST2_VARIANTS, rf); save()
        if "rte_robustness" in todo:
            print("RTE robustness block...")
            res["rte_robustness"] = compute_robustness_block(
                tokenizer, model, rte_robust, build_rte_prompt, parse_rte_output,
                RTE_CANONICAL, RTE_VARIANTS, rf); save()
        for key, df, bfn, pfn, tpl in (("sst2_chat", sst2_eval_set, build_sst2_prompt, parse_sst2_output, SST2_CANONICAL),
                                       ("rte_chat", rte_eval_set, build_rte_prompt, parse_rte_output, RTE_CANONICAL)):
            if key in todo:
                print(f"{key}: chat template, thinking disabled...")
                prompts = [bfn(row, tpl) for _, row in df.iterrows()]
                raw, pred = evaluate_prompt_list(tokenizer, model, prompts, pfn, chat=True)
                res[key] = {"idx": df["idx"].tolist(), "gold": df["label"].tolist(), "raw": raw, "pred": pred}
                save()
        for key, df, bfn, pfn, tpl in (("sst2_len", sst2_eval_set, build_sst2_prompt, parse_sst2_output, SST2_CANONICAL),
                                       ("rte_len", rte_eval_set, build_rte_prompt, parse_rte_output, RTE_CANONICAL)):
            if key in todo:
                print(f"{key}: response-length diagnostic, n={length_diag}, up to "
                      f"{LENGTH_DIAG_MAX_NEW_TOKENS} new tokens...")
                res[key] = length_diagnostic(tokenizer, model, df, bfn, pfn, tpl, length_diag); save()

        all_results[size] = res
        free_model(model)
        print(f"Done with {size}. Results cached to {result_path}.")

    return all_results


def _row_metrics(gold, pred):
    n = len(gold)
    fail = sum(p is None for p in pred)
    cor = sum(p == g for p, g in zip(pred, gold))
    return {"n": n, "accuracy": cor / n, "parse_failure_rate": fail / n,
            "acc_on_parseable": (cor / (n - fail)) if n - fail else float("nan"),
            "best_case_acc": (cor + fail) / n}


def export_extras(all_results, model_sizes, output_dir):
    """Per-size exports that do not need >= 2 sizes: efficiency table, prompt-variation
    summary, chat-template results and the response-length diagnostic."""
    ordered = size_order(model_sizes)
    eff = []
    for size in ordered:
        if "efficiency" in all_results[size]:
            eff.append({**all_results[size]["efficiency"], "size": size})
    if eff:
        pd.DataFrame(eff).to_csv(os.path.join(output_dir, "efficiency_table.csv"), index=False)

    rows = []
    for size in ordered:
        for task_key, task in (("sst2_robustness", "SST-2"), ("rte_robustness", "RTE")):
            blk = all_results[size].get(task_key)
            if not blk:
                continue
            gold = blk["gold"]
            accs, fails = {}, {}
            for k, v in blk.items():
                if k.endswith("_pred"):
                    accs[k[:-5]] = float(np.mean([p == g for p, g in zip(v, gold)]))
                    fails[k[:-5]] = float(np.mean([p is None for p in v]))
            vals = np.array(list(accs.values()))
            rows.append({"size": size, "task": task, "n": len(gold), "n_prompts": len(vals),
                         "acc_mean": float(vals.mean()),
                         "acc_sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                         "acc_min": float(vals.min()), "acc_max": float(vals.max()),
                         "acc_range": float(vals.max() - vals.min()),
                         "parse_fail_mean": float(np.mean(list(fails.values()))),
                         **{f"acc_{k}": v for k, v in accs.items()}})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, "prompt_variation.csv"), index=False)
        print("\nAccuracy across prompts (canonical + perturbations):")
        print(pd.DataFrame(rows)[["size", "task", "n", "n_prompts", "acc_mean", "acc_sd",
                                  "acc_min", "acc_max"]].to_string(index=False))

    rows = []
    for size in ordered:
        for task, ck, tk in (("SST-2", "sst2_chat", "sst2_canonical"), ("RTE", "rte_chat", "rte_canonical")):
            for cond, key in (("raw_prompt", tk), ("chat_template_no_thinking", ck)):
                x = all_results[size].get(key)
                if x:
                    rows.append({"size": size, "task": task, "condition": cond, **_row_metrics(x["gold"], x["pred"])})
    if any(r["condition"] != "raw_prompt" for r in rows):
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, "chat_template_results.csv"), index=False)
        print("\nRaw prompt vs chat template (thinking disabled):")
        print(pd.DataFrame(rows).to_string(index=False))

    rows = []
    for size in ordered:
        for task, key in (("SST-2", "sst2_len"), ("RTE", "rte_len")):
            x = all_results[size].get(key)
            if not x:
                continue
            g = np.array(x["gen_tokens"]); lat = np.array(x["latency_ms"])
            m = _row_metrics(x["gold"], x["pred"])
            rows.append({"size": size, "task": task, "n": len(g),
                         "max_new_tokens": x["max_new_tokens"],
                         "mean_gen_tokens": float(g.mean()), "median_gen_tokens": float(np.median(g)),
                         "p90_gen_tokens": float(np.percentile(g, 90)),
                         "share_hit_cap": float(np.mean(g >= x["max_new_tokens"])),
                         "mean_prompt_tokens": float(np.mean(x["prompt_tokens"])),
                         "mean_latency_ms": float(lat.mean()),
                         "parse_failure_rate_at_cap": m["parse_failure_rate"],
                         "accuracy_at_cap": m["accuracy"]})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, "length_diagnostic.csv"), index=False)
        print("\nResponse-length diagnostic:")
        print(pd.DataFrame(rows).to_string(index=False))


# ============================================================
# 7. Metrics
# ============================================================

def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=2000, seed=SEED, ci=0.95):
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(metric_fn(y_true[idx], y_pred[idx]))
    lo = np.percentile(stats, (1 - ci) / 2 * 100)
    hi = np.percentile(stats, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def compute_task_metrics(gold, pred, label_names):
    """pred entries may be None (parse failure); scored as incorrect for accuracy/F1,
    and reported separately as their own rate."""
    n = len(gold)
    parse_fail_mask = [p is None for p in pred]
    parse_fail_rate = sum(parse_fail_mask) / n

    sentinel = -99
    pred_filled = [sentinel if p is None else p for p in pred]

    acc = accuracy_score(gold, pred_filled)
    macro_f1 = f1_score(gold, pred_filled, average="macro", labels=list(label_names.keys()), zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred_filled, labels=list(label_names.keys()), zero_division=0)
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))

    acc_ci = bootstrap_ci(gold, pred_filled, lambda t, p: accuracy_score(t, p))
    f1_ci = bootstrap_ci(gold, pred_filled, lambda t, p: f1_score(
        t, p, average="macro", labels=list(label_names.keys()), zero_division=0))

    per_class = {
        label_names[k]: {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])}
        for i, k in enumerate(label_names.keys())
    }

    return {"n": n, "accuracy": float(acc), "accuracy_ci95": acc_ci,
            "macro_precision": macro_precision, "macro_recall": macro_recall,
            "macro_f1": float(macro_f1), "macro_f1_ci95": f1_ci,
            "parse_failure_rate": float(parse_fail_rate), "per_class": per_class}


def build_metrics_table(all_results, model_sizes):
    rows = []
    for size in model_sizes:
        r = all_results[size]
        sst2_m = compute_task_metrics(r["sst2_canonical"]["gold"], r["sst2_canonical"]["pred"], SST2_LABELS)
        rte_m = compute_task_metrics(r["rte_canonical"]["gold"], r["rte_canonical"]["pred"], RTE_LABELS)
        rows.append({"size": size, "task": "SST-2", **sst2_m})
        rows.append({"size": size, "task": "RTE", **rte_m})
    return pd.DataFrame(rows)


# ============================================================
# 8. Statistical tests
# ============================================================

def size_order(sizes):
    order = ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]
    return [s for s in order if s in sizes]


def mcnemar_adjacent_pairs(all_results, ordered_sizes, task_key, gold_key, pred_key):
    rows = []
    for a, b in zip(ordered_sizes[:-1], ordered_sizes[1:]):
        ra, rb = all_results[a][task_key], all_results[b][task_key]
        idx_to_pred_a = dict(zip(ra["idx"], ra[pred_key]))
        idx_to_pred_b = dict(zip(rb["idx"], rb[pred_key]))
        gold_map = dict(zip(ra["idx"], ra[gold_key]))
        common = sorted(set(idx_to_pred_a) & set(idx_to_pred_b))

        correct_a = [idx_to_pred_a[i] == gold_map[i] for i in common]
        correct_b = [idx_to_pred_b[i] == gold_map[i] for i in common]

        both_c = sum(ca and cb for ca, cb in zip(correct_a, correct_b))
        a_only = sum(ca and not cb for ca, cb in zip(correct_a, correct_b))
        b_only = sum((not ca) and cb for ca, cb in zip(correct_a, correct_b))
        both_w = sum((not ca) and (not cb) for ca, cb in zip(correct_a, correct_b))
        table = [[both_c, a_only], [b_only, both_w]]

        res = mcnemar(table, exact=(len(common) < 25), correction=True)
        h = cohens_h(np.mean(correct_b), np.mean(correct_a))
        or_est, or_ci = odds_ratio_ci_from_mcnemar_table(table)
        rows.append({"pair": f"{a} vs {b}", "n": len(common), "acc_a": np.mean(correct_a),
                     "acc_b": np.mean(correct_b), "statistic": float(res.statistic),
                     "p_value": float(res.pvalue), "cohens_h": h,
                     "odds_ratio": or_est, "odds_ratio_ci95_low": or_ci[0],
                     "odds_ratio_ci95_high": or_ci[1]})
    return pd.DataFrame(rows)


def trend_test(all_results, ordered_sizes, task_key, gold_key, pred_key):
    rows_x, rows_y = [], []
    for size in ordered_sizes:
        r = all_results[size][task_key]
        for g, p in zip(r[gold_key], r[pred_key]):
            rows_x.append(np.log10(PARAM_COUNTS[size]))
            rows_y.append(int(g == p))
    X = sm.add_constant(np.array(rows_x))
    y = np.array(rows_y)
    return sm.Logit(y, X).fit(disp=0)


def parse_failure_chisq(all_results, ordered_sizes, task_key, pred_key):
    counts = []
    for size in ordered_sizes:
        preds = all_results[size][task_key][pred_key]
        n_fail = sum(p is None for p in preds)
        n_ok = len(preds) - n_fail
        counts.append([n_ok, n_fail])
    table = np.array(counts)
    counts_df = pd.DataFrame(table, index=ordered_sizes, columns=["parsed_ok", "parse_failed"])
    # chi2_contingency raises if a whole column is zero (e.g. NO model ever fails to parse),
    # which becomes likely for larger, more compliant models. Report NaN instead of crashing.
    if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
        return float("nan"), float("nan"), counts_df
    chi2, p, dof, expected = chi2_contingency(table)
    return chi2, p, counts_df


def robustness_test(all_results, ordered_sizes, task_key, canon_key, variant_key, gold_key="gold"):
    """Per model: paired canonical vs. perturbed correctness on the robustness subsample.
    SIGN CONVENTION: mean_delta = accuracy(canonical) - accuracy(perturbed).
    A NEGATIVE delta means the perturbed prompt was MORE accurate."""
    rows = []
    for size in ordered_sizes:
        r = all_results[size][task_key]
        gold = r[gold_key]
        canon_correct = [int(p == g) for p, g in zip(r[canon_key], gold)]
        variant_correct = [int(p == g) for p, g in zip(r[variant_key], gold)]
        diffs = np.array(canon_correct) - np.array(variant_correct)
        b = int(np.sum((np.array(canon_correct) == 1) & (np.array(variant_correct) == 0)))
        c = int(np.sum((np.array(canon_correct) == 0) & (np.array(variant_correct) == 1)))
        p_exact = 1.0 if (b + c) == 0 else float(mcnemar([[0, b], [c, 0]], exact=True).pvalue)
        base = {"size": size, "n": len(gold), "acc_canonical": float(np.mean(canon_correct)),
                "acc_perturbed": float(np.mean(variant_correct)),
                "canon_only_correct": b, "perturbed_only_correct": c,
                "mcnemar_exact_p": p_exact}
        if np.all(diffs == 0):
            rows.append({**base, "mean_delta": 0.0, "statistic": None, "p_value": 1.0})
            continue
        stat, p = wilcoxon(canon_correct, variant_correct, zero_method="wilcox")
        rows.append({**base, "mean_delta": float(np.mean(diffs)), "statistic": float(stat),
                     "p_value": float(p)})
    return pd.DataFrame(rows)


def baseline_test(all_results, size, task_key, baseline):
    r = all_results[size][task_key]
    gold, pred = r["gold"], r["pred"]
    correct = sum(p == g for p, g in zip(pred, gold))
    n = len(gold)
    stat, p = proportions_ztest(count=correct, nobs=n, value=baseline, alternative="larger")
    return {"size": size, "n": n, "accuracy": correct / n, "baseline": baseline,
            "z_stat": float(stat), "p_value": float(p), "exceeds_baseline_p<0.05": bool(p < 0.05)}


def cohens_h(p1, p2):
    """Effect size for the difference between two proportions (Cohen, 1988).
    |h| ~ 0.2 small, ~0.5 medium, ~0.8 large."""
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    return float(phi1 - phi2)


def odds_ratio_ci_from_mcnemar_table(table, alpha=0.05):
    """Odds ratio (and 95% CI) for a paired McNemar 2x2 table, using the
    off-diagonal discordant-pair counts (b, c)."""
    b, c = table[0][1], table[1][0]
    if b == 0 or c == 0:
        # Haldane-Anscombe continuity correction for zero cells
        b, c = b + 0.5, c + 0.5
    or_est = b / c
    log_or = np.log(or_est)
    se_log_or = np.sqrt(1 / b + 1 / c)
    z = 1.959963984540054  # 95% CI critical value
    ci_low = np.exp(log_or - z * se_log_or)
    ci_high = np.exp(log_or + z * se_log_or)
    return float(or_est), (float(ci_low), float(ci_high))


def cohens_d(x, y):
    """Standardized mean difference, pooled SD (Cohen, 1988).
    ~0.2 small, ~0.5 medium, ~0.8 large."""
    x, y = np.array(x), np.array(y)
    nx, ny = len(x), len(y)
    pooled_sd = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if pooled_sd == 0:
        return 0.0
    return float((x.mean() - y.mean()) / pooled_sd)


def effect_sizes_for_mcnemar_pairs(mcnemar_df):
    """Adds Cohen's h and odds-ratio CI to each adjacent-pair row already
    produced by mcnemar_adjacent_pairs(). Reconstructs the 2x2 table from
    the stored accuracies is not exact, so this expects the caller to pass
    the raw contingency counts alongside -- see run_statistics()."""
    return mcnemar_df  # placeholder retained for readability; real computation done inline in run_statistics


def slm_vs_llm_group_comparison(all_results, model_sizes, task_key, gold_key, pred_key,
                                 boundary_params=SLM_LLM_BOUNDARY_PARAMS):
    """Direct SLM-group vs. LLM-group comparison (not just adjacent-size pairs).
    Pools per-item correctness across all SLM-tier models vs. all LLM-tier models,
    then runs a Mann-Whitney U test on per-model accuracy (model is the unit of
    analysis, avoiding pseudoreplication across individual items) plus Cohen's h
    on the pooled group accuracies."""
    slm_sizes = [s for s in model_sizes if PARAM_COUNTS[s] < boundary_params]
    llm_sizes = [s for s in model_sizes if PARAM_COUNTS[s] >= boundary_params]

    if not slm_sizes or not llm_sizes:
        return {"note": "Need at least one model on each side of the SLM/LLM boundary "
                         f"({boundary_params:.0e} params) to run this comparison.",
                "slm_sizes": slm_sizes, "llm_sizes": llm_sizes}

    def per_model_acc(size):
        r = all_results[size][task_key]
        gold, pred = r[gold_key], r[pred_key]
        return np.mean([g == p for g, p in zip(gold, pred)])

    slm_accs = [per_model_acc(s) for s in slm_sizes]
    llm_accs = [per_model_acc(s) for s in llm_sizes]

    # Pooled-item proportions for Cohen's h (treats all items within a group as one sample)
    def pooled_group_correct_total(sizes):
        correct, total = 0, 0
        for s in sizes:
            r = all_results[s][task_key]
            gold, pred = r[gold_key], r[pred_key]
            correct += sum(g == p for g, p in zip(gold, pred))
            total += len(gold)
        return correct, total

    slm_c, slm_n = pooled_group_correct_total(slm_sizes)
    llm_c, llm_n = pooled_group_correct_total(llm_sizes)
    p_slm, p_llm = slm_c / slm_n, llm_c / llm_n
    h = cohens_h(p_llm, p_slm)

    result = {
        "slm_sizes": slm_sizes, "llm_sizes": llm_sizes,
        "slm_pooled_accuracy": p_slm, "llm_pooled_accuracy": p_llm,
        "cohens_h_llm_vs_slm": h,
    }

    if len(slm_accs) >= 2 and len(llm_accs) >= 2:
        stat, p = mannwhitneyu(llm_accs, slm_accs, alternative="greater")
        result["mannwhitney_u_stat"] = float(stat)
        result["mannwhitney_p_value"] = float(p)
        result["note"] = "Mann-Whitney U treats each MODEL as one observation (n=" \
                          f"{len(slm_accs)} SLMs, {len(llm_accs)} LLMs) to avoid " \
                          "pseudoreplication across individual test items."
    else:
        result["note"] = ("Mann-Whitney U needs >=2 models per group; reporting pooled "
                           "proportions and Cohen's h only with the current model_sizes selection.")

    return result


def _robust_specs(all_results, ordered_sizes):
    specs = []
    for task_key, task_label in (("sst2_robustness", "SST-2"), ("rte_robustness", "RTE")):
        blk = all_results[ordered_sizes[0]].get(task_key, {})
        for k in blk:
            if k.endswith("_pred") and k != "canonical_pred":
                specs.append((task_key, k, task_label, k[:-5]))
    return specs


def run_statistics(all_results, model_sizes, sst2_majority_baseline, rte_majority_baseline, output_dir):
    ordered_sizes = size_order(model_sizes)
    if len(ordered_sizes) < 2:
        print("Need >= 2 model sizes to run pairwise/trend statistics.")
        return

    sst2_mcnemar = mcnemar_adjacent_pairs(all_results, ordered_sizes, "sst2_canonical", "gold", "pred")
    rte_mcnemar = mcnemar_adjacent_pairs(all_results, ordered_sizes, "rte_canonical", "gold", "pred")
    combined = pd.concat([sst2_mcnemar.assign(task="SST-2"), rte_mcnemar.assign(task="RTE")], ignore_index=True)
    reject, p_adj, _, _ = multipletests(combined["p_value"], method="holm")
    combined["p_holm"] = p_adj
    combined["significant_holm_0.05"] = reject
    print("\nMcNemar adjacent-size pairwise tests (Holm-Bonferroni corrected):")
    print(combined.to_string(index=False))
    combined.to_csv(os.path.join(output_dir, "mcnemar_tests.csv"), index=False)

    trend_rows = []
    for task_label, task_key in [("SST-2", "sst2_canonical"), ("RTE", "rte_canonical")]:
        print(f"\n{task_label} trend (correctness ~ log10(params)):")
        model = trend_test(all_results, ordered_sizes, task_key, "gold", "pred")
        print(model.summary())
        trend_rows.append({
            "task": task_label, "coef_log_params": model.params[1], "p_value": model.pvalues[1],
            "ci95_low": model.conf_int()[1][0], "ci95_high": model.conf_int()[1][1],
            "pseudo_r2": model.prsquared,
        })
    pd.DataFrame(trend_rows).to_csv(os.path.join(output_dir, "trend_test_results.csv"), index=False)

    chisq_rows = []
    chi2_sst2, p_sst2, table_sst2 = parse_failure_chisq(all_results, ordered_sizes, "sst2_canonical", "pred")
    chi2_rte, p_rte, table_rte = parse_failure_chisq(all_results, ordered_sizes, "rte_canonical", "pred")
    print(f"\nSST-2 parse-failure chi-square: chi2={chi2_sst2:.3f}, p={p_sst2:.4f}")
    print(table_sst2)
    print(f"\nRTE parse-failure chi-square: chi2={chi2_rte:.3f}, p={p_rte:.4f}")
    print(table_rte)
    chisq_rows.append({"task": "SST-2", "chi2": chi2_sst2, "p_value": p_sst2})
    chisq_rows.append({"task": "RTE", "chi2": chi2_rte, "p_value": p_rte})
    pd.DataFrame(chisq_rows).to_csv(os.path.join(output_dir, "parse_failure_chisq.csv"), index=False)
    table_sst2.to_csv(os.path.join(output_dir, "parse_failure_counts_sst2.csv"))
    table_rte.to_csv(os.path.join(output_dir, "parse_failure_counts_rte.csv"))

    robust_specs = _robust_specs(all_results, ordered_sizes)
    robust_frames = []
    for task_key, variant_key, task_label, comp in robust_specs:
        if any(variant_key not in all_results[sz][task_key] for sz in ordered_sizes):
            continue
        print(f"\n{task_label} robustness: canonical vs. {comp} "
              "(delta = canonical - perturbed; negative = perturbed better)")
        df_rb = robustness_test(all_results, ordered_sizes, task_key, "canonical_pred", variant_key)
        print(df_rb.to_string(index=False))
        robust_frames.append(df_rb.assign(task=task_label, comparison=comp))
    if robust_frames:
        rb_all = pd.concat(robust_frames, ignore_index=True)
        rb_all["mcnemar_exact_p_holm"] = multipletests(rb_all["mcnemar_exact_p"], method="holm")[1]
        rb_all.to_csv(os.path.join(output_dir, "robustness_tests.csv"), index=False)

    if "0.6B" in model_sizes:
        print("\nSST-2, 0.6B vs. majority baseline:")
        sst2_baseline_res = baseline_test(all_results, "0.6B", "sst2_canonical", sst2_majority_baseline)
        print(sst2_baseline_res)
        print("\nRTE, 0.6B vs. majority baseline:")
        rte_baseline_res = baseline_test(all_results, "0.6B", "rte_canonical", rte_majority_baseline)
        print(rte_baseline_res)
        pd.DataFrame([{**sst2_baseline_res, "task": "SST-2"}, {**rte_baseline_res, "task": "RTE"}]
                     ).to_csv(os.path.join(output_dir, "baseline_test.csv"), index=False)

    # --- Direct SLM-group vs. LLM-group comparisons (not just adjacent pairs) ---
    print(f"\nSLM (<{SLM_LLM_BOUNDARY_PARAMS:.0e} params) vs. LLM group comparison, SST-2:")
    sst2_group = slm_vs_llm_group_comparison(all_results, model_sizes, "sst2_canonical", "gold", "pred")
    print(sst2_group)
    print(f"\nSLM vs. LLM group comparison, RTE:")
    rte_group = slm_vs_llm_group_comparison(all_results, model_sizes, "rte_canonical", "gold", "pred")
    print(rte_group)

    with open(os.path.join(output_dir, "slm_vs_llm_group_comparison.json"), "w") as f:
        json.dump({"SST-2": sst2_group, "RTE": rte_group}, f, indent=2)

    # --- Efficiency: Cohen's d for latency/throughput between SLM and LLM groups ---
    slm_sizes = [s for s in ordered_sizes if PARAM_COUNTS[s] < SLM_LLM_BOUNDARY_PARAMS]
    llm_sizes = [s for s in ordered_sizes if PARAM_COUNTS[s] >= SLM_LLM_BOUNDARY_PARAMS]
    if slm_sizes and llm_sizes:
        slm_latencies = [all_results[s]["efficiency"]["latency_ms_mean"] for s in slm_sizes]
        llm_latencies = [all_results[s]["efficiency"]["latency_ms_mean"] for s in llm_sizes]
        if len(slm_latencies) >= 2 and len(llm_latencies) >= 2:
            d_latency = cohens_d(llm_latencies, slm_latencies)
            print(f"\nCohen's d, latency, LLM vs SLM group: {d_latency:.3f}")
        else:
            print("\nCohen's d for latency needs >=2 models per group with the current "
                  "model_sizes selection; reporting raw per-model latency only.")

    # --- Export efficiency table ---
    eff_rows = []
    for size in ordered_sizes:
        e = dict(all_results[size]["efficiency"])
        e["size"] = size
        eff_rows.append(e)
    pd.DataFrame(eff_rows).to_csv(os.path.join(output_dir, "efficiency_table.csv"), index=False)
    print(f"\nEfficiency table saved to {os.path.join(output_dir, 'efficiency_table.csv')}")


# ============================================================
# 10. Plotting
# ============================================================

def plot_scaling_curves(metrics_df, model_sizes, sst2_baseline, rte_baseline, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered_sizes = size_order(model_sizes)
    if len(ordered_sizes) < 2:
        print("Add at least 2 sizes to plot a scaling curve.")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    for task, marker in [("SST-2", "o"), ("RTE", "s")]:
        sub = metrics_df[metrics_df["task"] == task].set_index("size").loc[ordered_sizes]
        x = [np.log10(PARAM_COUNTS[s]) for s in ordered_sizes]
        y = sub["accuracy"].values
        lo = [ci[0] for ci in sub["accuracy_ci95"]]
        hi = [ci[1] for ci in sub["accuracy_ci95"]]
        yerr = [np.array(y) - np.array(lo), np.array(hi) - np.array(y)]
        ax.errorbar(x, y, yerr=yerr, marker=marker, label=task, capsize=4)

    ax.axhline(sst2_baseline, linestyle="--", color="gray", alpha=0.5, label="SST-2 majority baseline")
    ax.axhline(rte_baseline, linestyle=":", color="gray", alpha=0.5, label="RTE majority baseline")
    ax.set_xlabel("log10(parameter count)")
    ax.set_ylabel("Zero-shot accuracy")
    ax.set_title("Qwen3 zero-shot accuracy vs. model scale")
    ax.set_xticks([np.log10(PARAM_COUNTS[s]) for s in ordered_sizes])
    ax.set_xticklabels(ordered_sizes)
    ax.legend()
    plt.tight_layout()
    out_path = os.path.join(output_dir, "scaling_curve.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved scaling curve to {out_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sst2_val", required=True, help="Path to sst2_validation.xlsx")
    parser.add_argument("--rte_val", required=True, help="Path to rte_validation.xlsx")
    parser.add_argument("--model_sizes", nargs="+", default=["0.6B", "1.7B"],
                         choices=list(MODEL_REGISTRY.keys()),
                         help="Which Qwen3 sizes to evaluate (trim to fit your hardware)")
    parser.add_argument("--quantize_4bit", action="store_true",
                         help="Load models in 4-bit (recommended for 8B+ on consumer GPUs)")
    parser.add_argument("--output_dir", default="./results")
    parser.add_argument("--robust_frac", type=float, default=0.10,
                         help="Fraction of each validation set used for prompt-perturbation runs "
                              "(0.10 reproduces the original design; 1.0 = full sets, recommended)")
    parser.add_argument("--chat_run", action="store_true",
                         help="Also run the canonical prompts through the chat template with thinking disabled")
    parser.add_argument("--length_diag", type=int, default=0,
                         help="If > 0, run an uncapped-style diagnostic (batch 1, up to 64 new tokens) on N items per task")
    parser.add_argument("--debug_n", type=int, default=None,
                         help="If set, subsample to N items per task for a fast pipeline smoke test")
    parser.add_argument("--make_docx", action="store_true",
                         help="After the run, automatically build a single results_report.docx "
                              "in --output_dir containing every table and chart (requires "
                              "python-docx; generate_report.py must be in the same folder as "
                              "this script).")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    set_seed(SEED)

    print("Torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    os.makedirs(args.output_dir, exist_ok=True)

    sst2_val = load_and_clean(args.sst2_val, text_cols=["sentence"])
    rte_val = load_and_clean(args.rte_val, text_cols=["sentence1", "sentence2"])

    sst2_majority_baseline = sst2_val["label"].value_counts(normalize=True).max()
    rte_majority_baseline = rte_val["label"].value_counts(normalize=True).max()
    print(f"SST-2 majority-class baseline: {sst2_majority_baseline:.4f}")
    print(f"RTE  majority-class baseline: {rte_majority_baseline:.4f}")

    all_results = run_evaluation_sweep(
        model_sizes=args.model_sizes, sst2_val=sst2_val, rte_val=rte_val,
        output_dir=args.output_dir, quantize_4bit=args.quantize_4bit, debug_n=args.debug_n,
        robust_frac=args.robust_frac, chat_run=args.chat_run, length_diag=args.length_diag)

    metrics_df = build_metrics_table(all_results, args.model_sizes)

    # Flatten per-class precision/recall/F1 into its own tidy CSV (nested dicts
    # don't survive a plain to_csv cleanly) before dropping the column from the
    # main table.
    per_class_rows = []
    for _, row in metrics_df.iterrows():
        for label_name, vals in row["per_class"].items():
            per_class_rows.append({"size": row["size"], "task": row["task"],
                                    "label": label_name, **vals})
    pd.DataFrame(per_class_rows).to_csv(os.path.join(args.output_dir, "per_class_metrics.csv"), index=False)

    metrics_df.drop(columns=["per_class"]).to_csv(os.path.join(args.output_dir, "metrics_table.csv"), index=False)
    print("\nMetrics table:")
    print(metrics_df[["size", "task", "n", "accuracy", "accuracy_ci95", "macro_precision",
                       "macro_recall", "macro_f1", "parse_failure_rate"]].to_string(index=False))

    export_extras(all_results, args.model_sizes, args.output_dir)
    run_statistics(all_results, args.model_sizes, sst2_majority_baseline, rte_majority_baseline, args.output_dir)
    plot_scaling_curves(metrics_df, args.model_sizes, sst2_majority_baseline, rte_majority_baseline, args.output_dir)

    with open(os.path.join(args.output_dir, "all_raw_results.json"), "w") as f:
        json.dump(all_results, f)

    print(f"\nAll outputs saved to {args.output_dir}/")

    if args.make_docx:
        try:
            import sys
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from generate_report import build_report
            docx_path = os.path.join(args.output_dir, "results_report.docx")
            build_report(args.output_dir, docx_path)
            print(f"Single-file report generated: {docx_path}")
        except ImportError as e:
            print(f"\nCould not auto-generate the Word report ({e}). "
                  f"Install requirements and run separately:\n"
                  f"  pip install python-docx\n"
                  f"  python generate_report.py --results_dir {args.output_dir} "
                  f"--output {args.output_dir}/results_report.docx")


if __name__ == "__main__":
    main()
