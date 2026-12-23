#!/usr/bin/env python3
"""Post-hoc diagnostics from the cached results_<size>.json files (no GPU, no model loading).
Produces the exact counts behind Table V of the revised manuscript plus prediction
distributions and a typology of unparseable generations.

    python analyze_raw_outputs.py --results_dir ./results --sizes 0.6B 1.7B
Writes: format_decomposition.csv, prediction_distribution.csv, parse_failure_typology.csv
"""
import argparse, json, os, re
import pandas as pd

LABELS = {"sst2_canonical": {0: "negative", 1: "positive"},
          "rte_canonical": {0: "entailment", 1: "not_entailment"}}

def typology(raw):
    t = raw.strip().lower()
    if t == "": return "empty"
    if "<think" in t or "</think" in t: return "think_tag"
    if "positive" in t and "negative" in t: return "both_sst2_labels"
    if re.match(r"^[\W_]*$", t): return "punctuation_only"
    return "other_text_before_label"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--sizes", nargs="+", default=["0.6B", "1.7B"])
    a = ap.parse_args()
    dec, dist, typ = [], [], []
    for size in a.sizes:
        r = json.load(open(os.path.join(a.results_dir, f"results_{size}.json")))
        for key, names in LABELS.items():
            x = r[key]; gold, pred, raw = x["gold"], x["pred"], x["raw"]
            n = len(gold)
            fail = [p is None for p in pred]
            correct = [(p == g) for p, g in zip(pred, gold)]
            n_fail, n_ok, n_cor = sum(fail), n - sum(fail), sum(correct)
            dec.append({"size": size, "task": key, "n": n, "parse_fail": n_fail,
                        "parse_fail_rate": n_fail / n, "correct": n_cor, "accuracy": n_cor / n,
                        "acc_on_parseable": n_cor / n_ok if n_ok else float("nan"),
                        "best_case_acc": (n_cor + n_fail) / n})
            row = {"size": size, "task": key, "n": n, "unparsed": n_fail}
            for k, nm in names.items():
                row[f"pred_{nm}"] = sum(p == k for p in pred)
                row[f"gold_{nm}"] = sum(g == k for g in gold)
            dist.append(row)
            counts = {}
            for f, rw in zip(fail, raw):
                if f: counts[typology(rw)] = counts.get(typology(rw), 0) + 1
            for k, v in counts.items():
                typ.append({"size": size, "task": key, "type": k, "count": v})
    pd.DataFrame(dec).to_csv(os.path.join(a.results_dir, "format_decomposition.csv"), index=False)
    pd.DataFrame(dist).to_csv(os.path.join(a.results_dir, "prediction_distribution.csv"), index=False)
    pd.DataFrame(typ).to_csv(os.path.join(a.results_dir, "parse_failure_typology.csv"), index=False)
    print(pd.DataFrame(dec).to_string(index=False)); print(pd.DataFrame(dist).to_string(index=False))
    print(pd.DataFrame(typ).to_string(index=False))

if __name__ == "__main__":
    main()
