#!/usr/bin/env python3
"""Values still needed for Table V (Paper 2909). No GPU or model loading.

    python complete_table_v.py all_raw_results.json

For each prompt: all-response accuracy, valid-only accuracy and invalid-output
rate for both models, and the paired accuracy difference (1.7B minus 0.6B) with
a 95% confidence interval. Also writes table_v_values.csv.
"""
import csv, json, math, sys

SMALL, LARGE = "0.6B", "1.7B"
A = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "all_raw_results.json"))


def one_model(pred, gold):
    correct = [p == g for p, g in zip(pred, gold)]
    valid = sum(p is not None for p in pred)
    acc_valid = sum(correct) / valid if valid else float("nan")
    return correct, sum(correct) / len(gold), acc_valid, 1 - valid / len(gold)


rows = []
for task in ("sst2", "rte"):
    s, l = A[SMALL][f"{task}_robustness"], A[LARGE][f"{task}_robustness"]
    if s["idx"] != l["idx"] or s["gold"] != l["gold"]:
        sys.exit(f"{task}: the two models were not run on the same items in the same order")
    gold, n = s["gold"], len(s["gold"])
    if n != {"sst2": 872, "rte": 277}[task]:
        print(f"WARNING {task}: n = {n}, not the full validation set")
    for key in [k for k in s if k.endswith("_pred")]:
        cs, acc_s, val_s, inv_s = one_model(s[key], gold)
        cl, acc_l, val_l, inv_l = one_model(l[key], gold)
        b = sum(x and not y for x, y in zip(cs, cl))   # only 0.6B correct
        c = sum(y and not x for x, y in zip(cs, cl))   # only 1.7B correct
        d = (c - b) / n
        se = math.sqrt(b + c - (c - b) ** 2 / n) / n
        rows.append([task, key[:-5], f"{acc_s:.3f}", f"{val_s:.3f}", f"{inv_s:.1%}",
                     f"{acc_l:.3f}", f"{val_l:.3f}", f"{inv_l:.1%}", f"{100*d:+.1f}",
                     f"{100*(d-1.96*se):.1f}", f"{100*(d+1.96*se):.1f}", b, c])

head = ["task", "prompt", "0.6B_all", "0.6B_valid", "0.6B_invalid", "1.7B_all", "1.7B_valid",
        "1.7B_invalid", "diff_points", "ci_low", "ci_high", "only_0.6B", "only_1.7B"]
for r in [head] + rows:
    print("  ".join(str(x).ljust(13) for x in r))
with open("table_v_values.csv", "w", newline="") as f:
    csv.writer(f).writerows([head] + rows)
