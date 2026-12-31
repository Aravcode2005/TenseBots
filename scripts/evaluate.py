#!/usr/bin/env python3
"""Score the shipped checkpoint on every dataset row through the real CLI.

The trainer uses the first 400 rows; the rest are held out. Writes
neuralnetwork/results/evaluation.json, which the website reads.
"""
import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "neuralnetwork"
LABELS = ["CI_CD", "IAM_SECURITY", "OTHER", "MONITORING", "NETWORK_SECURITY", "VULNERABILITY"]
TRAIN_ROWS = 400


def predict(text):
    out = subprocess.run(["./build/tensebots", "--predict"], input=text.replace("\n", " "),
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout
    return out.split(" : ")[-1].strip()


def score(pairs):
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for actual, predicted in pairs:
        matrix[LABELS.index(actual)][LABELS.index(predicted)] += 1
    classes = {}
    for i, label in enumerate(LABELS):
        hit, support = matrix[i][i], sum(matrix[i])
        guessed = sum(row[i] for row in matrix)
        precision, recall = hit / guessed if guessed else 0, hit / support if support else 0
        f1 = 2 * precision * recall / (precision + recall) if hit else 0
        classes[label] = {"support": support, "correct": hit, "precision": round(precision, 4),
                          "recall": round(recall, 4), "f1": round(f1, 4)}
    correct = sum(matrix[i][i] for i in range(len(LABELS)))
    return {"rows": len(pairs), "correct": correct, "accuracy": round(correct / len(pairs), 4),
            "macro_f1": round(sum(c["f1"] for c in classes.values()) / len(LABELS), 4),
            "classes": classes, "confusion": matrix}


with open(ROOT / "data/tensebots_intent_500.csv", newline="") as f:
    rows = [(r["text"], r["label"]) for r in csv.DictReader(f)]
with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
    predicted = list(pool.map(predict, (text for text, _ in rows)))
pairs = [(label, guess) for (_, label), guess in zip(rows, predicted)]
report = {"labels": LABELS, "train": score(pairs[:TRAIN_ROWS]), "heldout": score(pairs[TRAIN_ROWS:])}
(ROOT / "results/evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
for split in ("train", "heldout"):
    r = report[split]
    print(f"{split:8} {r['correct']}/{r['rows']}  accuracy {r['accuracy']:.1%}  macro F1 {r['macro_f1']:.3f}")
