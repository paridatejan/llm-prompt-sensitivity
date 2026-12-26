"""Post-submission corrections to the dissertation results.

Run from anywhere:  python scripts/corrected_analysis.py

1. Drops responses that are the literal string "ERROR" (failed API calls).
2. Re-scores SST-2 using the first sentiment word in the response, instead of
   counting any response that contains the right label somewhere.
3. Adds a final-answer accuracy for GSM8K (last number in the response), which
   the original evaluation did not report.

Both re-scoring rules are simple heuristics, not human labels.
"""
import re
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ORDER = ["lexical", "syntactic", "structural", "contextual", "specificity"]
METRICS = {
    "BERTScore F1": "bertscore_f1",
    "Cosine Similarity": "cosine_similarity",
    "BLEU Score": "bleu_score",
    "ROUGE-1": "rouge1",
    "ROUGE-2": "rouge2",
    "ROUGE-L": "rougeL",
}


def anova(df, col):
    groups = [g[col].dropna() for _, g in df.groupby("prompt_type")]
    f, p = stats.f_oneway(*groups)
    values = pd.concat(groups)
    between = sum(len(g) * (g.mean() - values.mean()) ** 2 for g in groups)
    eta = between / ((values - values.mean()) ** 2).sum()
    return {"df_within": len(values) - len(groups), "F": f, "p": p, "eta_squared": eta}


def first_label(text):
    match = re.search(r"positive|negative|neutral|mixed", str(text).lower())
    return match.group() if match else None


def last_number(text):
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", str(text))
    return float(numbers[-1].replace(",", "")) if numbers else None


def main():
    raw = pd.read_csv(RESULTS / "experiment_results_with_metrics.csv")
    failed = raw["model_response"].str.strip().eq("ERROR")
    df = raw[~failed].copy()
    print(f"Dropped {failed.sum()} failed API calls; {len(df)} responses remain\n")

    rows = [{"scope": "all tasks", "metric": n, **anova(df, c)} for n, c in METRICS.items()]
    rows += [
        {"scope": task, "metric": "BERTScore F1", **anova(part, "bertscore_f1")}
        for task, part in df.groupby("task")
    ]
    effects = pd.DataFrame(rows)

    sst2 = df[df["task"] == "sst2"].copy()
    sst2["strict"] = sst2["model_response"].map(first_label) == sst2["expected_answer"]
    gsm = df[df["task"] == "gsm8k"].copy()
    expected = gsm["expected_answer"].str.replace(",", "").astype(float)
    gsm["correct"] = (gsm["model_response"].map(last_number) - expected).abs() < 1e-6
    accuracy = pd.DataFrame({
        "sst2_original": sst2.groupby("prompt_type")["task_accuracy"].mean(),
        "sst2_first_label": sst2.groupby("prompt_type")["strict"].mean(),
        "gsm8k_last_number": gsm.groupby("prompt_type")["correct"].mean(),
    }).reindex(ORDER)

    means = df.groupby("prompt_type")[list(METRICS.values())].mean().reindex(ORDER)

    effects.to_csv(RESULTS / "corrected_effect_sizes.csv", index=False)
    accuracy.to_csv(RESULTS / "corrected_accuracy.csv")
    means.to_csv(RESULTS / "corrected_metric_means.csv")
    print(means.round(4), "\n")
    print(effects.round(4).to_string(index=False), "\n")
    print(accuracy.round(3))


if __name__ == "__main__":
    main()
