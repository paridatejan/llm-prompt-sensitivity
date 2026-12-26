# LLM Prompt Sensitivity

**How much does the wording of a prompt change what an LLM gives you back?**

I tested five ways of phrasing the same request on Llama 3.3 70B, across four NLP tasks and 1,800 API calls. This was my MSc Data Science dissertation at Northumbria University (2026).

## Key findings

- **Stating the output format had the biggest effect.** Specificity prompts scored highest on BERTScore F1 (0.913, against 0.811 to 0.828 for the other types) and cosine similarity (0.757, against 0.370 to 0.423).
- **Sensitivity depends on the task.** Prompt type explained 97% of BERTScore variance on sentiment classification, but only about 1% on summarisation.
- **Higher similarity is not the same as more correct.** Specificity prompts produce short answers that look like the short reference answers. On task accuracy they had no clear lead.

![BERTScore F1 by task and prompt type](figures/heatmap_bertscore_task_prompt.png)

*Figures are from the original analysis. Figures quoted in the text use the corrected analysis below.*

## Experiment

| | |
|---|---|
| **Model** | Llama 3.3 70B (`llama-3.3-70b-versatile`) via the Groq API, temperature 0, max 200 output tokens |
| **Data** | 360 samples: TriviaQA (100), GSM8K (100), SST-2 (100), CNN/DailyMail (60), shuffled with seed 42 |
| **Metrics** | BLEU, ROUGE-1/2/L, BERTScore F1, cosine similarity (`all-MiniLM-L6-v2`), task accuracy |
| **Statistics** | One-way ANOVA, eta-squared effect sizes, Pearson and Spearman correlation |

The five prompt types, using the TriviaQA templates:

| Type | Template |
|---|---|
| Lexical | `Answer this question: {q}` |
| Syntactic | `What is the answer to the following: {q}?` |
| Structural | `Question:\n{q}\nAnswer:` |
| Contextual | `As a knowledgeable trivia expert, answer this question accurately: {q}` |
| Specificity | `Provide a concise and precise single-word or short-phrase answer to this trivia question: {q}` |

## Results

Effect of prompt type on each metric, after corrections:

| Metric | F | p | η² | Effect |
|---|---|---|---|---|
| BERTScore F1 | 295.51 | < 0.001 | 0.398 | Large |
| Cosine similarity | 185.78 | < 0.001 | 0.294 | Large |
| BLEU | 30.36 | < 0.001 | 0.064 | Medium |
| ROUGE-L (summarisation) | 2.98 | 0.020 | 0.040 | Small |
| ROUGE-1 (summarisation) | 2.24 | 0.065 | 0.030 | Small |
| ROUGE-2 (summarisation) | 0.51 | 0.726 | 0.007 | Negligible |

BERTScore F1 effect size by task: SST-2 0.970, TriviaQA 0.556, GSM8K 0.525, CNN/DailyMail 0.013.

## Post-submission corrections

I re-checked the pipeline after submitting and found three issues. The original outputs are kept in this repo, and `scripts/corrected_analysis.py` produces the corrected ones.

1. **Failed API calls were scored as answers.** Seven of the 1,800 responses were the string `ERROR`, all in summarisation. Removing them left the main conclusions unchanged, but ROUGE-L moved from p = 0.085 to p = 0.020.
2. **Sentiment accuracy was too generous.** The original check passed any response containing the right label, even if it also contained the wrong one. Scoring the first sentiment word instead removes the perfect score for contextual prompts.
3. **Maths answers had no accuracy score.** I added one using the last number in each response. The 200-token limit cut off many step-by-step answers, so the low contextual score probably reflects truncation rather than weaker reasoning.

| Prompt type | SST-2 original | SST-2 first label | GSM8K last number |
|---|---|---|---|
| Lexical | 0.96 | 0.86 | 0.73 |
| Syntactic | 0.92 | 0.82 | 0.68 |
| Structural | 0.94 | 0.86 | 0.67 |
| Contextual | **1.00** | 0.93 | 0.30 |
| Specificity | 0.92 | 0.92 | 0.62 |

Both new scores are simple text rules, not human labels.

## Limitations

- One model, one template per prompt type for each task, and small samples.
- The same samples are used for all five prompt types, so a repeated-measures test would suit the design better than one-way ANOVA.
- Similarity metrics favour responses that match the reference in length and format.

## Repository

```
notebooks/   01 data, 02 prompts, 03 experiment, 04 metrics, 05 charts
scripts/     corrected_analysis.py
data/        the 360 samples
results/     model responses, scores, original and corrected statistics
figures/     charts from the original analysis
```

CNN/DailyMail article text is left out of the CSV files. Notebook 01 downloads it again.

## Run it

```bash
git clone https://github.com/paridatejan/llm-prompt-sensitivity.git
cd llm-prompt-sensitivity
pip install -r requirements.txt
python scripts/corrected_analysis.py
```

The script uses the saved results, so it needs no API key. To repeat the full experiment, start Jupyter in `notebooks/` and run them in order. Notebook 03 asks for a [Groq API key](https://console.groq.com) and never saves it. It also contains the resume steps I used to work around daily rate limits.

## Author

**Tejan Kumar Parida**, MSc Data Science · [LinkedIn](https://www.linkedin.com/in/tejanparida)
