# Experimental results

These tables reproduce the saved outputs found in the original notebooks and presentation. They are useful for understanding the experiment progression, but they predate leakage-safe grouped splitting.

## Classification summary

| Representation | Classifier selected by accuracy | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| TF-IDF, no stemming | Logistic Regression | 0.7675 | 0.7098 | 0.7669 |
| Pre-trained AraVec skip-gram | SVM | 0.7884 | 0.7402 | 0.7874 |
| FastText | SVM | 0.7166 | 0.6602 | 0.7150 |
| AraBERT embeddings | SVM | 0.8084 | 0.7383 | 0.8072 |
| Qwen embeddings | SVM | 0.7395 | 0.6578 | 0.7365 |
| Multilingual E5 embeddings | SVM | 0.8273 | 0.7751 | 0.8263 |
| BGE-M3 embeddings | SVM | 0.7994 | 0.7561 | 0.7986 |
| Fine-tuned AraBERT | Transformer classifier | **0.8423** | **0.7751** | **0.8404** |

The strongest stored traditional-classifier result is E5 with SVM. The fine-tuned AraBERT classifier has the highest saved-run accuracy overall.

## Transformer QA comparison

| Model | Type | SacreBLEU |
|---|---|---:|
| mT5-small + LoRA | Encoder-decoder transformer | 4.0427 |
| Qwen2.5-0.5B-Instruct + LoRA | Decoder-only transformer | **11.4841** |
| AraGPT2-base + LoRA | Decoder-only transformer | 1.2209 |

Qualitative examples in the transformer notebook also show Qwen producing more coherent answers than the stored mT5 and AraGPT2 outputs.

## Custom Seq2Seq comparison

| Encoder | Decoder | NLTK corpus BLEU | Displayed as ×100 |
|---|---|---:|---:|
| TF-IDF | GRU | 0.0371 | 3.71 |
| AraBERT | GRU | 0.0888 | 8.88 |
| BGE-M3 | GRU | **0.0963** | **9.63** |

Do not compare these values directly with SacreBLEU without explicitly normalizing the implementation and tokenization choices.

## Evaluation caveat

The dataset has repeated questions. In the original experiments, row-wise splitting placed some identical questions in multiple subsets. In addition, the fine-tuned classifier used the test subset to select its best checkpoint. A corrected experiment should:

1. Normalize questions before assigning groups.
2. Split groups into train, validation, and test subsets.
3. Tune checkpoints and hyperparameters only on validation data.
4. Evaluate the final frozen model once on the untouched test set.
5. Report per-class metrics, a confusion matrix, macro F1, and confidence intervals.

The machine-readable source for the charts is [../results/metrics.json](../results/metrics.json).
