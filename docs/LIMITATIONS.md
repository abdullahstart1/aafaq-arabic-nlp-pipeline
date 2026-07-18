# Limitations and responsible use

## Experimental validity

- Saved outputs are historical and include duplicate-question leakage.
- The fine-tuned classifier selected a checkpoint using the same subset later reported as test data.
- Several neural experiments use stochastic training or decoding without complete seed control.
- Some notebooks were run in Google Colab while others were run locally, so environment differences may affect reproduction.

## Dataset

- Category counts range from 9 to 765 examples.
- Duplicate and near-duplicate questions can distort randomly split evaluations.
- The dataset represents Modern Standard Arabic and may not transfer reliably to dialects.
- Some answers are subjective or domain-sensitive.

## Metrics

- Accuracy hides minority-class failures.
- BLEU penalizes semantically valid answers that differ lexically from the single reference.
- The notebooks contain both NLTK corpus BLEU and SacreBLEU; their scales and tokenization are not directly interchangeable.

## Deployment

- Loading AraBERT and Qwen together requires significant memory.
- The Qwen base model downloads from Hugging Face on first run.
- Translation requires network access, an OpenRouter account, and may incur usage costs.
- Generated text may be incorrect or hallucinated and must not be used as professional advice.

## Recommended next work

1. Retrain every headline model using grouped splits.
2. Add stratified group allocation for classification labels.
3. Report confidence intervals and a confusion matrix.
4. Add ROUGE, BERTScore, and human evaluation for answer generation.
5. Mask prompt tokens during causal-LM training so loss focuses on answer tokens.
6. Publish model cards and immutable model revisions on a dedicated model host.
