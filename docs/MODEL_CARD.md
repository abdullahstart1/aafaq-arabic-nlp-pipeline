# Deployed model card

## Components

| Task | Component | Status in repository |
|---|---|---|
| Classification | Fine-tuned `aubmindlab/bert-base-arabertv02` | Weights omitted because the file is approximately 541 MB |
| Label decoding | Ordered JSON label list | Included |
| Question answering | `Qwen/Qwen2.5-0.5B-Instruct` + LoRA | Adapter included; base downloads separately |
| Translation | `openai/gpt-4o-mini` through OpenRouter | External API |

## Intended use

Educational exploration of Arabic question classification, answer generation, and translation. The system is not designed for production decision-making or high-stakes advice.

## Training data

The models were trained or evaluated on the 5,009-row course version of AAFAQ. See [../DATASET.md](../DATASET.md).

## Known risks

- Class imbalance and duplicate questions.
- Hallucinated or generic answers.
- Limited dialect coverage.
- Historical benchmark leakage described in [RESULTS.md](RESULTS.md).
- Dependence on third-party base models and translation services.

## Reproducibility

Adapter configuration, tokenizer files, processed data, and experiment notebooks are included. The classifier should be published on a model host with its commit hash added to `models/README.md` before claiming complete one-command reproduction.
