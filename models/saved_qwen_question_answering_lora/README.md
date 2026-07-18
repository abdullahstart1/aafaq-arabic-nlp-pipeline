---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
- ar
license: apache-2.0
tags:
- lora
- arabic
- question-answering
---

# AAFAQ Qwen question-answering adapter

A LoRA adapter trained for Arabic answer generation using the 5,009-row course version of the AAFAQ question-answer dataset.

## Base model

`Qwen/Qwen2.5-0.5B-Instruct`

## Intended use

Educational Arabic NLP experiments and the demonstration Flask application in this repository. It is not suitable for high-stakes advice.

## Prompt format

```text
السؤال: {question}
الإجابة:
```

## Training configuration

- PEFT method: LoRA
- Rank: 8
- Target modules: `q_proj`, `v_proj`
- Task type: causal language modeling

The original causal-LM experiment optimized the complete prompt-and-answer sequence. A future rerun should mask prompt tokens and compute loss only on answer tokens.

## Evaluation

The saved experiment obtained SacreBLEU 11.48 on 150 examples and outperformed the saved mT5 and AraGPT2 runs. This value predates grouped duplicate-safe splitting and should be treated as historical. See `../../docs/RESULTS.md`.

## Limitations

- May generate incorrect, generic, or hallucinated answers.
- Trained on Modern Standard Arabic and may be unreliable for dialects.
- Historical evaluation contains duplicate-question leakage.
- Inherits the limitations and license requirements of the base model.
