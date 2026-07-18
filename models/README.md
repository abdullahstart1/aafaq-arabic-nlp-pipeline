# Model artifacts

Large weights are intentionally kept out of Git history.

## Included

- `label_classes.json`: transparent mapping between classifier IDs and 17 Arabic labels.
- `saved_qwen_question_answering_lora/`: compact Qwen LoRA configuration and weights.

The adapter expects the base model and tokenizer recorded in `adapter_config.json`:

```text
Qwen/Qwen2.5-0.5B-Instruct
```

## Required classifier layout

Download or copy the trained AraBERT classifier into:

```text
models/best_arabert_classifier_bert_emb/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

To download a published Hugging Face repository:

```bash
python scripts/download_classifier.py OWNER/MODEL_REPOSITORY
```

## Deliberately excluded

- Fine-tuned AraBERT `model.safetensors` (~541 MB).
- FastText `cc.ar.300.bin` (~7.2 GB).
- AraVec model arrays (~3.2 GB combined).
- Keras experiment archives and duplicate ZIP files.

These artifacts should be hosted on Hugging Face or another dedicated model store, with checksums and immutable revisions documented here.
