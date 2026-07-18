# AAFAQ Arabic NLP Pipeline

An end-to-end Arabic NLP project that classifies Modern Standard Arabic questions, generates answers with a LoRA-adapted Qwen model, and translates questions and answers into English through an external API.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask)
![Transformers](https://img.shields.io/badge/Transformers-Hugging%20Face-FFD21E)
![License](https://img.shields.io/badge/Code%20license-MIT-22c55e)

## Application demo

| Ask a question | Inspect the complete result |
|---|---|
| ![AAFAQ application home](assets/screenshots/home.png) | ![Classification, generated answer, and translation](assets/screenshots/result.png) |

The interface combines three independently trained or configured components:

- **Question classification:** fine-tuned AraBERT with 17 domain labels.
- **Question answering:** Qwen2.5-0.5B-Instruct with a project-trained LoRA adapter.
- **Translation:** Arabic-to-English translation through OpenRouter.

```mermaid
flowchart LR
    Q["Arabic question"] --> P["Light Arabic preprocessing"]
    P --> C["Fine-tuned AraBERT classifier"]
    P --> A["Qwen + LoRA answer generation"]
    Q --> T1["Translation API"]
    A --> T2["Translation API"]
    C --> UI["Flask result page"]
    A --> UI
    T1 --> UI
    T2 --> UI
```

The complete project walkthrough, experiment comparisons, and application results are available in the [AAFAQ NLP project presentation](AAFAQ-NLP-Project-Presentation.pptx). A short presentation guide is available in [docs/PRESENTATION.md](docs/PRESENTATION.md).

## Experimental highlights

> [!IMPORTANT]
> These figures reproduce the saved outputs from the original experiment notebooks. The original row-wise split allowed some duplicated questions to cross split boundaries. The public notebooks now document grouped splitting, but the expensive models have not yet been retrained with that correction. Treat these numbers as historical experiment results, not final leakage-free benchmarks.

### Classification

![Classification accuracy comparison](assets/charts/classification-accuracy.svg)

| Representation | Best evaluated classifier | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| TF-IDF without stemming | Logistic Regression | 76.75% | 70.98% | 76.69% |
| Pre-trained AraVec skip-gram | SVM | 78.84% | 74.02% | 78.74% |
| AraBERT embeddings | SVM | 80.84% | 73.83% | 80.72% |
| E5 embeddings | SVM | 82.73% | 77.51% | 82.63% |
| Fine-tuned AraBERT | Transformer classifier | **84.23%** | **77.51%** | **84.04%** |

### Question answering

![Transformer QA BLEU comparison](assets/charts/qa-transformer-bleu.svg)

| Model | Architecture | SacreBLEU |
|---|---|---:|
| mT5-small + LoRA | Encoder-decoder | 4.04 |
| Qwen2.5-0.5B-Instruct + LoRA | Decoder-only | **11.48** |
| AraGPT2-base + LoRA | Decoder-only | 1.22 |

The custom Seq2Seq experiments are reported separately because they use NLTK corpus BLEU on a 0–1 scale rather than SacreBLEU.

![Custom Seq2Seq BLEU comparison](assets/charts/qa-seq2seq-bleu.svg)

Detailed tables and metric provenance are in [docs/RESULTS.md](docs/RESULTS.md) and [results/metrics.json](results/metrics.json).

## Dataset

The project uses 5,009 Modern Standard Arabic questions from the AAFAQ benchmark. The local course version contains question text, a category, and an answer. The project generates six preprocessed variants for traditional representations, AraVec, FastText, and transformer models.

![AAFAQ class distribution](assets/charts/class-distribution.svg)

See [DATASET.md](DATASET.md) for attribution, schema, preprocessing variants, and responsible-use notes.

## Repository map

```text
├── app.py                         Flask entry point
├── functions.py                   Secure, lazy-loading inference pipeline
├── notebooks/                     Preprocessing, classification, QA, translation
├── data/                          Original course dataset and processed variants
├── models/                        Compact LoRA adapter and artifact instructions
├── assets/                        App screenshots and reproducible SVG charts
├── results/metrics.json           Machine-readable saved-run results
├── scripts/                       Chart, model-download, and repository checks
├── templates/                     Accessible Flask templates with Arabic RTL support
├── tests/                         Lightweight unit and route tests
└── docs/                          Methodology, results, limitations, and model card
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install the application dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For notebook reproduction:

```bash
pip install -r requirements-notebooks.txt
```

## Model setup

The compact Qwen LoRA adapter and label encoder are included. The fine-tuned AraBERT classifier is intentionally excluded because its weight file is approximately 541 MB.

Download the classifier from your model host:

```bash
python scripts/download_classifier.py YOUR_HUGGING_FACE_REPOSITORY
```

Until the classifier is uploaded, you can copy the original local folder to:

```text
models/best_arabert_classifier_bert_emb/
```

The Qwen base model is downloaded automatically from Hugging Face on first use. See [models/README.md](models/README.md) for the expected artifact layout.

## Configuration

Copy `.env.example` to `.env`, then set your own OpenRouter key:

```text
OPENROUTER_API_KEY=your_key_here
```

`.env` is ignored by Git. Never commit real credentials.

PowerShell users can load the key for the current terminal with:

```powershell
$env:OPENROUTER_API_KEY="your_key_here"
```

## Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` and enter an Arabic question.

## Notebook index

| Notebook | Purpose |
|---|---|
| [01_preprocessing.ipynb](notebooks/01_preprocessing.ipynb) | Arabic preprocessing variants and processed CSV generation |
| [02_classification.ipynb](notebooks/02_classification.ipynb) | Traditional classifiers, neural sequence models, embeddings, and AraBERT |
| [03_qa_seq2seq_embeddings.ipynb](notebooks/03_qa_seq2seq_embeddings.ipynb) | TF-IDF/AraBERT/BGE encoders with RNN, GRU, and LSTM decoders |
| [04_qa_bert_qwen_hybrid.ipynb](notebooks/04_qa_bert_qwen_hybrid.ipynb) | BERT encoder with Qwen token embeddings and a custom GRU decoder |
| [05_qa_transformers.ipynb](notebooks/05_qa_transformers.ipynb) | mT5, Qwen, and AraGPT2 LoRA comparison |
| [06_machine_translation.ipynb](notebooks/06_machine_translation.ipynb) | Secure OpenRouter translation integration |

## Reproduce charts and run checks

```bash
python scripts/generate_charts.py
python scripts/check_public_repo.py
python -m unittest discover -s tests
```

## Limitations

- Historical saved-run metrics include duplicate-question leakage and need a grouped-split rerun.
- The 17 classes are imbalanced; the smallest class has only nine examples.
- BLEU is limited for evaluating valid non-identical generated answers.
- The application requires substantial memory to load AraBERT and Qwen together.
- Translation depends on a paid third-party API and network availability.

More detail is available in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Citation and license

The project code is released under the [MIT License](LICENSE). The AAFAQ dataset is a separate work and must be cited according to its original terms; see [DATASET.md](DATASET.md). A repository citation template is provided in [CITATION.cff](CITATION.cff).
