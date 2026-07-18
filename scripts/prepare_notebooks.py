"""Apply publication-safe paths/notes and create the translation notebook."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

PUBLICATION_NOTE = """# Reproducibility note

This notebook preserves the original experiment and its saved outputs for portfolio review. Paths have been changed from machine-specific or Colab-only locations to repository-relative locations.

The stored metrics are **historical**. Duplicate questions were able to cross some original row-wise splits. For final benchmarking, rerun the headline models with normalized-question group splitting, a validation set for model selection, and an untouched test set. See `docs/RESULTS.md` and `docs/LIMITATIONS.md`.
"""

GROUP_SPLIT_CELL = r'''from sklearn.model_selection import GroupShuffleSplit

def grouped_train_val_test_split(frame, group_column="QuestionText", random_state=42):
    """80/10/10 split that keeps normalized duplicate questions together."""
    groups = (
        frame[group_column]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.lower()
    )
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_index, temporary_index = next(outer.split(frame, groups=groups))
    temporary = frame.iloc[temporary_index].reset_index(drop=True)
    temporary_groups = groups.iloc[temporary_index].reset_index(drop=True)
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    validation_index, test_index = next(inner.split(temporary, groups=temporary_groups))
    return (
        frame.iloc[train_index].reset_index(drop=True),
        temporary.iloc[validation_index].reset_index(drop=True),
        temporary.iloc[test_index].reset_index(drop=True),
    )
'''

PATH_REPLACEMENTS = {
    "/content/clean_bert.csv": "../data/clean_bert.csv",
    "/content/clean_traditional_no_stem.csv": "../data/clean_traditional_no_stem.csv",
    "/content/bge_gru_qa_model": "../artifacts/bge_gru_qa_model",
    "/content/seq2seq_bert_encoder_qwen_decoder": "../artifacts/seq2seq_bert_encoder_qwen_decoder",
    "/content/saved_mt5_question_answering_lora": "../artifacts/saved_mt5_question_answering_lora",
    "/content/saved_qwen_question_answering_lora": "../artifacts/saved_qwen_question_answering_lora",
    "./saved_mt5_question_answering_lora": "../artifacts/saved_mt5_question_answering_lora",
    "./saved_qwen_question_answering_lora": "../artifacts/saved_qwen_question_answering_lora",
    "./saved_aragpt2_question_answering_lora": "../artifacts/saved_aragpt2_question_answering_lora",
    "./mt5_question_answering": "../artifacts/mt5_question_answering",
    "./qwen_question_answering": "../artifacts/qwen_question_answering",
    "./gpt_question_answering": "../artifacts/gpt_question_answering",
    "./bert_classifier_output": "../artifacts/bert_classifier_output",
}


def scrub_public_strings(value):
    """Remove machine-specific paths from sources, outputs, and metadata."""
    if isinstance(value, dict):
        return {key: scrub_public_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub_public_strings(item) for item in value]
    if isinstance(value, str):
        value = value.replace("C:\\Users\\User\\Desktop\\3,2\\NLP\\Final\\nlp_env\\", "<local-environment>\\")
        value = value.replace("c:\\Users\\User\\Desktop\\3,2\\NLP\\Final\\nlp_env\\", "<local-environment>\\")
        value = value.replace("/content/", "../artifacts/")
        value = value.replace("force_download=True", "force_download=False")
        return value
    return value


def markdown_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def replace_source(cell, old, new):
    source = "".join(cell.get("source", []))
    if old in source:
        cell["source"] = source.replace(old, new).splitlines(keepends=True)


def prepare_existing(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if not notebook["cells"] or "# Reproducibility note" not in "".join(notebook["cells"][0].get("source", [])):
        notebook["cells"].insert(0, markdown_cell(PUBLICATION_NOTE))

    for cell in notebook["cells"]:
        for old, new in PATH_REPLACEMENTS.items():
            replace_source(cell, old, new)
        replace_source(cell, 'new_df.to_csv(f"{name}.csv", index=False)', 'new_df.to_csv(f"../data/{name}.csv", index=False)')
        replace_source(cell, 'Word2Vec.load("full_grams_sg_300_wiki.mdl")', 'Word2Vec.load("../models/full_grams_sg_300_wiki.mdl")')
        replace_source(cell, 'Word2Vec.load("full_grams_cbow_300_wiki.mdl")', 'Word2Vec.load("../models/full_grams_cbow_300_wiki.mdl")')
        replace_source(cell, 'fasttext.load_model("cc.ar.300.bin")', 'fasttext.load_model("../models/cc.ar.300.bin")')
        source = "".join(cell.get("source", [])).lstrip()
        if source.startswith("!pip install") or source.startswith("!zip -r"):
            cell["outputs"] = []
            cell["execution_count"] = None

    if path.name == "02_classification.ipynb":
        has_group_helper = any(
            "def grouped_train_val_test_split" in "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )
        if not has_group_helper:
            notebook["cells"].insert(1, markdown_cell("## Leakage-safe split helper\n\nUse this grouped split for rerunning headline models. Historical outputs below came from the original row-wise experiments.\n"))
            notebook["cells"].insert(2, code_cell(GROUP_SPLIT_CELL))
        for cell in notebook["cells"]:
            source = "".join(cell.get("source", []))
            if source.startswith("df_bert = pd.read_csv"):
                cell["source"] = 'df_bert = pd.read_csv("../data/clean_bert.csv")\n'.splitlines(keepends=True)
            elif source.startswith("X_train, X_test, y_train, y_test = train_test_split(") and "df_bert[text_col]" in source:
                replacement = '''train_frame, validation_frame, test_frame = grouped_train_val_test_split(df_bert)\n\nX_train = train_frame[text_col]\ny_train = label_encoder.transform(train_frame[label_col])\nX_validation = validation_frame[text_col]\ny_validation = label_encoder.transform(validation_frame[label_col])\nX_test = test_frame[text_col]\ny_test = label_encoder.transform(test_frame[label_col])\n'''
                cell["source"] = replacement.splitlines(keepends=True)
            elif source.startswith("def bert_models_neural_rep"):
                replacement = '''def bert_models_neural_rep(X_train, X_validation, X_test, y_train, y_validation, y_test, tokenizer, classifier):
    train_encodings = get_neural_tokens_seq(X_train, tokenizer)
    validation_encodings = get_neural_tokens_seq(X_validation, tokenizer)
    test_encodings = get_neural_tokens_seq(X_test, tokenizer)

    def make_dataset(encodings, labels):
        return Dataset.from_dict({
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "labels": labels.tolist(),
        })

    train_dataset = make_dataset(train_encodings, y_train)
    validation_dataset = make_dataset(validation_encodings, y_validation)
    test_dataset = make_dataset(test_encodings, y_test)
    training_args = TrainingArguments(
        output_dir="../artifacts/bert_classifier_output",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1.5e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.05,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=3,
        seed=42,
    )
    trainer = Trainer(
        model=classifier,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    predictions = trainer.predict(test_dataset)
    y_pred = torch.argmax(torch.tensor(predictions.predictions), dim=1)
    metrics = evaluate_model(y_test, y_pred)
    return pd.DataFrame(metrics, index=[0]), trainer
'''
                cell["source"] = replacement.splitlines(keepends=True)
            elif source.startswith("metrics_df, trainer_bert_rep = bert_models_neural_rep"):
                replacement = '''metrics_df, trainer_bert_rep = bert_models_neural_rep(
    X_train, X_validation, X_test,
    y_train, y_validation, y_test,
    bert_tokenizer, bert_classifier,
)
metrics_df
'''
                cell["source"] = replacement.splitlines(keepends=True)
            elif "from google.colab import files" in source:
                replacement = '''import os

best_model_dir = "../artifacts/best_arabert_classifier_bert_emb"
os.makedirs(best_model_dir, exist_ok=True)
trainer_bert_rep.save_model(best_model_dir)
bert_tokenizer.save_pretrained(best_model_dir)
print("Saved model to", best_model_dir)
'''
                cell["source"] = replacement.splitlines(keepends=True)
                cell["outputs"] = []
            elif source.startswith("# Download zip file"):
                cell["cell_type"] = "markdown"
                cell.pop("execution_count", None)
                cell.pop("outputs", None)
                cell["source"] = ["Model binaries are intentionally published through a dedicated model host rather than embedded in Git history.\n"]

    if path.name == "05_qa_transformers.ipynb":
        has_group_helper = any(
            "def grouped_train_val_test_split" in "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )
        if not has_group_helper:
            notebook["cells"].insert(1, markdown_cell("## Leakage-safe split helper\n\nThe split below keeps normalized duplicate questions in one subset. Stored outputs later in the notebook remain from the original run.\n"))
            notebook["cells"].insert(2, code_cell(GROUP_SPLIT_CELL))
        for cell in notebook["cells"]:
            source = "".join(cell.get("source", []))
            if source.startswith("# 80% train, 20% temp"):
                replacement = '''train_df, val_df, test_df = grouped_train_val_test_split(
    df,
    group_column=QUESTION_COL,
    random_state=42,
)

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
test_dataset = Dataset.from_pandas(test_df)

print("Train size:", len(train_dataset))
print("Validation size:", len(val_dataset))
print("Test size:", len(test_dataset))
'''
                cell["source"] = replacement.splitlines(keepends=True)

    notebook = scrub_public_strings(notebook)
    notebook.setdefault("metadata", {}).setdefault("kernelspec", {})["display_name"] = "Python 3"
    notebook["metadata"]["kernelspec"]["name"] = "python3"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


def create_translation_notebook():
    cells = [
        markdown_cell("""# Arabic-to-English machine translation

This notebook documents the translation component used by the Flask interface. It uses an OpenAI-compatible API through OpenRouter and reads credentials from the environment. No key is stored in the notebook.
"""),
        markdown_cell("""## Setup

Create an OpenRouter key, set `OPENROUTER_API_KEY` in the environment, and never paste the value into a notebook cell that will be committed.
"""),
        code_cell('''import os
from openai import OpenAI

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise RuntimeError("Set OPENROUTER_API_KEY before running this notebook.")

client = OpenAI(
    base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    api_key=api_key,
    timeout=30.0,
    max_retries=2,
)
'''),
        code_cell('''def translate_arabic_to_english(text, model="openai/gpt-4o-mini"):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Translate Modern Standard Arabic into natural English. "
                    "Preserve meaning and return only the translation."
                ),
            },
            {"role": "user", "content": str(text).strip()},
        ],
        temperature=0.0,
        max_tokens=1000,
    )
    return response.choices[0].message.content.strip()
'''),
        markdown_cell("""## Example

The example is intentionally left unexecuted in the public notebook because it calls a paid external service.
"""),
        code_cell('''question = "ما أهمية الزراعة في الأردن؟"
answer = "تكمن أهمية الزراعة في توفير الغذاء وتعزيز النمو الاقتصادي وحماية البيئة."

print("Question:", translate_arabic_to_english(question))
print("Answer:", translate_arabic_to_english(answer))
'''),
        markdown_cell("""## Design and safety notes

- Credentials remain outside source control.
- Deterministic temperature is used for stable demonstrations.
- The client has a timeout and limited retries.
- Translation is performed separately for the user question and generated answer.
- API output should be reviewed before high-stakes use.
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NOTEBOOKS / "06_machine_translation.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def main():
    for path in sorted(NOTEBOOKS.glob("0[1-5]_*.ipynb")):
        prepare_existing(path)
    create_translation_notebook()
    print("Prepared public notebooks.")


if __name__ == "__main__":
    main()
