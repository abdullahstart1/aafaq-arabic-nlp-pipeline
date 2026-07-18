"""Lazy-loading inference functions for the public Flask application."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import emoji
import torch
from peft import PeftModel
from pyarabic import araby
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    # Environment variables can still be provided by the shell or deployment platform.
    pass


def _project_path(environment_name: str, default: str) -> Path:
    configured = Path(os.getenv(environment_name, default)).expanduser()
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


CLASSIFIER_MODEL_PATH = _project_path(
    "CLASSIFIER_MODEL_PATH", "models/best_arabert_classifier_bert_emb"
)
QWEN_ADAPTER_PATH = _project_path(
    "QWEN_ADAPTER_PATH", "models/saved_qwen_question_answering_lora"
)
LABELS_PATH = _project_path("LABELS_PATH", "models/label_classes.json")


class ModelConfigurationError(RuntimeError):
    """Raised when a required local trained artifact is unavailable."""


def preprocess_bert(text: str) -> str:
    """Apply the light Arabic normalization used during AraBERT training."""
    normalized = emoji.replace_emoji(str(text), replace=" ")
    ligatures = {
        "\ufdfd": " بسم الله الرحمن الرحيم ",
        "\ufdfa": " صلى الله عليه وسلم ",
        "\ufdf2": " الله ",
        "\ufdfb": " جل جلاله ",
        "\ufdf4": " محمد ",
    }
    for symbol, replacement in ligatures.items():
        normalized = normalized.replace(symbol, replacement)
    normalized = araby.strip_tashkeel(normalized)
    normalized = araby.strip_tatweel(normalized)
    return re.sub(r"\s+", " ", normalized).strip()


@lru_cache(maxsize=1)
def _load_classifier():
    if not CLASSIFIER_MODEL_PATH.is_dir():
        raise ModelConfigurationError(
            "AraBERT classifier weights are not installed. See models/README.md."
        )
    if not LABELS_PATH.is_file():
        raise ModelConfigurationError("The classification label mapping is missing.")

    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER_MODEL_PATH, local_files_only=True
    ).to(DEVICE)
    model.eval()
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return tokenizer, model, labels


@lru_cache(maxsize=1)
def _load_qa_model():
    if not QWEN_ADAPTER_PATH.is_dir():
        raise ModelConfigurationError("The Qwen LoRA adapter is missing.")

    base_model_name = os.getenv("QWEN_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    model = PeftModel.from_pretrained(base_model, QWEN_ADAPTER_PATH).to(DEVICE)
    model.eval()
    return tokenizer, model


def classify_text(text: str) -> dict:
    tokenizer, model, labels = _load_classifier()
    inputs = tokenizer(
        [preprocess_bert(text)],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    inputs = {name: tensor.to(DEVICE) for name, tensor in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits

    predicted_id = int(logits.argmax(dim=1).item())
    probability = float(torch.softmax(logits, dim=1)[0, predicted_id].item())
    label = labels[predicted_id]
    return {"predicted_class": label, "confidence": probability}


def answer_question(question: str, max_new_tokens: int = 80) -> str:
    tokenizer, model = _load_qa_model()
    prompt = f"السؤال: {preprocess_bert(question)}\nالإجابة:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(DEVICE)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return answer or "لم يتم إنشاء إجابة."


def generate_translation(text: str) -> str:
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ModelConfigurationError(
            "OPENROUTER_API_KEY is not configured. Copy .env.example to .env."
        )

    client = OpenAI(
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=api_key,
        timeout=30.0,
        max_retries=2,
    )
    response = client.chat.completions.create(
        model=os.getenv("TRANSLATION_MODEL", "openai/gpt-4o-mini"),
        messages=[
            {
                "role": "system",
                "content": (
                    "Translate Modern Standard Arabic into natural English. "
                    "Preserve meaning and return only the translation."
                ),
            },
            {"role": "user", "content": preprocess_bert(text)},
        ],
        max_tokens=1000,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()
