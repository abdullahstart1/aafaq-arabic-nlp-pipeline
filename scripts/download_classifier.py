"""Download the omitted fine-tuned AraBERT classifier from Hugging Face."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = ROOT / "models" / "best_arabert_classifier_bert_emb"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id", help="Hugging Face model repository, for example owner/model")
    parser.add_argument("--revision", default="main", help="Branch, tag, or commit hash")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()

    args.target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=args.target,
        allow_patterns=["*.json", "*.safetensors", "tokenizer.*", "vocab.*"],
    )
    print(f"Classifier downloaded to {args.target.resolve()}")


if __name__ == "__main__":
    main()
