"""Regenerate dependency-free SVG charts from saved metrics and the dataset."""

import csv
import json
from collections import Counter
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "assets" / "charts"


def horizontal_bars(rows, label_key, value_key, title, axis_label, filename, maximum, color):
    width = 1100
    left = 330
    right = 85
    top = 105
    row_height = 46
    height = top + len(rows) * row_height + 75
    plot_width = width - left - right
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="28" y="42" font-family="Arial,sans-serif" font-size="25" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="28" y="70" font-family="Arial,sans-serif" font-size="14" fill="#64748b">{escape(axis_label)}</text>',
    ]
    for index, row in enumerate(rows):
        y = top + index * row_height
        value = float(row[value_key])
        bar_width = max(1, plot_width * value / maximum)
        label = escape(str(row[label_key]))
        elements.extend(
            [
                f'<text x="{left - 14}" y="{y + 20}" text-anchor="end" font-family="Arial,sans-serif" font-size="15" fill="#334155">{label}</text>',
                f'<rect x="{left}" y="{y}" width="{plot_width}" height="25" rx="4" fill="#e2e8f0"/>',
                f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" height="25" rx="4" fill="{color}"/>',
                f'<text x="{min(left + bar_width + 9, width - 55):.2f}" y="{y + 19}" font-family="Arial,sans-serif" font-size="14" font-weight="700" fill="#0f172a">{value:.2f}</text>',
            ]
        )
    elements.append('</svg>')
    (CHARTS / filename).write_text("\n".join(elements), encoding="utf-8")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))

    classification = [
        {"label": row["representation"], "value": row["accuracy"] * 100}
        for row in metrics["classification"]
    ]
    horizontal_bars(
        classification,
        "label",
        "value",
        "Question classification: saved-run accuracy",
        "Accuracy (%) · historical notebook outputs",
        "classification-accuracy.svg",
        90,
        "#2563eb",
    )

    horizontal_bars(
        [{"label": row["model"], "value": row["bleu"]} for row in metrics["qa_transformers_sacrebleu"]],
        "label",
        "value",
        "Transformer question answering",
        "SacreBLEU",
        "qa-transformer-bleu.svg",
        13,
        "#059669",
    )

    horizontal_bars(
        [
            {"label": f'{row["encoder"]} + {row["decoder"]}', "value": row["bleu"] * 100}
            for row in metrics["qa_seq2seq_nltk_bleu"]
        ],
        "label",
        "value",
        "Custom Seq2Seq comparison",
        "NLTK corpus BLEU × 100",
        "qa-seq2seq-bleu.svg",
        11,
        "#0891b2",
    )

    with (ROOT / "data" / "AAFAQ_Dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        counts = Counter(row["Category"] for row in csv.DictReader(handle))
    distribution = [{"label": label, "value": count} for label, count in counts.most_common()]
    horizontal_bars(
        distribution,
        "label",
        "value",
        "AAFAQ category distribution",
        "Questions",
        "class-distribution.svg",
        max(counts.values()) * 1.08,
        "#7c3aed",
    )
    print(f"Charts written to {CHARTS}")


if __name__ == "__main__":
    main()
