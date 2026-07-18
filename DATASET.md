# Dataset attribution

This project uses a reduced course copy of the **AAFAQ Dataset**, containing 5,009 Modern Standard Arabic question-answer pairs and 17 domain categories.

## Source

Mariam Essam, Mohanad Deif, Shabbab Ali Algamdi, and Rania Elgohary. *A benchmark Arabic dataset for question classification with AAFAQ taxonomy*. Dryad, 2025. <https://doi.org/10.5061/dryad.9w0vt4brx>

Associated paper: *A Benchmark Arabic Dataset for Arabic Question Classification using AAFAQ Framework*, Scientific Data (2025). <https://www.nature.com/articles/s41597-025-05688-0>

The dataset is not covered by this repository's MIT code license. Users should review and follow the terms published with the original dataset.

## Local schema

| Column | Meaning |
|---|---|
| `QuestionText` | Modern Standard Arabic question |
| `Category` | One of 17 domain labels |
| `Answer` | Reference answer used by QA experiments |

## Processed variants

- `clean_traditional_no_stem.csv`: normalization and stopword removal without stemming.
- `clean_traditional_stemmed.csv`: traditional normalization with ISRI stemming.
- `clean_traditional_stem_no_opr_inter.csv`: stemming without lexical operator conversion.
- `clean_aravec_word2vec.csv`: AraVec-oriented normalization.
- `clean_fasttext.csv`: light normalization that preserves subword information.
- `clean_bert.csv`: minimal diacritic, tatweel, emoji, ligature, and whitespace handling.

## Data quality notes

- The dataset contains repeated and near-repeated questions.
- Split by normalized question groups, not by rows, to prevent leakage.
- Category frequencies are highly imbalanced.
- Generated answers should not be treated as authoritative medical, legal, religious, or financial advice.
