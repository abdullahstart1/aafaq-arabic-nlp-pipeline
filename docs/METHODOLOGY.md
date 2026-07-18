# Methodology

## Pipeline

The project addresses three tasks for Modern Standard Arabic questions:

1. Predict one of 17 question-domain categories.
2. Generate an Arabic answer.
3. Translate both the question and answer into English.

## Preprocessing

Six preprocessing variants were designed around the needs of each representation family. Traditional sparse models use stronger normalization, tokenization, stopword removal, and optional stemming. AraVec and FastText variants preserve information expected by their pre-trained vocabularies. Transformer inputs receive only light cleaning so contextual models retain surface information.

## Classification experiments

The notebook compares:

- TF-IDF with SVM, logistic regression, and Gaussian Naive Bayes.
- Pre-trained and locally trained AraVec skip-gram/CBOW representations.
- FastText subword representations.
- AraBERT, Qwen, E5, and BGE contextual embeddings with traditional classifiers.
- Recurrent neural classifiers.
- End-to-end fine-tuning of AraBERT.

Accuracy alone is insufficient because the label distribution is imbalanced. Macro F1 and per-class behavior should drive model selection alongside accuracy.

## Question-answering experiments

Two families are explored:

- Custom Seq2Seq networks combining TF-IDF or transformer encoder representations with RNN, GRU, and LSTM decoders.
- LoRA adaptation of mT5-small, Qwen2.5-0.5B-Instruct, and AraGPT2-base.

The deployed QA model is the Qwen LoRA adapter because it produced the strongest stored quantitative and qualitative results.

## Translation

Translation uses a constrained system message and an external OpenAI-compatible endpoint through OpenRouter. Credentials are read only from the environment. The app sets a timeout, retries transient failures, and does not log the API key.

## Correct split protocol

The public notebooks include a grouped split helper. Normalized `QuestionText` values define groups so duplicates cannot cross subset boundaries. The intended protocol is 80% train, 10% validation, and 10% test, with the test set untouched until final evaluation.
