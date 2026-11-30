# Arabic Fake Reviews Detection

Classifies Arabic product reviews as fake or real using a 1D CNN on bag-of-words features.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-TensorFlow-D00000?logo=keras&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154f5b)
![Last commit](https://img.shields.io/github/last-commit/EyadH01/Arabic-Fake-Reviews-)

## Overview

Fake reviews mislead shoppers and hurt honest sellers, and most detection tools are built for English. This project trains a binary classifier on Arabic reviews, handling Arabic-specific preprocessing before the model sees the text.

## Key features

- Arabic preprocessing: normalization, tokenization, stopword removal, Snowball stemming
- Bag-of-words features with `CountVectorizer` (5,000 features by default)
- 1D CNN (Conv1D → MaxPooling → Dense) for binary classification
- Prints test accuracy after training
- Saves the model (`arabic_fake_review_cnn.h5`) and vectorizer (`vectorizer.pkl`) for reuse

## Tech stack

Python · pandas · NLTK · scikit-learn · Keras / TensorFlow · openpyxl

## Pipeline

```mermaid
flowchart LR
    A[Excel dataset<br/>text, label] --> B[Normalize + tokenize]
    B --> C[Remove stopwords + stem]
    C --> D[CountVectorizer]
    D --> E[1D CNN]
    E --> F[fake / real]
    E --> G[model.h5 + vectorizer.pkl]
```

## Getting started

```bash
git clone https://github.com/EyadH01/Arabic-Fake-Reviews-.git
cd Arabic-Fake-Reviews-
pip install pandas nltk scikit-learn tensorflow openpyxl
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

**Dataset:** an Excel file with `text` and `label` columns (`fake` / `real`), for example the
[AFRD dataset on Kaggle](https://www.kaggle.com/datasets/shathaalturke/afrd-arabic-fake-reviews-detection).
Save it as `Balanced_Data.xlsx` next to the script, then run:

```bash
python "Arabic Fake Reviews Detection.py"
```

Training options (`test_size`, `max_features`, `batch_size`, `epochs`) are arguments of `main()`.

## Results

<!-- TODO: add test accuracy from your run and the dataset size -->

## Project structure

```
Arabic Fake Reviews Detection.py   preprocessing, model, training and saving
```

## Roadmap

<!-- TODO: e.g. compare with AraBERT, add an inference script -->

## Author

[Eyad Harb](https://github.com/EyadH01)
