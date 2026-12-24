# Sentiment classification on IMDB reviews

Which classifier works best with the same TF-IDF features? Logistic regression had the highest validation macro F1. After refitting on training and validation reviews, it classified **8,918 of 9,916 test reviews correctly (89.94%)**.

[Run summary](results/metrics.json) · [Notebook](notebooks/imdb_sentiment.ipynb) · [Training code](src/train.py) · [Licence](LICENSE)

## Model selection

The input is a CSV of 50,000 [IMDB movie reviews](https://ai.stanford.edu/~amaas/data/sentiment/). Normalisation removes markup and URLs, lowercases text and collapses whitespace. Empty text and conflicting labels are excluded. Keeping one copy of each normalised review leaves 49,578 examples.

A stratified split with seed `20261224` assigned 29,746 reviews to training, 9,916 to validation and 9,916 to testing. The vectoriser learned up to 5,000 unigrams and bigrams from the training reviews. Times below measure just the classifier fit on that machine.

| Classifier | Validation accuracy | Validation macro F1 | Fit time (s) |
| --- | ---: | ---: | ---: |
| Logistic regression | 89.34% | 0.8934 | 2.511 |
| Linear SVM | 88.45% | 0.8845 | 4.563 |
| Multinomial naive Bayes | 85.53% | 0.8553 | 0.050 |
| Random forest | 85.09% | 0.8509 | 136.903 |

## Test results

Only the selected model was evaluated on this test split. Its macro F1 was **0.8993**. The most frequent error was calling a negative review positive.

| Actual label | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Negative | 4,402 | 537 |
| Positive | 461 | 4,516 |

This run uses a new split of an existing corpus. Some reviews may have appeared in earlier experiments. These scores describe this split and do not establish performance on another source of reviews. The [previous notebook](https://github.com/codemage05/Sentiment-Analysis-of-Movie-Reviews-using-SVM/blob/5ba600ed766c332f184c9c713bacc3ac1c3e1521/notebooks/Copy%20of%20sentiment_analysis_svm.ipynb) and files in `models/` belong to the older SVM experiment. The current pipeline trains from scratch.

## Reproduce the comparison

From the repository root with Python 3.12, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
curl -fL 'https://raw.githubusercontent.com/codemage05/EDA_Project/d10773011254adc91d6c9eb23bc7e9ef51c68c9f/Dataset/IMDB%20Dataset.csv' -o data/raw/movie_reviews.csv
echo 'dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2  data/raw/movie_reviews.csv' | sha256sum -c -
python -m unittest discover -s tests
python -m src.train --save-model
```

The training command writes `results/metrics.json` and a local `results/selected.joblib`. To inspect the saved results without training, install Jupyter with `python -m pip install notebook` and run `jupyter notebook notebooks/imdb_sentiment.ipynb`.
