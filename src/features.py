from sklearn.feature_extraction.text import TfidfVectorizer


def get_vectorizer(max_features=5000):
    return TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                           min_df=2, max_df=0.8)
