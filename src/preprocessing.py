"""Offline text cleaning shared by training and the example notebook."""
import html
import re


def preprocess_text(text):
    """Normalise case, markup and spacing. Keep negation words like 'not'."""
    text = re.sub(r"<[^>]+>", " ", html.unescape(text.lower()))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return " ".join(text.split())
