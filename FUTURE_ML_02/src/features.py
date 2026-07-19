from sklearn.feature_extraction.text import TfidfVectorizer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_tfidf(train_text, max_features=5000, ngram_range=(1, 2)):
    """
    Initializes and fits a TF-IDF Vectorizer on train_text.
    
    Parameters:
    - train_text: Iterable of preprocessed text strings.
    - max_features: Maximum number of features to extract.
    - ngram_range: The range of n-values for different n-grams to be extracted.
    
    Returns:
    - X_train_tfidf: TF-IDF feature matrix.
    - vectorizer: The fitted TfidfVectorizer object.
    """
    logging.info(f"Fitting TF-IDF Vectorizer with max_features={max_features}, ngram_range={ngram_range}")
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train_tfidf = vectorizer.fit_transform(train_text)
    logging.info(f"TF-IDF matrix shape: {X_train_tfidf.shape}")
    return X_train_tfidf, vectorizer

def transform_tfidf(text, vectorizer):
    """Transforms new text using a pre-fitted TF-IDF Vectorizer."""
    return vectorizer.transform(text)
