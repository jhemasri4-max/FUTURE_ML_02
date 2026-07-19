import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Ensure NLTK resources are downloaded
def download_nltk_resources():
    resources = ['stopwords', 'wordnet', 'omw-1.4', 'punkt']
    for resource in resources:
        try:
            nltk.data.find(f'corpora/{resource}' if resource != 'punkt' else f'tokenizers/{resource}')
        except LookupError:
            logging.info(f"Downloading NLTK resource: {resource}")
            nltk.download(resource, quiet=True)

try:
    download_nltk_resources()
    STOPWORDS = set(stopwords.words('english'))
    LEMMATIZER = WordNetLemmatizer()
except Exception as e:
    logging.warning(f"NLTK download failed, using fallback cleaning method. Error: {e}")
    STOPWORDS = set()
    LEMMATIZER = None

def clean_text(text):
    """
    Cleans support ticket text:
    1. Converts to lowercase
    2. Removes special characters, HTML tags, punctuation, and numbers
    3. Removes stopwords
    4. Applies lemmatization
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # Remove HTML-like strings or placeholders like {product_purchased}
    text = re.sub(r'\{.*?\}', '', text)
    
    # 2. Keep only letters and spaces (remove digits and punctuation)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 3. Tokenize by whitespace
    tokens = text.split()
    
    # 4. Remove stopwords & 5. Lemmatize
    cleaned_tokens = []
    for token in tokens:
        if token not in STOPWORDS and len(token) > 2: # filter out very short terms
            if LEMMATIZER:
                token = LEMMATIZER.lemmatize(token)
            cleaned_tokens.append(token)
            
    return " ".join(cleaned_tokens)

def preprocess_dataframe(df, text_column):
    """Applies clean_text on a dataframe column and returns cleaned series."""
    logging.info(f"Preprocessing text column '{text_column}'...")
    # Fill NaN with empty string
    temp_series = df[text_column].fillna("").astype(str)
    
    # Apply clean_text
    cleaned_series = temp_series.apply(clean_text)
    
    logging.info("Preprocessing complete.")
    return cleaned_series
