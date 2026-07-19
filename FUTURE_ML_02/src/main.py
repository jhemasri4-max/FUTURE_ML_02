import os
import argparse
import joblib
import pandas as pd
import numpy as np
import logging

from sklearn.model_selection import train_test_split

# Import modules from src
from utils import load_data, detect_columns
from preprocessing import preprocess_dataframe
from features import train_tfidf
from priority import assign_priorities
from eda import plot_category_distribution, plot_priority_distribution
from models import train_and_evaluate_models

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_pipeline(data_path, plots_dir, output_dir):
    """Orchestrates the support ticket classification and analysis pipeline."""
    logging.info("Starting Support Ticket Classification System Pipeline...")
    
    # 1. Load Data
    df = load_data(data_path)
    
    # 2. Automatically Identify Text and Category/Target columns
    text_col, target_col = detect_columns(df)
    
    if not text_col or not target_col:
        logging.error("Failed to automatically detect text or target column. Exiting pipeline.")
        return
        
    logging.info(f"Target category column is: '{target_col}'")
    logging.info(f"Text support ticket column is: '{text_col}'")
    
    # Drop rows where target or text columns are missing
    original_size = len(df)
    df = df.dropna(subset=[text_col, target_col])
    dropped_size = original_size - len(df)
    if dropped_size > 0:
        logging.info(f"Dropped {dropped_size} rows with missing values in text or target columns.")
    
    # 3. Clean Text Data
    df['cleaned_text'] = preprocess_dataframe(df, text_col)
    
    # 4. Assign Ticket Priorities using Logical Rules
    df['assigned_priority'] = assign_priorities(df, text_col)
    
    # 5. Exploratory Data Analysis & Plots
    logging.info("Generating Exploratory Data Analysis plots...")
    plot_category_distribution(df, target_col, plots_dir)
    plot_priority_distribution(df['assigned_priority'], plots_dir)
    
    # 6. Train-Test Split (Stratified to maintain class distributions)
    logging.info("Splitting dataset into train and test sets (80/20 split)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], 
        df[target_col], 
        test_size=0.2, 
        stratify=df[target_col], 
        random_state=42
    )
    logging.info(f"Train set size: {len(X_train)} | Test set size: {len(X_test)}")
    
    # 7. Convert Text to Numerical Features using TF-IDF Vectorizer
    logging.info("Transforming text to numerical TF-IDF feature matrices...")
    X_train_tfidf, tfidf_vectorizer = train_tfidf(X_train, max_features=5000, ngram_range=(1, 2))
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    
    # Save the TF-IDF Vectorizer
    os.makedirs(output_dir, exist_ok=True)
    vectorizer_path = os.path.join(output_dir, "tfidf_vectorizer.joblib")
    joblib.dump(tfidf_vectorizer, vectorizer_path)
    logging.info(f"TF-IDF Vectorizer saved to {vectorizer_path}")
    
    # 8. Train and Compare Classification Models
    class_names = sorted(df[target_col].unique().tolist())
    logging.info(f"Class categories ({len(class_names)}): {class_names}")
    
    best_model, best_name, comparison_df = train_and_evaluate_models(
        X_train_tfidf, 
        X_test_tfidf, 
        y_train, 
        y_test, 
        class_names, 
        plots_dir
    )
    
    # Copy best model to output_dir if needed
    src_best_path = os.path.join(plots_dir, "best_model.joblib")
    dest_best_path = os.path.join(output_dir, "best_model.joblib")
    if os.path.exists(src_best_path):
        import shutil
        shutil.copy2(src_best_path, dest_best_path)
        logging.info(f"Best model copied to deployable path: {dest_best_path}")
        
    logging.info("Pipeline executed successfully and all artifacts saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Support Ticket Classification System")
    parser.add_argument("--data_path", type=str, default="data/customer_support_tickets.csv", help="Path to raw customer support dataset")
    parser.add_argument("--plots_dir", type=str, default="plots", help="Directory to save generated plots")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save serialized models")
    args = parser.parse_args()
    
    run_pipeline(args.data_path, args.plots_dir, args.output_dir)
