import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(file_path):
    """Loads support ticket data from CSV file."""
    logging.info(f"Loading data from {file_path}")
    try:
        df = pd.read_csv(file_path)
        logging.info(f"Successfully loaded dataset with shape: {df.shape}")
        return df
    except Exception as e:
        logging.error(f"Error loading file: {e}")
        raise e

def detect_columns(df):
    """
    Automatically detects the support ticket text column and the category (target) column.
    
    Heuristics:
    - Text column: The object/string column with the longest average string length,
      excluding metadata columns like ID, Name, Email, Gender, etc.
    - Category column: The object/string column with a small cardinality (between 2 and 15)
      that is likely to represent the classification target, prioritizing columns 
      containing 'type', 'category', 'class', or 'subject' in their name.
    """
    logging.info("Automatically detecting text and category columns...")
    
    # Exclude typical metadata columns from being text or category
    exclude_keywords = ['id', 'email', 'name', 'gender', 'age', 'time', 'date', 'status', 'resolution', 'satisfaction', 'channel']
    
    string_cols = []
    for col in df.columns:
        # Check if the column is object type or has string values
        if df[col].dtype == 'object' or df[col].dtype == 'string':
            # Check if column name contains any excluded keywords
            col_lower = col.lower()
            if not any(kw in col_lower for kw in exclude_keywords):
                string_cols.append(col)
                
    if not string_cols:
        # Fallback to all object columns if filtering was too aggressive
        string_cols = [col for col in df.columns if df[col].dtype == 'object']
        
    logging.info(f"Candidate string columns for detection: {string_cols}")
    
    # 1. Detect Text Column (Highest average string length)
    text_col = None
    max_avg_len = -1
    
    for col in string_cols:
        # Calculate mean string length of non-null values
        lengths = df[col].dropna().astype(str).str.len()
        if len(lengths) > 0:
            avg_len = lengths.mean()
            if avg_len > max_avg_len:
                max_avg_len = avg_len
                text_col = col
                
    # 2. Detect Category Column
    category_col = None
    
    # Filter candidates for target columns (excluding the selected text column)
    target_candidates = [col for col in string_cols if col != text_col]
    
    # Look for name-based cues first (e.g., 'type', 'category', 'subject')
    name_cues = ['type', 'category', 'class', 'subject']
    cued_candidates = [col for col in target_candidates if any(cue in col.lower() for cue in name_cues)]
    
    # Let's inspect unique value counts (cardinality check)
    valid_candidates = []
    for col in (cued_candidates if cued_candidates else target_candidates):
        num_unique = df[col].nunique()
        # Classification targets typically have between 2 and 20 categories
        if 2 <= num_unique <= 20:
            valid_candidates.append((col, num_unique))
            
    if valid_candidates:
        # If we have valid candidates, choose the one with name match, or first available
        category_col = valid_candidates[0][0]
    else:
        # Fallback: find any string column with unique values between 2 and 20
        all_candidates = []
        for col in df.columns:
            if df[col].dtype == 'object' and col != text_col:
                num_unique = df[col].nunique()
                if 2 <= num_unique <= 20:
                    all_candidates.append((col, num_unique))
        if all_candidates:
            category_col = all_candidates[0][0]
            
    logging.info(f"Detected Text Column: '{text_col}' (Average string length: {max_avg_len:.1f})")
    logging.info(f"Detected Category Column: '{category_col}' (Unique values count: {df[category_col].nunique() if category_col else 0})")
    
    return text_col, category_col
