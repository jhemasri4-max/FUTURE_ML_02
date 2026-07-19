import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_priority_from_text(text):
    """
    Determines ticket priority ('High', 'Medium', 'Low') based on text keyword rules.
    """
    if not isinstance(text, str):
        return 'Low'
        
    text_lower = text.lower()
    
    # Urgent/Critical business impact or security issues
    high_keywords = [
        'urgent', 'critical', 'payment', 'charge', 'billing', 'fraud', 
        'fail', 'crash', 'error', 'broken', 'stop', 'login', 'access', 
        'security', 'locked', 'compromise', 'emergency', 'hacked', 
        'unauthorized', 'cancel', 'refund'
    ]
    
    # Setup, advice, or general product feature questions
    medium_keywords = [
        'setup', 'how to', 'install', 'config', 'feature', 'update', 
        'upgrade', 'compatibility', 'recommendation', 'advice', 'guide', 
        'instruction', 'option', 'connect'
    ]
    
    if any(kw in text_lower for kw in high_keywords):
        return 'High'
    elif any(kw in text_lower for kw in medium_keywords):
        return 'Medium'
    else:
        return 'Low'

def assign_priorities(df, text_column):
    """
    Applies the priority assignment rules to the dataframe and logs summary statistics.
    """
    logging.info("Assigning priorities using rule-based keyword matching...")
    priorities = df[text_column].astype(str).apply(get_priority_from_text)
    
    # Print statistics
    counts = priorities.value_counts()
    logging.info(f"Priority distribution after rule assignment:\n{counts.to_string()}")
    
    return priorities
