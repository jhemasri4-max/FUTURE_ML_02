import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_and_evaluate_models(X_train, X_test, y_train, y_test, class_names, save_dir):
    """
    Trains Multinomial Naive Bayes, Logistic Regression, and Random Forest.
    Evaluates their performance and generates comparison visualizations.
    Saves the best-performing model to disk.
    """
    logging.info("Starting model training and evaluation phase...")
    os.makedirs(save_dir, exist_ok=True)
    
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=30, random_state=42, n_jobs=-1)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        logging.info(f"Training model: {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        logging.info(f"Evaluating model: {name}...")
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision (Weighted)": prec,
            "Recall (Weighted)": rec,
            "F1-Score (Weighted)": f1
        })
        
        # Print classification report
        print(f"\n==================== {name} Classification Report ====================")
        print(classification_report(y_test, y_pred, target_names=class_names))
        print("=" * (50 + len(name)))
        
    results_df = pd.DataFrame(results)
    logging.info(f"Model Comparison Results:\n{results_df.to_string(index=False)}")
    
    # Save model comparison plot
    plot_model_comparison(results_df, save_dir)
    
    # Identify the best model based on F1-Score
    best_row = results_df.sort_values(by="F1-Score (Weighted)", ascending=False).iloc[0]
    best_name = best_row["Model"]
    best_model = trained_models[best_name]
    logging.info(f"Best model identified: '{best_name}' with F1-Score: {best_row['F1-Score (Weighted)']:.4f}")
    
    # Save best model
    model_save_path = os.path.join(save_dir, "best_model.joblib")
    joblib.dump(best_model, model_save_path)
    logging.info(f"Best model saved to {model_save_path}")
    
    # Plot Confusion Matrix for the best model
    best_y_pred = best_model.predict(X_test)
    plot_confusion_matrix(y_test, best_y_pred, class_names, best_name, save_dir)
    
    return best_model, best_name, results_df

def plot_model_comparison(results_df, save_dir):
    """Plots and saves comparison metrics for the trained models."""
    logging.info("Generating model comparison plot...")
    
    # Melt the dataframe for Seaborn plotting
    melted_df = pd.melt(results_df, id_vars="Model", var_name="Metric", value_name="Value")
    
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    ax = sns.barplot(data=melted_df, x="Metric", y="Value", hue="Model", palette="muted")
    
    # Style formatting
    plt.ylim(0, 1.1)
    plt.title("Classifier Performance Comparison", fontsize=15, pad=15, fontweight='bold')
    plt.ylabel("Score", fontweight='bold')
    plt.xlabel("Evaluation Metric", fontweight='bold')
    
    # Add values on top of the bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.2f}',
                        xy=(p.get_x() + p.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
            
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"Model comparison plot saved to {save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names, model_name, save_dir):
    """Plots and saves the confusion matrix for a model."""
    logging.info(f"Generating confusion matrix plot for {model_name}...")
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="white")
    
    # Create text labels: count and percentage
    labels = np.asarray([
        [f"{count}\n({pct:.1%})" for count, pct in zip(row_count, row_pct)]
        for row_count, row_pct in zip(cm, cm_norm)
    ])
    
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", 
                xticklabels=class_names, yticklabels=class_names, cbar=True)
    
    plt.title(f"Confusion Matrix: {model_name}", fontsize=14, pad=15, fontweight='bold')
    plt.ylabel("True Class", fontweight='bold')
    plt.xlabel("Predicted Class", fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"Confusion matrix plot saved to {save_path}")
