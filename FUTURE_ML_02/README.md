# Support Ticket Classification System
## Future Interns Machine Learning Internship - Task 2

This repository contains the complete implementation of a **Support Ticket Classification System** built using Python and machine learning algorithms. The project automatically loads customer support tickets, cleanses text, assigns priority, extracts features, and evaluates three different classification models (Multinomial Naive Bayes, Logistic Regression, and Random Forest) to determine the best-performing model.

---

## 📁 Directory Structure
The project is structured professionally for clean execution and portfolio representation:

```text
FUTURE_ML_02/
├── data/
│   └── customer_support_tickets.csv      # Customer support ticket dataset
├── notebooks/
│   └── EDA_and_Model_Training.ipynb      # Interactive analysis and walk-through
├── plots/                                # Saved visualization outputs
│   ├── category_distribution.png         # Frequency of ticket categories
│   ├── priority_distribution.png         # Frequency of assigned ticket priorities
│   ├── model_comparison.png              # Comparison bar chart of metrics
│   └── confusion_matrix.png              # Heatmap of the best classifier
├── src/                                  # Modular source files
│   ├── utils.py                          # Data loading & auto column identification
│   ├── preprocessing.py                  # Text cleaning pipeline (NLTK)
│   ├── features.py                       # TF-IDF feature extraction
│   ├── priority.py                       # Priority assignment rules
│   ├── eda.py                            # EDA plotting utilities
│   ├── models.py                         # Model training and evaluations
│   └── main.py                           # System orchestrator
├── requirements.txt                      # List of dependencies
└── README.md                             # Project documentation
```

---

## 🛠️ Design & Methodology

### 1. Automatic Column Identification
The system automatically identifies:
* **Text Column**: The column with the longest average string length, excluding typical metadata columns (such as IDs, email addresses, names, gender, etc.). In this dataset, `Ticket Description` is identified.
* **Category/Target Column**: A string column with moderate cardinality (between 2 and 15 unique values), giving precedence to names containing keywords like 'type', 'category', or 'subject'. In this dataset, `Ticket Type` is selected.

### 2. Text Preprocessing
Raw support tickets are preprocessed using `nltk` utilities:
* **Lowercasing**: Standardizes the casing of words.
* **Cleaning**: Removes special characters, bracketed placeholders (like `{product_purchased}`), punctuation, and numbers using regular expressions.
* **Stopwords Removal**: Filters out common English words which add noise but little semantic value.
* **Lemmatization**: Uses `WordNetLemmatizer` to reduce words to their base dictionary form (e.g. "troubleshooting" -> "troubleshoot", "crashed" -> "crash").

### 3. Feature Extraction
Numerical features are extracted using a **TF-IDF Vectorizer** configured with:
* N-gram range of `(1, 2)` to capture both single words and common two-word phrases (e.g., "not charging", "data loss").
* `max_features=5000` to limit vocab size and retain the most important signal.

### 4. Machine Learning Classifiers
We train and compare three distinct classification models:
1. **Multinomial Naive Bayes (MNB)**: A standard baseline for text classification tasks, based on Bayes' Theorem.
2. **Logistic Regression (LR)**: A linear classifier optimized using L2 regularization (`max_iter=1000`).
3. **Random Forest Classifier (RF)**: An ensemble tree classifier configured with a max depth of `30` to prevent overfitting and ensure fast, robust learning.

Evaluation metrics include:
* **Accuracy**
* **Precision** (Weighted)
* **Recall** (Weighted)
* **F1-Score** (Weighted)
* **Confusion Matrix**

### 5. Rule-Based Ticket Priority Assignment
Tickets are assigned a priority (`High`, `Medium`, or `Low`) using custom domain-specific rules:
* **High Priority**: Tickets containing keywords associated with severe systems impact, monetary transactions, or access problems (e.g. `urgent`, `critical`, `payment`, `charge`, `billing`, `fraud`, `fail`, `crash`, `login`, `access`, `security`, `locked`, `refund`).
* **Medium Priority**: Tickets containing keywords associated with general assistance, setup, and configurations (e.g. `setup`, `how to`, `install`, `config`, `feature`, `update`, `upgrade`, `compatibility`).
* **Low Priority**: Tickets containing general requests or those not matched by high/medium keywords.

---

## 🚀 Installation & Execution

### 1. Installation
Clone the repository and install the dependencies:
```bash
py -m pip install -r requirements.txt
```

### 2. Running the Pipeline
To run the automated classification pipeline from start to finish:
```bash
python src/main.py
```
This script will:
1. Load data from `data/customer_support_tickets.csv`.
2. Automatically detect `Ticket Description` as the text column and `Ticket Type` as the target.
3. Clean the text, assign priorities, and output distribution metrics.
4. Split the dataset (80/20 train/test stratified).
5. Fit the TF-IDF vectorizer and train the Multinomial Naive Bayes, Logistic Regression, and Random Forest models.
6. Print evaluation classification reports.
7. Save the visualizations (`category_distribution.png`, `priority_distribution.png`, `model_comparison.png`, and `confusion_matrix.png` for the best model) in the `plots/` folder.
8. Save the best model and TF-IDF vectorizer to the `models/` directory for deployment.

---

## 📈 Visualizations Saved
Four premium plots are saved in the `plots/` directory during execution:
1. `category_distribution.png`: Shows class frequencies.
2. `priority_distribution.png`: Shows logical rule priority distributions.
3. `model_comparison.png`: A bar chart comparing accuracy, precision, recall, and F1 metrics for all three models.
4. `confusion_matrix.png`: A heatmap visualization for the best-performing model.
