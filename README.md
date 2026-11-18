# 🛡️ Phishing Website Detection System

An end-to-end Machine Learning web application built with **Streamlit** and **Scikit-learn** that detects malicious phishing URLs in real time. Users can simply paste any link to instantly extract URL features and predict legitimacy, or upload a dataset to run batch predictions and view classification metrics.

---

## 🌟 Key Features

- **⚡ Real-time Single URL Inspector**: Paste any URL (`https://...`, `http://...`, or plain domain/path) to instantly parse lexical and structural features (character counts, directory path depth, file names, vowel counts, query parameters) without needing to manually generate dataset features.
- **🌐 Optional Live Network Diagnostics**: Safely probe response time and resolved IP counts with built-in timeouts and graceful offline fallbacks.
- **🤖 Multi-Model Ensemble**:
  - **Decision Tree Classifier** (Best Performer: **99.6% Accuracy**)
  - **Multi-Layer Perceptron (Neural Network)**
  - **Logistic Regression**
- **📊 Comprehensive Model Evaluation**: Interactive classification reports (Precision, Recall, F1-Score) and Confusion Matrices rendered directly in the web app.
- **📁 Batch Dataset Upload**: Support for uploading CSV files containing pre-extracted feature sets for bulk predictions.

---

## 📂 Project Structure

```text
phishing-detection/
├── assets/
│   └── man_fishing.jpg             # Sidebar illustration mascot
├── data/
│   ├── phishingtest2.csv           # Sample 1-row CSV for quick UI testing
│   ├── Phishing_clean.csv          # Cleaned dataset (30 features, ~88k rows)
│   └── Phishing_Dataset.csv        # Raw dataset with all 111 original features
├── models/
│   ├── decision_tree_model.pkl     # Trained Decision Tree classifier
│   ├── log_reg_model.pkl           # Trained Logistic Regression model
│   └── neural_network_model.pkl    # Trained MLP Neural Network model
├── notebooks/
│   └── p_detector.ipynb            # Data preprocessing & model training pipeline
├── app.py                          # Streamlit web application
├── url_parser.py                   # Real-time URL feature extraction engine
├── requirements.txt                # Python package dependencies
├── .gitignore                      # Git ignore patterns
└── README.md                       # Project documentation
```

---

## 🔬 How the Feature Parser Works

The trained models rely on **30 features** derived from the Vrbančič Phishing Websites Dataset (after variance filtering $\le 0.5$ and $0$-imputation for missing values):

1. **Protocol Normalization**: Protocols (`http://`, `https://`) are stripped so URL length and slash counts match the training dataset conventions.
2. **22 Lexical Features (Sub-millisecond execution)**:
   - **URL level**: `length_url`, `qty_dot_url`, `qty_hyphen_url`, `qty_slash_url`, `qty_equal_url`, `qty_and_url`, `qty_percent_url`
   - **Domain level**: `domain_length`, `qty_dot_domain`, `qty_vowels_domain`
   - **Directory level**: `directory_length`, `qty_slash_directory`, `qty_hyphen_directory`, `qty_percent_directory`
   - **File level**: `file_length`, `qty_percent_file`
   - **Parameter level**: `params_length`, `qty_params`, `qty_dot_params`, `qty_equal_params`, `qty_and_params`, `qty_percent_params`
3. **8 Network / Host Features**:
   - `time_response`, `asn_ip`, `time_domain_activation`, `time_domain_expiration`, `qty_ip_resolved`, `qty_nameservers`, `qty_mx_servers`, `ttl_hostname`
   - If offline or skipped, these default safely to `0` (matching the preprocessing used during training).

---

## 🚀 Quickstart Guide

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/phishing-detection.git
cd phishing-detection
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit application
```bash
streamlit run app.py
```

---

## 📈 Model Performance Summary

| Model | Accuracy | Strengths |
| :--- | :---: | :--- |
| **Decision Tree** | **~99.6%** | Extremely fast, captures non-linear lexical feature thresholds (e.g. `directory_length`). |
| **Logistic Regression** | **~92.8%** | Fast linear baseline. |
| **Neural Network (MLP)** | **~90.1%** | Multi-layer perceptron capturing feature interactions. |

---

## 🛠️ Built With

- **Python 3.10+**
- **[Streamlit](https://streamlit.io/)** — Interactive web interface
- **[Scikit-learn](https://scikit-learn.org/)** — Model training & evaluation
- **[Pandas](https://pandas.pydata.org/)** — Data manipulation & feature vectors
- **[Requests](https://requests.readthedocs.io/)** — Network diagnostics
