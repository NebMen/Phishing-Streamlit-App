# 🛡️ Phishing Website Detection System

An end-to-end Machine Learning web application built with **Streamlit** and **Scikit-learn** that detects malicious phishing URLs in real time. Users can simply paste any link to instantly extract URL features, resolve live DNS, and predict legitimacy, or upload a dataset to run batch predictions and view comprehensive classification reports.

---

## 🌟 Key Features & Metrics

### 🔗 1. Single URL Link Pasting (Real-Time Inspection)
* **Risk Probability Meters**: Estimates phishing probability ($0\text{--}100\%$) across all three models via `predict_proba()`.
* **Consensus Threat Banner**: Aggregates model votes to provide a clear verdict (Unanimous Phishing, Suspicious Link, Borderline, or Legitimate).
* **Heuristic Red Flag Flags (Explainable AI)**: Automatically scans for deceptive URL traits (deep directory paths, excessive length, high vowel ratios, multiple subdomain dots, and suspicious parameters).
* **Live DNS & Server Diagnostics**: Performs standard-library DNS IP resolution, server ping, and latency measurement in milliseconds.

### 📁 2. Batch Dataset Upload & Evaluation
* **Auto-Label Detection**:
  * **Labeled Datasets**: Generates full **Classification Reports** (Accuracy, Precision, Recall, F1-Score) and interactive **Confusion Matrices** with breakdown of True Positives (caught phishing) vs. False Negatives (missed phishing). Includes a 1-click **Model Comparison Table**.
  * **Unlabeled Datasets**: Performs bulk triage, reports the distribution (% flagged vs. cleared), and provides an annotated **Downloadable Results CSV**.

### 📊 3. Global Model Benchmark
* Dedicated tab running cached benchmarks across the full ~130,000 instance corpus ([Phishing_clean.csv](file:///C:/Users/nebiy/Documents/phishing streamlit/data/Phishing_clean.csv)).

---

## 📂 Project Structure

```text
phishing-detection/
├── assets/
│   └── man_fishing.jpg             # Sidebar illustration mascot
├── data/
│   ├── phishingtest2.csv           # Sample test CSV for quick UI testing
│   ├── Phishing_clean.csv          # Cleaned dataset (30 features, ~88k rows)
│   └── Phishing_Dataset.csv        # Raw dataset with all 111 original features
├── models/
│   ├── decision_tree_model.pkl     # Trained Decision Tree classifier (~99.6% accuracy)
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
