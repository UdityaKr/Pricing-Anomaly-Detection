# 🚀 Pricing Anomaly Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

# 📌 Project Overview

Pricing anomalies can significantly impact business profitability, customer trust, and competitive positioning.

This project builds an **end-to-end Machine Learning pipeline** capable of detecting abnormal product pricing using both **Statistical Methods** and **Machine Learning Algorithms**.

The project follows a production-oriented architecture including:

- Data Validation
- Data Preprocessing
- Feature Engineering
- Statistical Anomaly Detection
- Machine Learning Based Detection
- Model Saving & Loading
- Interactive Streamlit Dashboard

---

# 🎯 Business Problem

Retail businesses frequently encounter pricing issues due to:

- Incorrect product pricing
- Data entry mistakes
- Competitor pricing fluctuations
- Promotional errors
- Unexpected price spikes

Detecting these anomalies early helps organizations:

- Prevent revenue loss
- Maintain customer trust
- Improve pricing strategy
- Monitor product pricing automatically

---

# 📊 Dataset

Dataset Source:

Retail Pricing Dataset (Kaggle)

The dataset contains information such as:

- Product Details
- Category
- Quantity Sold
- Unit Price
- Freight Price
- Product Ratings
- Customer Count
- Competitor Prices
- Historical Prices

Dataset Size

- Rows : **676**
- Columns : **30**

---

# 🏗️ Project Architecture

```
Raw Dataset
      │
      ▼
Data Validation
      │
      ▼
Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Statistical Detection
      │
      ▼
Machine Learning Detection
      │
      ▼
Model Evaluation
      │
      ▼
Model Saving
      │
      ▼
Streamlit Dashboard
```

---

# 📁 Project Structure

```
Pricing_Anomaly_Detection/

│
├── configs/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── logs/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── pages/
│
├── src/
│   ├── anomaly_detection.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── logger.py
│   ├── model_utils.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── validation.py
│
├── tests/
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- SciPy
- Matplotlib
- Plotly
- Streamlit
- Joblib
- YAML

---

# 🧠 Feature Engineering

Additional business features created include:

- Price Change
- Price Change Percentage
- Average Competitor Price
- Price Gap
- Price Ratio
- Freight Ratio
- Revenue Per Customer
- Quantity Per Customer
- Competitor Price Standard Deviation
- Competitor Price Range
- Price Volatility
- Premium Product Indicator

---

# 📈 Statistical Methods

The project implements multiple statistical techniques:

- Interquartile Range (IQR)
- Z-Score
- Modified Z-Score

These methods are combined to generate a statistical anomaly prediction.

---

# 🤖 Machine Learning Models

Implemented algorithms:

- Isolation Forest
- Local Outlier Factor (LOF)
- DBSCAN
- One-Class SVM

A consensus prediction combines outputs from multiple models for improved robustness.

---

# 📊 Results

Example anomaly counts obtained during experimentation:

| Method | Anomalies |
|---------|----------:|
| IQR | 340 |
| Z-Score | 66 |
| Modified Z | 326 |
| Statistical Consensus | 317 |
| Isolation Forest | 34 |
| LOF | 34 |
| DBSCAN | 22 |
| One-Class SVM | 31 |
| ML Consensus | 25 |

---

# 📉 Evaluation

The project includes:

- Model Summary
- Agreement Matrix
- PCA Visualization
- Statistical vs ML Comparison

---

# 💾 Saved Models

The trained models are stored in:

```
models/

isolation_forest.pkl

scaler.pkl
```

These models can be reloaded for inference without retraining.

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/Pricing_Anomaly_Detection.git
```

Move into the project

```bash
cd Pricing_Anomaly_Detection
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Training Pipeline

```bash
python main.py
```

---

# ▶️ Launch the Dashboard

```bash
streamlit run app.py
```

---

# 📷 Dashboard

Add screenshots after running the application.

Example:

```
README_Images/

dashboard_home.png

anomaly_summary.png

pca_visualization.png
```

---

# 🚀 Future Improvements

- Hyperparameter Optimization
- Auto-Retraining Pipeline
- MLflow Integration
- Docker Support
- CI/CD Pipeline
- Cloud Deployment
- REST API
- Explainable AI (SHAP)

---

## Dashboard

### Home

![Dashboard](assets/dashboard_home.png)

---

### Anomaly Summary

![Summary](assets/anomaly_summary.png)

---

### PCA Visualization

![PCA](assets/pca_visualization.png)

# 👨‍💻 Author

**Uditya Kumar**

Data Scientist | Machine Learning | Data Analysis | Python | SQL 

---

# ⭐ If you found this project useful

Please consider giving the repository a ⭐.


