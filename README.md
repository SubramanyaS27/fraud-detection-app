# 💳 Real-Time Financial Fraud Detection System

**Live Demo:** https://fraud-detection-app-mt95.onrender.com *(Free-tier Render host — first load may take 30–60 seconds to wake up.)*
**Repository:** https://github.com/SubramanyaS27/fraud-detection-app

> End-to-end ML system for fraud detection, built from data cleaning to production deployment.

### 🎯 Problem
Traditional systems miss evolving fraud and create false positives. This system handles extreme imbalance (0.17% fraud in 284,807 transactions) and provides real-time detection.

### 🧠 Tech Stack
**ML:** Random Forest Classifier  
**Data:** Python, Pandas, Scikit-Learn, SMOTE, StandardScaler, Feature Engineering  
**Deployment:** Streamlit, Docker, Render, Git  
**Viz:** Matplotlib, Seaborn, Plotly

### 📊 Model
- **Final Model:** Random Forest
- **Techniques:** Stratified 80/20 Split, SMOTE (on training data), StandardScaler
- **Test Metrics:** ROC-AUC **0.973** | Fraud Precision **0.85** | Fraud Recall **0.84**

### 🏗️ Workflow
Raw Data -> EDA -> Scaling -> Stratified Split -> SMOTE -> Random Forest Training -> Evaluation -> Streamlit App -> Docker -> Render

### ✨ Features
1. **Simplified Inference:** Live app uses curated profiles (High Amount, Night Txn etc.) for demo ease. Full 30-feature model available in notebook.
2. **Analytics Dashboard:** Visualizes fraud patterns and trends.
3. **Production Ready:** Live, containerized, deployed app.

### 🚀 Run Locally
```bash
git clone [https://github.com/SubramanyaS27/fraud-detection-app.git](https://github.com/SubramanyaS27/fraud-detection-app.git)
cd fraud-detection-app
pip install -r requirements.txt
streamlit run app.py
```

### 📂 Structure
```text
├── app.py
├── fraud_model.pkl
├── fraud_sample.pkl
├── non_fraud_sample.pkl
├── random_pool.pkl
├── randomforest.ipynb
├── requirements.txt
├── Dockerfile
└── README.md
```

### 👨‍💻 Author
Subramanya S  
GitHub: https://github.com/SubramanyaS27  
Live App: https://fraud-detection-app-mt95.onrender.com  
Built as complete end-to-end ML project from data to deployment.
