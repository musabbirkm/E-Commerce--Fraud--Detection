# 🛒 E-Commerce Fraud Detection using Behavioral Modeling

## Project Overview
This project implements a behavioral-based fraud detection system for e-commerce transactions. Instead of traditional credit card fraud detection, this system identifies anomalous customer purchasing patterns that indicate potential fraudulent behavior.

**Key Differentiator**: Behavioral modeling approach analyzing customer purchase patterns rather than just transaction values.

## Dataset
- **Source**: UCI Machine Learning Repository - Online Retail II Dataset
- **Size**: ~1 million transactions
- **Features**: 8 base features engineered to 25+ behavioral features

## Methodology
1. **Behavioral Feature Engineering**: Created features capturing customer purchase patterns
2. **Semi-supervised Learning**: Combined rule-based labeling with supervised learning
3. **Model Ensemble**: Compared multiple algorithms for optimal performance
4. **Explainable AI**: SHAP values for model interpretability

## Results
- **Best Model**: XGBoost with 94% precision and 89% recall
- **Key Fraud Indicators**: Transaction velocity, price deviation, and night purchases

## Dashboard
Interactive Streamlit dashboard for:
- Real-time fraud monitoring
- Risk scoring
- Transaction analysis

## Installation
```bash
m
git clone https://github.com/musabbirkm/E-Commerce--Fraud--Detection.git
cd E-Commerce--Fraud--Detection
pip install -r requirements.txt
