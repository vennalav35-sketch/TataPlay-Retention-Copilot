
# Tata Play Subscriber Retention & Support Copilot

> **Project Type:** Capstone Project
> **Domain:** Telecom / DTH / Customer Analytics

## Project Overview

Tata Play Subscriber Retention & Support Copilot is a data-driven project designed to analyze subscriber information, identify customers who are likely to discontinue their subscriptions, estimate revenue at risk, and support customer retention activities.

The project combines data analytics, machine learning, and an AI-powered support assistant to help retention teams make better decisions.

## Problem Statement

Telecom and DTH companies face challenges in retaining subscribers.

The major challenges include:

- Inconsistent and messy subscriber data.
- Difficulty identifying customers who may churn.
- Lack of visibility into monthly recurring revenue at risk.
- Manual customer support processes.
- Difficulty recommending suitable retention offers.

## Project Objectives

- Clean and preprocess subscriber and recharge datasets.
- Analyze customer subscription behavior.
- Identify customers at high risk of churn.
- Predict subscriber churn using machine learning.
- Calculate monthly revenue at risk.
- Provide customer retention recommendations.
- Build an AI-powered support copilot.

## Key Features

### 1. Data Cleaning and Processing

- Handle missing values.
- Remove duplicate records.
- Standardize subscriber information.
- Combine subscriber and recharge datasets.

### 2. Customer Analytics

- Analyze subscriber activity.
- Study recharge patterns.
- Identify inactive customers.
- Analyze customer subscription behavior.

### 3. Churn Prediction

- Identify customers likely to discontinue their subscriptions.
- Classify customers based on churn risk.
- Display high-risk, medium-risk, and low-risk subscribers.

### 4. Revenue at Risk

- Calculate monthly recurring revenue.
- Estimate revenue associated with high-risk subscribers.
- Highlight customers who require immediate attention.

### 5. Retention Recommendations

- Suggest suitable retention actions.
- Identify customers who may benefit from special offers.
- Support retention teams in prioritizing customers.

### 6. AI Support Copilot

- Answer customer support questions.
- Retrieve relevant policy information.
- Assist support agents with customer queries.
- Provide helpful responses using available knowledge sources.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Frontend | Streamlit |
| AI Integration | LLM / RAG |
| Database | SQLite |
| Development Tools | VS Code, Git, GitHub |

## Project Architecture

```text
TataPlay-Retention-Copilot/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── churn_prediction.py
│   ├── revenue_analysis.py
│   └── recommendations.py
│
├── app/
│   └── app.py
│
├── chatbot/
│   └── support_copilot.py
│
├── models/
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd TataPlay-Retention-Copilot
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app/app.py
```

## Expected Outcomes

- Improved subscriber data quality.
- Identification of potential churn customers.
- Better understanding of customer behavior.
- Estimation of revenue at risk.
- Data-driven customer retention recommendations.
- Faster customer support assistance.

## Future Enhancements

- Real-time subscriber churn monitoring.
- Advanced machine learning models.
- Integration with CRM systems.
- Automated retention campaigns.
- Improved AI-powered customer support.
- Interactive business intelligence dashboards.

## Conclusion

The Tata Play Subscriber Retention & Support Copilot demonstrates how data analytics, machine learning, and AI can work together to identify potential customer churn, understand revenue risks, and support customer retention strategies.

---

**Project:** Tata Play Subscriber Retention & Support Copilot

**Project Type:** Capstone Project

**Author:** M. Vineela
