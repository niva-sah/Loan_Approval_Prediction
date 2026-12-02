# 💳 Loan Approval Prediction Using Machine Learning

## 📌 Project Overview

The **Loan Approval Prediction System** is a Data Science and Machine Learning project designed to predict whether a loan application will be approved or rejected based on an applicant's financial, demographic, and credit-related information.

This project explores multiple Machine Learning algorithms, compares their performance, and uses an optimized Random Forest model for the final loan approval prediction.

A Streamlit web application is also developed to allow users to enter applicant information and receive real-time predictions with approval probability.

## 🎯 Project Objectives

- Analyze loan applicant data and identify important patterns.
- Perform data preprocessing and exploratory data analysis (EDA).
- Apply multiple Machine Learning classification algorithms.
- Compare model performance using evaluation metrics.
- Optimize the best-performing model.
- Develop an interactive loan approval prediction dashboard using Streamlit.

## 📊 Dataset Information

- **Dataset:** Loan Approval Prediction Dataset
- **Total Records:** 45,000
- **Total Columns:** 14
- **Input Features:** 13
- **Target Variable:** `loan_status`
- **Training Samples:** 36,000
- **Testing Samples:** 9,000

### Input Features

1. Person Age
2. Person Gender
3. Person Education
4. Person Income
5. Employment Experience
6. Home Ownership
7. Loan Amount
8. Loan Intent
9. Loan Interest Rate
10. Loan Percent Income
11. Credit History Length
12. Credit Score
13. Previous Loan Defaults

**Target Variable:**
- `1` – Loan Approved
- `0` – Loan Not Approved

## 🤖 Machine Learning Models

Multiple classification algorithms were explored and evaluated to identify the best-performing model.

The model comparison and hyperparameter tuning process helped select the final model.

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Model | Tuned Random Forest |
| Accuracy | 92.97% |
| ROC-AUC Score | 0.9757 |
| Cross-Validation Score | 0.9282 |

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Saving:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git and GitHub

## ✨ Key Features

- Interactive loan approval prediction.
- Applicant financial and demographic information input.
- Machine Learning-based loan classification.
- Approval probability visualization.
- Model performance metrics dashboard.
- User-friendly Streamlit interface.
- Real-time prediction results.

## 📂 Project Structure

```text
Loan_Approval_Prediction/
│
├── Loan_approved_or_not.ipynb
├── app.py
├── loan_data.csv
├── loan_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/niva-sah/Loan_Approval_Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Loan_Approval_Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### 5. Open in Browser

```text
http://localhost:8501
```

## 📈 Prediction Workflow

1. Load the loan dataset.
2. Perform data preprocessing and exploratory data analysis.
3. Train and evaluate multiple Machine Learning models.
4. Compare model performance.
5. Tune the selected Random Forest model.
6. Save the trained model using Joblib.
7. Load the saved model into the Streamlit application.
8. Enter applicant information.
9. Generate loan approval predictions and probability.

## 🔮 Future Improvements

- Add more Machine Learning algorithms.
- Improve model interpretability using SHAP.
- Add interactive data visualization.
- Enhance prediction explanations.
- Deploy the application online.
- Improve the dashboard UI and user experience.

## 👩‍💻 Author

**Niva Sah**

- GitHub: https://github.com/niva-sah

---

⭐ If you find this project useful, feel free to star the repository!
