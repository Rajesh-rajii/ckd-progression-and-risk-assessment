# 🩸 Chronic Kidney Disease (CKD) Risk Assessment

An end-to-end machine learning application that evaluates the risk and stage of Chronic Kidney Disease. This project processes raw medical data from the UCI Machine Learning Repository through specialized predictive pipelines, serving real-time inferences via an interactive Streamlit web interface.

## 🚀 Setup & Installation

It is recommended to run this project in an isolated Python environment using Miniconda.

**1. Install Miniconda**
Download and install the appropriate Miniconda version for your operating system (Windows, macOS, or Linux) directly from the official website:
👉 [Miniconda Official Downloads](https://docs.conda.io/en/latest/miniconda.html)

**2. Create the Environment**
Once Conda is installed, open your terminal or Anaconda Prompt and create a new environment using Python 3.10:
```bash
conda create -n ckd_env python=3.10 -y
conda activate ckd_env
```

**3. Install Dependencies & Run**
Install the required packages and launch the Streamlit app:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🧠 Methodology

The project was developed in two main phases:
* **Data Processing:** Raw data (UCI ID: 336) was fetched, cleaned, and imputed. Features were engineered and scaled to handle clinical variances, outputting clean datasets for training.
* **Modeling & Validation:** Multiple models (including Logistic Regression and XGBoost) were trained and evaluated using Stratified K-Fold cross-validation. The best-performing models were serialized into `.pkl` pipelines for deployment, handling both categorical encoding and numerical scaling internally.

## 📊 Model Performance

The application utilizes three specialized models depending on the assessment stage. During validation, the models achieved the following metrics:

* **Early-Stage Classification Model**
  * **Accuracy:** 92.0%
  * **ROC-AUC:** 0.985
  * **F1-Score (Class 1):** 0.87

* **Late-Stage Classification Model**
  * **Accuracy:** 78.0%
  * **ROC-AUC:** 0.818

* **GFR Prediction Model (Regression)**
  * **Mean Absolute Error (MAE):** 1.82

## 💡 Clinical Significance & Impact

The metrics achieved by these pipelines demonstrate a high level of reliability for medical risk assessment:

* **Exceptional Early Detection:** An ROC-AUC of **0.985** on the early-stage model indicates a 98.5% probability that the model will correctly distinguish between a healthy patient and one in the early stages of CKD. Combined with an F1-Score of 0.87, the model successfully minimizes false negatives—a critical requirement in healthcare to ensure patients don't miss early interventions.
* **Highly Precise GFR Staging:** The Glomerular Filtration Rate (GFR) is the primary metric used by clinicians to determine the exact stage of kidney failure. An MAE of **1.82** means the regression model's predictions deviate by less than 2 points from the actual clinical values, making it highly reliable for precise disease staging and tracking progression.
* **Robust Late-Stage Evaluation:** Late-stage CKD data is notoriously noisy due to cascading health complications. Achieving a solid ROC-AUC of **0.818** demonstrates that the late-stage pipeline can still effectively identify patterns despite clinical complexities.

