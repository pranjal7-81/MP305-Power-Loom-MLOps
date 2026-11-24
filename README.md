
# MP305 – Power Loom Output Prediction

## Project Information

- **Group:** G097
- **Problem ID:** MP305
- **Project:** Power Loom Output Prediction (Dehradun)

## Team Members

| Name | Enrollment Number |
|---|---|
| Pranjal Chaturvedi | S24CSEU2082 |
| Shourya Grover | S24CSEU2080 |

## 1. Problem Statement

The objective of this project is to build a machine learning system that predicts the output of a power loom in metres per shift.

The model uses operational and environmental information, including loom age, thread count, power cuts, weaver experience, humidity, shift duration, fabric type, and shed.

## 2. Target Variable

- **Target:** `metres_per_shift`
- **Problem Type:** Regression
- **Evaluation Metric:** Mean Absolute Error (MAE)

## 3. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- PyYAML
- Joblib
- Pytest

## 4. Project Structure

```text
G097_MP305/
│
├── data/
│   ├── train.csv.dvc
│   ├── later.csv.dvc
│   └── holdout_features.csv
│
├── models/
│   └── model.joblib
│
├── reports/
│   └── findings.yaml
│
├── src/
│   └── mp305/
│       ├── __init__.py
│       ├── data_checks.py
│       ├── preprocessing.py
│       └── train.py
│
├── tests/
│   └── test_preprocessing.py
│
├── params.yaml
├── requirements.txt
├── mlflow.db
├── PROBLEM.md
├── STUDENT_HANDBOOK.md
└── README.md
```

## 5. Data Preprocessing

The preprocessing pipeline investigates and handles data quality issues.

Current cleaning operations include:

- Removing duplicate records using `record_id`.
- Correcting suspicious target values identified during data exploration.
- Handling the stuck thread-count sensor readings.
- Converting the date column into datetime format.
- Removing `metres_checked_at_folding` to prevent target leakage.

The cleaned dataset is saved at:

`data/processed/train_clean.csv`

## 6. Model Development

Three regression algorithms are evaluated:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

The dataset is divided into training and testing sets using an 80:20 split.

The models are evaluated using Mean Absolute Error (MAE). The model with the lowest MAE is selected.

## 7. MLflow Experiment Tracking

MLflow is used to track model experiments.

The tracking configuration is:

- **Experiment Name:** `MP305-Power-Loom`
- **Tracking URI:** `sqlite:///mlflow.db`

The experiments log:

- Model parameters
- MAE metric
- Model name
- Training data SHA-256 hash

The best-performing model is registered under:

`MP305-Power-Loom`

The selected model is assigned the alias:

`champion`

## 8. Testing

Pytest is used to validate the preprocessing functionality.

Run the tests using:

```bash
python -m pytest -v
```

## 9. Installation and Setup

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd G097_MP305
```

Create a virtual environment:

```bash
python -m venv mlopsenv
```

Activate it on Windows:

```powershell
.\mlopsenv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## 10. Running the Project

Run preprocessing:

```bash
python -m src.mp305.preprocessing
```

Run model training:

```bash
python -m src.mp305.train
```

Run tests:

```bash
python -m pytest -v
```

## 11. Project Progress

- [x] Initial repository setup
- [x] Data exploration
- [x] Data preprocessing
- [x] Preprocessing unit tests
- [x] Training and comparison of three regression models
- [x] MLflow experiment tracking
- [x] Model registration and champion alias
- [ ] FastAPI prediction service
- [ ] Docker containerization
- [ ] GitHub Actions CI pipeline
- [ ] Kubernetes deployment
- [ ] Model monitoring and retraining
- [ ] Holdout predictions

---

**Note:** This project is being developed as part of the MLOps mini-project for MP305.
