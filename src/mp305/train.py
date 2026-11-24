
import hashlib
import yaml
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


# Load configuration
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

TRAIN_PATH = params["data"]["train_path"]
CLEANED_PATH = params["data"]["cleaned_path"]
TARGET = params["data"]["target"]

TEST_SIZE = params["model"]["test_size"]
RANDOM_STATE = params["model"]["random_state"]

TRACKING_URI = params["mlflow"]["tracking_uri"]
EXPERIMENT_NAME = params["mlflow"]["experiment_name"]


# Load cleaned dataset
df = pd.read_csv(CLEANED_PATH)

numeric_features = [
    "loom_age_yr",
    "thread_count",
    "power_cuts_min",
    "weaver_exp_yr",
    "humidity_pct",
    "shift_hours"
]

categorical_features = ["fabric", "shed"]

X = df[numeric_features + categorical_features]
y = df[TARGET]


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)


# Preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# Models to compare
models = {
    "LinearRegression": LinearRegression(),

    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        random_state=RANDOM_STATE
    ),

    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )
}


# Calculate SHA-256 of original training data
def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


data_hash = calculate_sha256(TRAIN_PATH)


# Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

results = []


# Train and track each model
for model_name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    with mlflow.start_run(run_name=model_name) as run:

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("data_sha256", data_hash)

        mlflow.log_metric("mae", mae)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format="cloudpickle"
        )

        results.append({
            "model": model_name,
            "mae": mae,
            "run_id": run.info.run_id
        })

        print(f"\nModel: {model_name}")
        print(f"MAE: {mae:.4f}")
        print(f"Run ID: {run.info.run_id}")


# Display comparison
results_df = pd.DataFrame(results).sort_values("mae")

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# Register the best model
best_model = results_df.iloc[0]

best_run_id = best_model["run_id"]
best_mae = best_model["mae"]

model_name = "MP305-Power-Loom"
model_uri = f"runs:/{best_run_id}/model"

print("\nRegistering best model...")

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

# Assign champion alias
client = MlflowClient()

client.set_registered_model_alias(
    name=model_name,
    alias="champion",
    version=registered_model.version
)

print("\nMODEL REGISTRATION COMPLETED")
print(f"Best model: {best_model['model']}")
print(f"Best MAE: {best_mae:.4f}")
print(f"Best Run ID: {best_run_id}")
print(f"Registered Model: {model_name}")
print(f"Champion Version: {registered_model.version}")

print(f"\nExperiment: {EXPERIMENT_NAME}")
print("Tracking database: mlflow.db")
