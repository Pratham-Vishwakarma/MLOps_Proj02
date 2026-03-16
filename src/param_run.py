import pandas as pd
import mlflow
import mlflow.sklearn
import yaml
import joblib
import optuna
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/data.csv")

with open("param.yaml") as f:
    params = yaml.safe_load(f)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

def objective(trial):

    n_estimators = trial.suggest_int("n_estimators", 50, 200)
    max_depth = trial.suggest_int("max_depth", 3, 20)

    model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth
        )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    joblib.dump(model, "model.pkl")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    with mlflow.start_run():
    
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", acc)

        mlflow.sklearn.log_model(model, "model")

    return acc

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=10)

best_model = RandomForestClassifier(**study.best_params)
best_model.fit(X_train, y_train)

joblib.dump(best_model, "best_model.pkl")

print("Best Params:", study.best_params)