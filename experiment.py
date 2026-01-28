# experiment.py - my MLflow test
# Faiza - Jan 28, 2026

import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# setup my mlflow folder
mlflow_folder = "C:/Users/faiza/mlflow_work/mlruns"
os.makedirs(mlflow_folder, exist_ok=True)

mlflow.set_tracking_uri(f"file:///{mlflow_folder}")
mlflow.set_experiment("faiza_test")

print("running experiment...")

with mlflow.start_run():
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2)
    
    clf = RandomForestClassifier(n_estimators=100)
    clf.fit(X_train, y_train)
    
    score = accuracy_score(y_test, clf.predict(X_test))
    
    mlflow.log_param("model", "rf")
    mlflow.log_metric("accuracy", score)
    
    print(f"got accuracy {score:.3f}")
    print("logged to mlruns!")

print("done!")
