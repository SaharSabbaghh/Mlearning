"""
Train all models and save artifacts for the Streamlit dashboard.
Reproduces the notebook preprocessing + training pipeline exactly.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def load_and_prepare():
    df = pd.read_csv("Dataset.csv", na_values="NA")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year

    df_model = df.copy()
    df_model.drop(columns=["Date", "Year"], inplace=True)

    df_model.dropna(subset=["RainTomorrow"], inplace=True)

    num_features = df_model.select_dtypes(include=np.number).columns.tolist()
    cat_features = df_model.select_dtypes(include="object").columns.tolist()
    cat_features.remove("RainTomorrow")

    medians = {}
    for col in num_features:
        medians[col] = df_model[col].median()
        df_model[col] = df_model[col].fillna(medians[col])

    modes = {}
    for col in cat_features:
        modes[col] = df_model[col].mode().iloc[0]
        df_model[col] = df_model[col].fillna(modes[col])

    df_model["RainToday"] = df_model["RainToday"].map({"No": 0, "Yes": 1})
    df_model["RainTomorrow"] = df_model["RainTomorrow"].map({"No": 0, "Yes": 1})

    location_means = df_model.groupby("Location")["RainTomorrow"].mean()
    df_model["Location"] = df_model["Location"].map(location_means)

    wind_cols = ["WindGustDir", "WindDir9am", "WindDir3pm"]
    df_model = pd.get_dummies(df_model, columns=wind_cols, drop_first=True)

    X = df_model.drop(columns=["RainTomorrow"])
    y = df_model["RainTomorrow"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    num_features_to_scale = [c for c in num_features if c in X_train.columns]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[num_features_to_scale] = X_train[num_features_to_scale].astype(np.float64)
    X_test[num_features_to_scale] = X_test[num_features_to_scale].astype(np.float64)
    X_train[num_features_to_scale] = scaler.fit_transform(X_train[num_features_to_scale])
    X_test[num_features_to_scale] = scaler.transform(X_test[num_features_to_scale])

    return (
        df, X_train, X_test, y_train, y_test,
        scaler, num_features_to_scale, medians, modes, location_means,
        list(X_train.columns)
    )


def train_all(X_train, y_train, X_test, y_test):
    models = {
        "Baseline (Majority)": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=RANDOM_STATE
        ),
    }

    gb_tuned = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=4,
        min_samples_split=10, subsample=0.8, random_state=RANDOM_STATE
    )
    models["Gradient Boosting (Tuned)"] = gb_tuned

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "f1", "roc_auc"]

    cv_results = {}
    test_results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        if name != "Baseline (Majority)":
            cv_out = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            cv_results[name] = {
                "accuracy_mean": cv_out["test_accuracy"].mean(),
                "accuracy_std": cv_out["test_accuracy"].std(),
                "f1_mean": cv_out["test_f1"].mean(),
                "f1_std": cv_out["test_f1"].std(),
                "roc_auc_mean": cv_out["test_roc_auc"].mean(),
                "roc_auc_std": cv_out["test_roc_auc"].std(),
            }

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        test_results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

    return models, cv_results, test_results


def main():
    print("=" * 60)
    print("  Rain Prediction — Model Training Pipeline")
    print("=" * 60)

    (
        df_raw, X_train, X_test, y_train, y_test,
        scaler, num_features_to_scale, medians, modes, location_means,
        feature_columns
    ) = load_and_prepare()

    models, cv_results, test_results = train_all(X_train, y_train, X_test, y_test)

    artifacts = {
        "models": models,
        "cv_results": cv_results,
        "test_results": test_results,
        "scaler": scaler,
        "num_features_to_scale": num_features_to_scale,
        "medians": medians,
        "modes": modes,
        "location_means": location_means,
        "feature_columns": feature_columns,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }

    joblib.dump(artifacts, "model_artifacts.joblib")
    print("\nAll artifacts saved to model_artifacts.joblib")
    print("Done.")


if __name__ == "__main__":
    main()
