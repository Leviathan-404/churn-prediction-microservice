# Import the required libraries
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
)
from pathlib import Path
from xgboost import XGBClassifier
import logging
import joblib

churn_mapping = {"No": 0, "Yes": 1}

random_state = 42

logger = logging.getLogger(__name__)


def data_loading(file_path: Path):
    df = pd.read_csv(file_path)
    logger.info("CSV file loaded successfully")
    return df


def data_preprocessing(df: pd.DataFrame):
    logger.info("Preprocessing the data")
    # Changing the TotalCharges column into float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Removing unnecessary column
    df.drop(columns="customerID", errors="ignore")
    # Splitting the dataset into feature and target columns
    X = df.drop(columns=["Churn"], errors="ignore")
    y = df["Churn"].map(churn_mapping)
    logger.info("Splitting the data into training and testing sets")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_transformer(X_train):
    cat_cols = X_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    ct = ColumnTransformer(
        [
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
                cat_cols,
            ),
            ("imputer", SimpleImputer(strategy="median"), num_cols),
        ],
        remainder="drop",
    )
    return ct


def build_pipeline(ct: ColumnTransformer):
    logger.info("Building the XGBoost Classifier Model")
    xgb_model = XGBClassifier(
        n_estimators=50,
        learning_rate=0.1,
        max_depth=4,
        scale_pos_weight=1.5,
        random_state=random_state,
        objective="binary:logistic",
    )
    logger.info(
        "Building the pipeline to encompass the columntransformer as well as the model"
    )
    pipeline = Pipeline(
        steps=[("encoder_transformer", ct), ("model", xgb_model)], verbose=False
    )
    return pipeline


def evaluate(pipeline: Pipeline, X_train, y_train):
    # Splitting the training data into training and validation sets to evaluate the model's performance during training
    logger.info("Stratifying the datasets so each class is represented")
    min_class_count = int(pd.Series(y_train).value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError(
            "Need at least 2 samples per class for stratified cross-validation."
        )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    logger.info("Evaluating the cross validation scores")
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, n_jobs=-1, scoring="balanced_accuracy"
    )
    print(f"Balanced Accuracy Per Fold: {np.round(cv_scores, 4)}")
    print(f"Mean Balanced Accuracy: {cv_scores.mean():.4f}")
    y_pred = cross_val_predict(pipeline, X_train, y_train, cv=cv, n_jobs=-1)
    print(
        f"Cross Validation Set Classification Report:\n"
        f"{classification_report(y_train, y_pred, target_names=churn_mapping.keys(), zero_division=0)}"
    )


def train_and_save(file_path: Path, model_dir: Path = Path("models")):
    data = data_loading(file_path)
    X_train, X_test, y_train, y_test = data_preprocessing(data)
    transformer = build_transformer(X_train)
    pipeline = build_pipeline(transformer)
    evaluate(pipeline, X_train, y_train)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print(
        f"Test Set Classification Report: {classification_report(y_test, y_pred, target_names=churn_mapping.keys(), zero_division=0,)}"
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = model_dir / "churn_pipeline.pkl"
    joblib.dump(pipeline, pipeline_path)
    logger.info("Saved the pipeline to %s", pipeline_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s: %(message)s"
    )
    train_and_save(Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv"))
