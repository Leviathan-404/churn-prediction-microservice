from src.train import (
    data_preprocessing,
    build_transformer,
    build_pipeline,
    evaluate,
    train_and_save,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pandas as pd
import numpy as np
import joblib
import pytest


def test_data_preprocessing(sample_df: pd.DataFrame):
    X_train, X_test, y_train, y_test = data_preprocessing(sample_df)
    assert "Churn" not in X_train.columns
    assert "Churn" not in X_test.columns
    assert "customerID" not in X_train.columns
    assert len(X_train) + len(X_test) == len(sample_df)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert pd.api.types.is_numeric_dtype(X_train["TotalCharges"])
    assert pd.api.types.is_numeric_dtype(X_test["TotalCharges"])
    y = pd.concat([y_train, y_test])
    assert set(y.unique()).issubset({0, 1})
    assert not y.isna().any()


def test_build_transformer(sample_df):
    X_train, X_test, _, _ = data_preprocessing(sample_df)
    ct = build_transformer(X_train)
    assert isinstance(ct, ColumnTransformer)

    X_train_t = ct.fit_transform(X_train)
    X_test_t = ct.transform(X_test)

    assert X_train_t.shape[0] == len(X_train)
    assert X_test_t.shape[0] == len(X_test)
    assert X_test_t.shape[1] == X_train_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()

    cat_cols = X_test.select_dtypes(include=["object", "string", "category"]).columns
    if len(cat_cols) > 0:
        unseen_test = X_test.copy()
        unseen_test.loc[unseen_test.index[0], cat_cols[0]] = "UnseenTestCategory"
        unseen_t = ct.transform(unseen_test)
        assert unseen_t.shape == X_test_t.shape
        assert not np.isnan(unseen_t).any()


def test_build_pipeline(sample_df, tmp_path):
    X_train, X_test, y_train, _ = data_preprocessing(sample_df)
    ct = build_transformer(X_train)
    pipe = build_pipeline(ct)
    assert isinstance(pipe, Pipeline)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert len(preds) == len(X_test)
    assert set(np.unique(preds)).issubset({0, 1})
    assert not np.isnan(preds).any()

    model_path = tmp_path / "churn_pipeline.joblib"
    joblib.dump(pipe, model_path)
    loaded_pipeline = joblib.load(model_path)

    reloaded_preds = loaded_pipeline.predict(X_test)
    np.testing.assert_array_equal(preds, reloaded_preds)


def test_evaluate(sample_df, capsys):
    X_train, _, y_train, _ = data_preprocessing(sample_df)
    ct = build_transformer(X_train)
    pipe = build_pipeline(ct)
    cv_scores = evaluate(pipe, X_train, y_train)
    read_results = capsys.readouterr()
    assert len(read_results.out) > 0


def test_train_and_save(sample_df, tmp_path, capsys):
    """End-to-end train_and_save writes a valid pipeline artifact and logs report."""
    csv_path = tmp_path / "sample_churn.csv"
    model_dir = tmp_path / "models"
    sample_df.to_csv(csv_path, index=False)
    train_and_save(file_path=csv_path, model_dir=model_dir)

    artifact_path = model_dir / "churn_pipeline.pkl"
    assert artifact_path.exists()

    loaded_pipe = joblib.load(artifact_path)
    _, X_test, _, _ = data_preprocessing(sample_df)
    preds = loaded_pipe.predict(X_test)

    assert len(preds) == len(X_test)
    assert set(np.unique(preds)).issubset({0, 1})

    captured = capsys.readouterr()
    assert "Test Set Classification Report:" in captured.out
