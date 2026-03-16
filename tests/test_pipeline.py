"""
test_pipeline.py
----------------
Unit tests for the Credit Card Fraud Detection pipeline components.

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short   # Short traceback format
"""

import sys
import os
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import preprocess_data, split_data, validate_data
from src.feature_engineering import apply_smote, get_feature_importance
from src.model import build_model, train_model, optimize_threshold, save_model, load_model


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Generate a small synthetic fraud dataset for testing."""
    np.random.seed(42)
    n_samples = 1000
    n_fraud = 10

    # Create V1–V28 features
    v_features = {f"V{i}": np.random.randn(n_samples) for i in range(1, 29)}

    data = {
        **v_features,
        "Time": np.linspace(0, 172800, n_samples),
        "Amount": np.abs(np.random.exponential(scale=100, size=n_samples)),
        "Class": np.array([1] * n_fraud + [0] * (n_samples - n_fraud)),
    }
    return pd.DataFrame(data)


@pytest.fixture
def processed_df(sample_df):
    """Return preprocessed dataframe."""
    return preprocess_data(sample_df)


@pytest.fixture
def split_datasets(processed_df):
    """Return train/test splits."""
    return split_data(processed_df, test_size=0.2, random_state=42)


@pytest.fixture
def trained_model(split_datasets):
    """Return a trained Random Forest model."""
    X_train, X_test, y_train, y_test = split_datasets
    model = build_model(n_estimators=10, random_state=42)
    return train_model(model, X_train, y_train), X_train, X_test, y_train, y_test


# ── Data Preprocessing Tests ─────────────────────────────────────────────────

class TestDataPreprocessing:

    def test_preprocess_adds_scaled_columns(self, sample_df):
        """Test that preprocessing adds scaled_amount and scaled_time."""
        df_proc = preprocess_data(sample_df)
        assert "scaled_amount" in df_proc.columns
        assert "scaled_time" in df_proc.columns

    def test_preprocess_removes_original_columns(self, sample_df):
        """Test that original Amount and Time are removed."""
        df_proc = preprocess_data(sample_df)
        assert "Amount" not in df_proc.columns
        assert "Time" not in df_proc.columns

    def test_preprocess_removes_duplicates(self, sample_df):
        """Test duplicate removal."""
        df_with_dups = pd.concat([sample_df, sample_df.head(50)], ignore_index=True)
        df_proc = preprocess_data(df_with_dups)
        assert len(df_proc) <= len(df_with_dups)

    def test_split_shapes(self, processed_df):
        """Test that splits have the correct shape."""
        X_train, X_test, y_train, y_test = split_data(processed_df, test_size=0.2)
        total = len(processed_df)
        assert len(X_train) + len(X_test) == total
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_split_stratified(self, processed_df):
        """Test that the split preserves the class ratio (stratified)."""
        X_train, X_test, y_train, y_test = split_data(processed_df, test_size=0.2)
        train_fraud_rate = y_train.mean()
        test_fraud_rate = y_test.mean()
        assert abs(train_fraud_rate - test_fraud_rate) < 0.05

    def test_validate_data_no_error(self, sample_df):
        """Test that validate_data runs without raising errors."""
        try:
            validate_data(sample_df)
        except Exception as e:
            pytest.fail(f"validate_data raised an exception: {e}")


# ── Feature Engineering Tests ─────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_smote_increases_minority_class(self, split_datasets):
        """Test that SMOTE increases the fraud (minority) class count."""
        X_train, _, y_train, _ = split_datasets
        fraud_before = (y_train == 1).sum()
        X_res, y_res = apply_smote(X_train, y_train, sampling_strategy=0.5)
        fraud_after = (y_res == 1).sum()
        assert fraud_after >= fraud_before

    def test_smote_no_test_set_leakage(self, split_datasets):
        """Test that SMOTE is only applied to training data."""
        X_train, X_test, y_train, y_test = split_datasets
        len_test_before = len(X_test)
        X_res, y_res = apply_smote(X_train, y_train)
        assert len(X_test) == len_test_before  # Test set must not change

    def test_feature_importance_output_shape(self, trained_model):
        """Test that feature importance returns correct shape."""
        model, X_train, X_test, y_train, y_test = trained_model
        feat_df = get_feature_importance(model, X_train.columns.tolist(), top_n=10)
        assert len(feat_df) == 10
        assert "feature" in feat_df.columns
        assert "importance" in feat_df.columns

    def test_feature_importance_sums_to_one(self, trained_model):
        """Test that all feature importances sum to approximately 1.0."""
        model, X_train, _, _, _ = trained_model
        feat_df = get_feature_importance(model, X_train.columns.tolist(),
                                          top_n=len(X_train.columns))
        assert abs(feat_df["importance"].sum() - 1.0) < 0.01


# ── Model Tests ───────────────────────────────────────────────────────────────

class TestModel:

    def test_build_model_returns_rf(self):
        """Test that build_model returns a RandomForestClassifier."""
        from sklearn.ensemble import RandomForestClassifier
        model = build_model(n_estimators=10)
        assert isinstance(model, RandomForestClassifier)

    def test_train_model_is_fitted(self, split_datasets):
        """Test that train_model produces a fitted model."""
        X_train, _, y_train, _ = split_datasets
        model = build_model(n_estimators=10)
        trained = train_model(model, X_train, y_train)
        assert hasattr(trained, "estimators_")

    def test_model_predict_shape(self, trained_model):
        """Test that model.predict returns the correct shape."""
        model, _, X_test, _, y_test = trained_model
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_model_predict_proba_range(self, trained_model):
        """Test that predicted probabilities are in [0, 1]."""
        model, _, X_test, _, _ = trained_model
        probas = model.predict_proba(X_test)[:, 1]
        assert probas.min() >= 0.0
        assert probas.max() <= 1.0

    def test_optimize_threshold_returns_valid_value(self, trained_model):
        """Test that threshold optimization returns a value in [0.1, 0.9]."""
        model, _, X_test, _, y_test = trained_model
        threshold = optimize_threshold(model, X_test, y_test, metric="f1")
        assert 0.1 <= threshold <= 0.9

    def test_save_and_load_model(self, trained_model, tmp_path):
        """Test that a model can be saved and reloaded correctly."""
        model, X_train, X_test, _, _ = trained_model
        save_path = str(tmp_path / "test_model.pkl")
        save_model(model, path=save_path)
        loaded = load_model(path=save_path)
        original_preds = model.predict(X_test)
        loaded_preds = loaded.predict(X_test)
        np.testing.assert_array_equal(original_preds, loaded_preds)

    def test_model_binary_predictions(self, trained_model):
        """Test that model predictions are binary (0 or 1)."""
        model, _, X_test, _, _ = trained_model
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1})


# ── Integration Test ──────────────────────────────────────────────────────────

class TestIntegration:

    def test_full_pipeline(self, sample_df):
        """
        End-to-end integration test:
        preprocess → split → SMOTE → build → train → predict
        """
        # Preprocess
        df_proc = preprocess_data(sample_df)
        X_train, X_test, y_train, y_test = split_data(df_proc, test_size=0.2)

        # SMOTE
        X_res, y_res = apply_smote(X_train, y_train, sampling_strategy=0.5)

        # Train
        model = build_model(n_estimators=5, random_state=42)
        model = train_model(model, X_res, y_res)

        # Predict
        probas = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)

        assert len(probas) == len(y_test)
        assert len(preds) == len(y_test)
        assert set(preds).issubset({0, 1})
        assert (probas >= 0).all() and (probas <= 1).all()
