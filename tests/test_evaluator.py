import numpy as np
import pandas as pd
import pytest

from src.evaluator import EvaluationResult, evaluate_model, find_optimal_threshold


class TestFindOptimalThreshold:
    def test_separable_scores(self):
        y = np.array([0] * 90 + [1] * 10)
        scores = np.array([0.1] * 90 + [0.9] * 10)
        t = find_optimal_threshold(y, scores)
        assert 0.1 <= t <= 0.9

    def test_returns_float(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.2, 0.3, 0.7, 0.8])
        t = find_optimal_threshold(y, scores)
        assert isinstance(t, float)

    def test_threshold_in_score_range(self):
        y = np.array([0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        t = find_optimal_threshold(y, scores)
        assert scores.min() <= t <= scores.max()


class TestEvaluateModel:
    def test_perfect_classifier(self):
        y = pd.Series([0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.1, 0.9, 0.8])
        result = evaluate_model("test", y, scores, threshold=0.5)
        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.f1 == 1.0
        assert result.false_positives == 0
        assert result.false_negatives == 0

    def test_all_wrong(self):
        y = pd.Series([0, 0, 1, 1])
        scores = np.array([0.9, 0.9, 0.1, 0.1])
        result = evaluate_model("test", y, scores, threshold=0.5)
        assert result.precision == 0.0 or result.recall == 0.0

    def test_cost_calculation(self):
        # 1 FP (cost=1) + 1 FN (cost=10) = 11
        y = pd.Series([0, 0, 1, 1])
        scores = np.array([0.1, 0.9, 0.9, 0.1])
        result = evaluate_model("test", y, scores, threshold=0.5, fp_cost=1, fn_cost=10)
        assert result.false_positives == 1
        assert result.false_negatives == 1
        assert result.total_cost == pytest.approx(11.0)

    def test_result_has_all_fields(self):
        y = pd.Series([0, 1])
        scores = np.array([0.3, 0.7])
        result = evaluate_model("mymodel", y, scores, threshold=0.5)
        assert result.model_name == "mymodel"
        assert 0.0 <= result.precision <= 1.0
        assert 0.0 <= result.recall <= 1.0
        assert 0.0 <= result.f1 <= 1.0
        assert 0.0 <= result.roc_auc <= 1.0
        assert 0.0 <= result.pr_auc <= 1.0

    def test_str_representation(self):
        y = pd.Series([0, 1])
        scores = np.array([0.2, 0.8])
        result = evaluate_model("TestModel", y, scores, threshold=0.5)
        s = str(result)
        assert "TestModel" in s
        assert "Precision" in s
        assert "Recall" in s
        assert "F1" in s


class TestEvaluationResult:
    def test_dataclass_fields(self):
        r = EvaluationResult(
            model_name="x", precision=0.8, recall=0.9, f1=0.85,
            roc_auc=0.95, pr_auc=0.88, false_positives=5,
            false_negatives=2, total_cost=25.0, threshold=0.42,
        )
        assert r.model_name == "x"
        assert r.total_cost == 25.0
        assert r.threshold == 0.42
