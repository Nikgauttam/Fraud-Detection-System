from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationResult:
    model_name: str
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    false_positives: int
    false_negatives: int
    total_cost: float
    threshold: float

    def __str__(self) -> str:
        return (
            f"\n{'='*52}\n"
            f"  Model          : {self.model_name}\n"
            f"{'='*52}\n"
            f"  Precision      : {self.precision:.4f}\n"
            f"  Recall         : {self.recall:.4f}\n"
            f"  F1 Score       : {self.f1:.4f}\n"
            f"  ROC-AUC        : {self.roc_auc:.4f}\n"
            f"  PR-AUC         : {self.pr_auc:.4f}\n"
            f"  False Positives: {self.false_positives}\n"
            f"  False Negatives: {self.false_negatives}\n"
            f"  Total Cost     : ${self.total_cost:,.0f}\n"
            f"  Threshold      : {self.threshold:.6f}\n"
        )


def find_optimal_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the F1-optimal classification threshold for the given scores.

    Always call this on a validation set, never on the final test set,
    to avoid threshold-selection leakage.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # precision/recall have one extra element; thresholds aligns with [:-1]
    f1 = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-8)
    return float(thresholds[np.argmax(f1)])


def evaluate_model(
    model_name: str,
    y_true: pd.Series,
    scores: np.ndarray,
    threshold: float,
    fp_cost: float = 1,
    fn_cost: float = 10,
) -> EvaluationResult:
    preds = (scores >= threshold).astype(int)
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    return EvaluationResult(
        model_name=model_name,
        precision=float(precision_score(y_true, preds, zero_division=0)),
        recall=float(recall_score(y_true, preds, zero_division=0)),
        f1=float(f1_score(y_true, preds, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, scores)),
        pr_auc=float(average_precision_score(y_true, scores)),
        false_positives=fp,
        false_negatives=fn,
        total_cost=float(fp_cost * fp + fn_cost * fn),
        threshold=threshold,
    )
