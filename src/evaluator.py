"""Model training, tuning, and evaluation routines."""

from __future__ import annotations

import logging
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

LOGGER = logging.getLogger(__name__)


def f1_settings(classes) -> dict:
    """Two classes: score the last one in sorted order (1, True, "yes"). More: average over all classes."""
    if len(classes) == 2:
        return {"average": "binary", "pos_label": classes[1], "zero_division": 0}
    return {"average": "macro", "zero_division": 0}


class ModelEvaluator:
    """Run model selection workflows with grid search and ranking."""

    def __init__(self, cv_folds: int = 5, n_jobs: int = -1):
        self.cv_folds = cv_folds
        self.n_jobs = n_jobs

    @staticmethod
    def _roc_auc(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
        """ROC-AUC, averaged one-vs-rest and weighted by class size for more than two classes."""
        scores = model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)
        if len(model.classes_) == 2:
            return float(roc_auc_score(y == model.classes_[1], scores[:, 1] if scores.ndim == 2 else scores))
        return float(roc_auc_score(label_binarize(y, classes=model.classes_), scores, average="weighted"))

    def iter_models(
        self,
        model_configs: dict,
        preprocessor,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Iterator[tuple[dict, Pipeline]]:
        """Tune each candidate and yield its scores and fitted pipeline as soon as it is ready."""
        settings = f1_settings(np.unique(y_train))

        for model_name, config in model_configs.items():
            LOGGER.info("Training %s", model_name)
            search = GridSearchCV(
                estimator=Pipeline(steps=[("preprocessor", preprocessor), ("classifier", config["estimator"])]),
                param_grid=config["param_grid"],
                scoring=make_scorer(f1_score, **settings),
                cv=self.cv_folds,
                n_jobs=self.n_jobs,
                error_score="raise",
            )
            search.fit(X_train, y_train)

            model = search.best_estimator_
            predicted = model.predict(X_test)
            folds = [
                float(search.cv_results_[f"split{i}_test_score"][search.best_index_]) for i in range(search.n_splits_)
            ]
            yield {
                "model": model_name,
                "best_params": search.best_params_,
                "cv_mean_f1": float(np.mean(folds)),
                "cv_std_f1": float(np.std(folds)),
                "cv_fold_f1": folds,
                "accuracy": float(accuracy_score(y_test, predicted)),
                "precision": float(precision_score(y_test, predicted, **settings)),
                "recall": float(recall_score(y_test, predicted, **settings)),
                "f1_score": float(f1_score(y_test, predicted, **settings)),
                "roc_auc": self._roc_auc(model, X_test, y_test),
            }, model

    def evaluate_models(self, *args, **kwargs) -> tuple[pd.DataFrame, Pipeline]:
        """Evaluate every candidate; the best is chosen by cross-validation, never by its test score."""
        results = list(self.iter_models(*args, **kwargs))
        best_model = max(results, key=lambda result: result[0]["cv_mean_f1"])[1]
        ranked = pd.DataFrame([record for record, _ in results])
        return ranked.sort_values("cv_mean_f1", ascending=False, kind="stable").reset_index(drop=True), best_model
