"""Check data validation, label handling and, above all, how the best model is chosen."""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import DataLoader  # noqa: E402
from evaluator import ModelEvaluator  # noqa: E402
from model_generator import get_model_configs  # noqa: E402


def make_csv(labels, n=150):
    """Rows whose label depends on x, plus a text, a true/false and a partly empty column."""
    rng = np.random.default_rng(0)
    group = np.arange(n) % len(labels)
    frame = pd.DataFrame(
        {
            "x": group + rng.normal(0, 0.2, n),
            "city": rng.choice(["Pune", "Delhi"], n),
            "member": rng.random(n) > 0.5,
            "age": np.where(rng.random(n) > 0.1, rng.normal(40, 5, n), np.nan),
            "label": np.array(labels, dtype=object)[group],
        }
    )
    return io.StringIO(frame.to_csv(index=False))


def evaluate(csv, configs, cv=3):
    data = DataLoader(csv, "label", cv_folds=cv).prepare_data()
    return ModelEvaluator(cv, n_jobs=1).evaluate_models(
        configs, data.preprocessor, data.X_train, data.y_train, data.X_test, data.y_test
    )


@pytest.mark.parametrize("labels", [[0, 1], ["no", "yes"], ["red", "green", "blue"]])
def test_every_model_handles_number_text_and_multiclass_labels(labels):
    results, best = evaluate(make_csv(labels), get_model_configs())
    assert len(results) == 5
    assert results["cv_mean_f1"].iloc[0] > 0.95
    assert results["roc_auc"].between(0.9, 1).all()
    assert set(best.classes_) == set(labels)


def test_best_model_is_chosen_by_cross_validation_not_by_test_score(monkeypatch):
    configs = {
        "good_cv": {"estimator": LogisticRegression(), "param_grid": {}},
        "lucky_on_test": {"estimator": DummyClassifier(), "param_grid": {}},
    }
    original = ModelEvaluator.iter_models

    def rigged(self, *args, **kwargs):
        for record, model in original(self, *args, **kwargs):
            yield {**record, "f1_score": 1.0 if record["model"] == "lucky_on_test" else 0.5}, model

    monkeypatch.setattr(ModelEvaluator, "iter_models", rigged)
    results, best = evaluate(make_csv([0, 1]), configs)
    assert results["model"].iloc[0] == "good_cv"
    assert isinstance(best.named_steps["classifier"], LogisticRegression)


@pytest.mark.parametrize(
    "csv,message",
    [
        ("a,label\n" + "1,x\n" * 30, "fewer than 2"),
        ("a,label\n" + "".join(f"1,{i}\n" for i in range(50)), "50 different values"),
        ("a,label\n" + "1,x\n" * 30 + "1,y\n" * 2, "only 2 rows"),
        ("a,b\n1,2\n", "not found"),
        ("label\nx\ny\n", "at least one column"),
    ],
)
def test_unusable_data_is_explained(csv, message):
    with pytest.raises(ValueError, match=message):
        DataLoader(io.StringIO(csv), "label").prepare_data()


def test_rows_without_a_label_are_dropped():
    data = DataLoader(io.StringIO("a,label\n" + "1,x\n2,y\n" * 20 + "3,\n"), "label").prepare_data()
    assert len(data.X_train) + len(data.X_test) == 40
