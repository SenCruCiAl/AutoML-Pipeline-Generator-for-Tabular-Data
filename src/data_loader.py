"""Data loading and preprocessing utilities for tabular datasets."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger(__name__)
MAX_CLASSES = 20


@dataclass
class DatasetBundle:
    """Container for split data and preprocessing pipeline."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer


class DataLoader:
    """Load datasets and create preprocessing pipeline."""

    def __init__(
        self,
        data_path: str | IO[str],
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5,
    ):
        self.data_path = data_path
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds

    def _load_dataframe(self) -> pd.DataFrame:
        if isinstance(self.data_path, (str, Path)):
            if not Path(self.data_path).exists():
                raise FileNotFoundError(f"Dataset not found: {self.data_path}")
            LOGGER.info("Loading dataset from %s", self.data_path)
        dataframe = pd.read_csv(self.data_path)
        if dataframe.empty:
            raise ValueError("Input dataset is empty.")
        if self.target_column not in dataframe.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in dataset.")
        if dataframe.shape[1] < 2:
            raise ValueError("The dataset needs at least one column besides the target.")

        labeled = dataframe.dropna(subset=[self.target_column])
        if len(labeled) < len(dataframe):
            LOGGER.warning("Dropped %s rows without a target value.", len(dataframe) - len(labeled))
        self._check_target(labeled[self.target_column])
        return labeled

    def _check_target(self, target: pd.Series) -> None:
        """Fail early, with a clear reason, when the target cannot be used for classification."""
        counts = target.value_counts()
        if len(counts) < 2:
            raise ValueError(f"Column '{self.target_column}' has fewer than 2 different values, so there is nothing to predict.")
        if len(counts) > MAX_CLASSES:
            raise ValueError(
                f"Column '{self.target_column}' has {len(counts)} different values. "
                f"This tool predicts categories, up to {MAX_CLASSES}."
            )
        needed = math.ceil((self.cv_folds + 1) / (1 - self.test_size))
        if counts.min() < needed:
            raise ValueError(
                f"Class '{counts.idxmin()}' has only {counts.min()} rows. Each class needs at least {needed}."
            )

    @staticmethod
    def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
        numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
        categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

        LOGGER.info(
            "Detected %s numeric and %s categorical features.",
            len(numeric_features),
            len(categorical_features),
        )

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numeric_features),
                ("cat", categorical_pipeline, categorical_features),
            ]
        )

    def prepare_data(self) -> DatasetBundle:
        """Load, split, and prepare preprocessing config for model training."""
        df = self._load_dataframe()
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        # SimpleImputer rejects bool columns, so treat true/false as categories
        X = X.astype({column: object for column in X.select_dtypes(include="bool")})

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        preprocessor = self._build_preprocessor(X_train)
        return DatasetBundle(X_train, X_test, y_train, y_test, preprocessor)
