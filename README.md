# AutoML Pipeline Generator for Tabular Data

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-GridSearchCV-F7931E?logo=scikitlearn&logoColor=white)
[![CI](https://github.com/SenCruCiAl/AutoML-Pipeline-Generator-for-Tabular-Data/actions/workflows/ci.yml/badge.svg)](https://github.com/SenCruCiAl/AutoML-Pipeline-Generator-for-Tabular-Data/actions)

Give it a CSV and the column to predict. It cleans the data, tunes and compares five classifiers, checks the winner on unseen rows and saves it. Use it in the browser or from the command line.

![The web page: five models ranked by score with logistic regression first, then its results on 114 unseen rows](docs/screenshot.png)

## Project Overview

This project takes a CSV dataset and target column, then:

1. Loads and validates data.
2. Builds a robust preprocessing pipeline:
   - Missing value imputation
   - Categorical feature encoding
   - Numeric standardization
3. Generates multiple candidate ML models.
4. Runs `GridSearchCV` for each candidate.
5. Selects the best model by **cross-validated F1** on the training rows.
6. Scores the models on held-out test rows, which play no part in the choice.
7. Saves the ranking and the best model to disk.

## Architecture

```text
├── data/
│   ├── breast_cancer.csv
│   └── create_sample_dataset.py
├── src/
│   ├── data_loader.py
│   ├── model_generator.py
│   ├── evaluator.py
│   ├── utils.py
│   ├── app.py
│   └── main.py
├── web/
│   └── index.html
├── tests/
├── results/
├── models/
├── requirements.txt
├── docs/
├── README.md
└── .gitignore
```

### Module Responsibilities

- `data_loader.py`: Data ingestion, validation, train/test split, and preprocessing pipeline creation.
- `model_generator.py`: Candidate classifier and parameter-grid definitions.
- `evaluator.py`: Grid-search training, cross-validation, and metric computation.
- `utils.py`: Logging setup and filesystem helpers.
- `main.py`: CLI entrypoint orchestrating end-to-end workflow.
- `app.py`: Local web server for `web/index.html`, using only the Python standard library.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

### In the browser

```bash
python src/app.py
```

Open http://127.0.0.1:8060, then:

1. Choose a CSV, or keep the breast-cancer sample.
2. Click the column to predict. Columns with 2 to 20 different values can be chosen.
3. Select **Compare models**. Each model's five cross-validation scores appear as it finishes (about 25 seconds in total for the sample).
4. Read the final check: what the winner got right and wrong on rows it had never seen.

The winner is saved to `models/best_model.pkl`. The page runs only on your computer, and handles files up to 10,000 rows
and 20 MB.

### From the command line

From the repository root:

```bash
python src/main.py --data data/breast_cancer.csv --target target
```

### CLI Options

- `--data`: Path to CSV file.
- `--target`: Target column name.
- `--test-size`: Test split ratio (default: `0.2`).
- `--cv`: Number of cross-validation folds (default: `5`).
- `--random-state`: Random seed (default: `42`).
- `--results-dir`: Directory for outputs (default: `results`).
- `--models-dir`: Directory for model artifacts (default: `models`).
- `--log-level`: Logging verbosity (default: `INFO`).

## Results (bundled breast-cancer dataset, 569 rows)

| Model | CV F1 (decides the winner) | Test F1 | Test accuracy | Test ROC-AUC |
|---|---|---|---|---|
| **LogisticRegression** | **0.985** | 0.979 | 0.974 | 0.996 |
| SVM | 0.981 | 0.979 | 0.974 | 0.995 |
| KNN | 0.977 | 0.980 | 0.974 | 0.988 |
| GradientBoosting | 0.977 | 0.959 | 0.947 | 0.991 |
| RandomForest | 0.967 | 0.966 | 0.956 | 0.993 |

The top scores are close, so on this dataset several models would do about equally well.

![Model comparison](docs/model_comparison.png)

## Example Output

After successful execution:

- `results/results.csv`: Ranked model comparison table.
- `results/model_comparison.png`: F1 of each cross-validation fold, with the mean.
- `models/best_model.pkl`: Persisted best model.

Example result table columns:

- `model`
- `best_params`
- `accuracy`
- `precision`
- `recall`
- `f1_score`
- `roc_auc`
- `cv_mean_f1`
- `cv_std_f1`
- `cv_fold_f1`

## Tests

```bash
pip install pytest
python -m pytest tests
```

## Limits

- Classification only: the target needs 2 to 20 different values.
- With two classes, F1 counts the last one in sorted order as positive. With more, it averages over all classes.

## Future Improvements

- Add support for regression workflows.
- Add experiment tracking (e.g., MLflow).
- Introduce parallelized model search strategies (RandomizedSearchCV/Optuna).
- Export automated HTML reports.

## Notes

- A sample breast-cancer CSV is included at `data/breast_cancer.csv`.
- If you need to regenerate it directly from sklearn, run:

```bash
python data/create_sample_dataset.py
```
