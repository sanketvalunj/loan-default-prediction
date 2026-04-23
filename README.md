# Loan default prediction

Machine learning project scaffold for exploring data, engineering features, training models, and serving predictions via a small API.

## Layout

- `data/raw/` — raw datasets
- `data/processed/` — cleaned and transformed data
- `notebooks/` — exploratory and modeling notebooks
- `src/` — reusable Python modules for preprocessing, features, training, evaluation, and inference
- `models/` — saved `model.pkl` and `scaler.pkl` (replace placeholders after training)
- `app/` — web API entrypoint
- `reports/` — `report.pdf` (replace the empty placeholder with an exported report) and `figures/`

## Setup

```bash
cd loan-default-prediction
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

- **Preprocess:** `python src/data_preprocessing.py`
- **Train:** `python src/train_model.py`
- **Streamlit:** `streamlit run app/app.py`

## XGBoost and hyperparameter tuning

Training compares logistic regression, decision tree, random forest, and a **tuned boosting** model. The booster uses **XGBoost** with `RandomizedSearchCV` (`scoring="accuracy"`) when it loads correctly; otherwise it falls back to sklearn **`HistGradientBoostingClassifier`** with the same search. The **best test accuracy** model is saved to `models/model.pkl`.

On **macOS**, XGBoost often needs OpenMP:

```bash
brew install libomp
```

Then reinstall/use your venv and `pip install -r requirements.txt` as usual.
