# Cancer Risk Prediction

A Streamlit questionnaire interface using the supplied `cancerdata.csv` and Logistic Regression approach from the supplied notebook.

## Run locally

Keep `app.py`, `cancerdata.csv`, and `requirements.txt` in the same folder. In PowerShell or a terminal:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Model details

The original notebook's final model uses 11 predictors. This expanded version retains Logistic Regression but includes the other numeric predictor columns in the supplied CSV (22 predictors total), excluding the record index, patient ID, gender code, and target. It uses a 70/30 train/test split with `random_state=42` and displays held-out test accuracy.

The displayed confidence is the highest class probability returned by Logistic Regression. It is not a clinically calibrated probability and does not mean the person has that probability of cancer. The source dataset does not define the clinical interpretation of its ordinal feature scores; sliders therefore accept the dataset's numeric score ranges without claiming clinical meaning.

This is an educational project, not a diagnostic or screening tool. Do not use it to make medical decisions.
