# Heart Disease Classifier Demo

A Python and Streamlit portfolio project that classifies **fictional examples** using the historical UCI Cleveland Heart Disease dataset. It demonstrates reproducible data preparation, a scikit-learn pipeline, baseline comparison, holdout evaluation, and a simple web interface.

**Education only. Not clinically validated. Do not enter real patient information or use the output for health decisions.**

## Quick start

Use Python 3.11 or 3.12. From the repository directory, create a virtual environment:

| Windows PowerShell | macOS / Linux |
| --- | --- |
| `py -3.12 -m venv .venv` | `python3 -m venv .venv` |
| `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

Then run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL Streamlit prints. Leave the fictional defaults in the form and click **Classify fictional example**. The first classification downloads the public dataset and trains in memory. The demo does not send the form inputs to UCI or write them to disk.

To print the evaluation without using Streamlit:

```sh
python model.py
python -m unittest -v
```

For offline use, download [UCI's CSV](https://archive.ics.uci.edu/static/public/45/data.csv) once. Evaluate with `python model.py --data path/to/data.csv`. Before starting Streamlit, set `HEART_DATA_PATH` to the CSV path (`$env:HEART_DATA_PATH = 'path/to/data.csv'` in PowerShell or `export HEART_DATA_PATH='path/to/data.csv'` on macOS/Linux).

## How it works

1. Map UCI's `num` target to binary labels: 0 stays 0, and codes 1–4 map to 1.
2. Split the 303 records into 242 training and 61 test examples using a stratified 80/20 split with seed 42.
3. Fit median imputation and standardization for numeric features, and most-frequent imputation and one-hot encoding for categorical features. Preprocessing sees only training data.
4. Compare logistic regression with a majority-class baseline on the untouched holdout.

| Metric | Result from one fixed holdout |
| --- | ---: |
| Majority-class baseline balanced accuracy | 0.500 |
| Logistic regression balanced accuracy | 0.889 |
| Logistic regression ROC AUC | 0.966 |

With rows = actual label and columns = predicted label in order 0, 1, the confusion matrix was `[[28, 5], [2, 26]]`. These are sample results, not evidence of generalization: the dataset is small and historical, and the model was not externally validated, calibrated, or evaluated for subgroup performance.

The current app does not load the legacy pickle files, which are retained in repository history and are not needed to run the demo.

## Data source

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. [Dataset, column descriptions, and CC BY 4.0 license](https://doi.org/10.24432/C52P4X).
