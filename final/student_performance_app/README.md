# Student Performance Prediction - Streamlit app

Interactive demo of our notebook (`Student_Performance_Prediction_Final.ipynb`) on the UCI Student Performance data
(Mathematics: 395 students, Portuguese: 649 students).

## Install and run (Windows)

Open **Command Prompt** (or PowerShell) in the project folder and run:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

* Next time you only need the first line below `activate`, then the last command.
* PowerShell says "running scripts is disabled"? Use Command Prompt, or run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
* `ModuleNotFoundError: No module named 'plotly'` means step 3 was skipped or done in another Python.
  Run `python -m pip install -r requirements.txt` again with the same `python` you use to start the app.
* The first page load trains the models (about 10 seconds). After that pages open instantly.

## Pages

| Page | What it shows |
|---|---|
| Home | Project intro, 4 numbers from the data, one real result per task |
| Dataset & EDA | Overview and quality check, final grades, study time, absences, G1/G2 vs G3 |
| Regression | Predict G3. Model comparison, error metrics, actual vs predicted, feature importance |
| Classification | Predict Low / Medium / High, with or without G1/G2. Model comparison, confusion matrix, feature importance |
| Clustering | K-Means, Agglomerative, DBSCAN: choice of K, silhouette, PCA plot, cluster profiles |

Every page separates **Finding** (calculated from the data) from **Interpretation** (our reading, not proof).

## What changed in this simplified version

**Removed** (not in the notebook, or repeated information): Model Comparison page, Insights page, the model drop-downs,
Linear Regression "what moved the prediction" bars, class probability bars, the free scatter tool, the 33x33 heatmap, row filters and CSV download,
extra charts (cluster-size bars, grade lines, study-time bars, grouped metric bars), DBSCAN parameter table, and 4 helper files.

**Merged**: Dataset Explorer + EDA became one page. Comparisons now sit inside the Regression, Classification and Clustering pages.
Helper files went from 9 to 6.

**Kept**: all notebook models and results, the notebook's preprocessing, the prediction forms, the palette and styling.

**Fixed**: the Home card said "31 inputs + G3". The correct count is 30 student attributes + G1, G2, G3 (33 columns).
The app now shows a clear install message if a package is missing and works with older and newer Streamlit versions (1.40+).

## Missing academic requirement

**Factor Analysis is not in our notebook** (the notebook only uses PCA to draw cluster plots). We did not add a Factor Analysis page,
because the app must only show work we actually did. If the course requires it, it should be done in the notebook first
(choice of variables, number of factors, rotation) and then shown here.

## How the app stays consistent with the notebook

`utils/ml_core.py` repeats the notebook's methodology: same cleaned CSVs, preprocessing, splits, parameters and random seeds.
Its results were compared with the tables saved inside the notebook (regression, classification, clustering) and match.
New students are encoded with the same function used in training. G3 is never an input.
The notebook does not save trained models, so the app trains them once at startup and keeps them in memory.
Numbers were checked with scikit-learn 1.9; other versions can differ slightly in later decimals.

## Files

```
app.py                  page setup, menu, missing-package message
pages/                  0_Home, 1_Dataset_and_EDA, 2_Regression, 3_Classification, 4_Clustering
utils/ml_core.py        notebook methodology + prediction (no Streamlit code)
utils/features.py       column meanings and the student input form
utils/loaders.py        cached data and model loading
utils/charts.py         Plotly charts
utils/ui.py             CSS, cards, tables
utils/config.py         colours and notebook settings
assets/style.css        styling
data/                   clean_mat.csv, clean_por.csv
```

## Before presenting: be ready to explain

1. **Why G1 and G2 are inputs**, why predictions depend on them, and what the "without G1/G2" experiment shows.
2. **How the Low / Medium / High classes are made** (G3 cutoffs 9 and 14) and that they are our own choice.
3. **Train/test split**, and why the test set is never used for training. Regression picks the model with cross-validation;
   classification compared models on the test set, so its best score can be slightly optimistic.
4. **What MAE, RMSE, R², accuracy, macro F1, silhouette and ARI mean** (each page has a short explanation).
5. **Why we compare against a Baseline / Dummy model.**
6. **One-hot encoding** of Mjob, Fjob, reason and guardian, and why plain numbers would imply a false order.
7. **Feature importance is not causation.**
8. **Clustering is unsupervised**: G3 is not used to form clusters, silhouette scores are low, groups overlap, and none is called "at-risk".
9. **PCA is only for drawing** the 13-dimensional clusters in 2D.
10. **Factor Analysis is not implemented** (see above). Know your answer if the professor asks.
11. Math and Portuguese share some students, so they are modelled separately.
