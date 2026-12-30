# Stroke Prediction Model in R

An end-to-end machine learning project that builds, evaluates, and deploys a stroke prediction model in R using the [tidymodels](https://www.tidymodels.org/) framework. The final model is served as a REST API via [`plumber`](https://www.rplumber.io/) and [`vetiver`](https://vetiver.rstudio.com/).

According to the World Health Organization (WHO), stroke is the 2nd leading cause of death globally, responsible for approximately 11% of total deaths. This project uses clinical and demographic features to predict whether a patient is likely to suffer a stroke.

![Shiny app: a 67-year-old with heart disease and high glucose has a 13.2% stroke probability, against 4.9% for the average patient](docs/shiny.png)

## Project Structure

```
stroke-prediction/
├── stroke-prediction/
│   ├── Build-deploy-stroke-prediction-model-R.Rmd  # Main analysis notebook
│   ├── Build-deploy-stroke-prediction-model-R.html # Rendered report
│   ├── healthcare-dataset-stroke-data.csv          # Source dataset (5,110 records)
│   ├── plumber.R                                   # Auto-generated REST API
│   └── model_board/                                # Pinned model (created when you knit; not committed)
├── docs/                                           # Screenshots
└── README.md
```

## Dataset

The dataset contains 5,110 patient records with the following features:

| Feature | Description |
| --- | --- |
| `gender` | Male / Female / Other |
| `age` | Age in years |
| `hypertension` | 0 = no, 1 = yes |
| `heart_disease` | 0 = no, 1 = yes |
| `ever_married` | Yes / No |
| `work_type` | Private / Self-employed / Govt_job / children / Never_worked |
| `Residence_type` | Urban / Rural |
| `avg_glucose_level` | Average glucose level in blood |
| `bmi` | Body mass index |
| `smoking_status` | never smoked / formerly smoked / smokes / Unknown |
| `stroke` | **Target** — 1 = stroke, 0 = no stroke |

Note: the data is severely imbalanced — only ~4.9% of patients had a stroke.

## Methodology

1. **Exploratory Data Analysis** — missing value analysis, class distribution, age/glucose/BMI patterns, and correlations.
2. **Preprocessing** — median imputation for BMI, one-hot encoding, normalization, and **SMOTE** applied inside each CV fold to address class imbalance without leakage.
3. **Modelling** — three classifiers tuned via 5-fold stratified cross-validation:
   - Logistic Regression (L1 / `glmnet`)
   - Random Forest (`ranger`)
   - XGBoost (`xgboost`)
4. **Evaluation** — compared by ROC AUC; the best model is evaluated on a held-out test set with accuracy, sensitivity, specificity, F1, and ROC AUC.
5. **Probability correction** — SMOTE's 50/50 class balance inflates the model's scores, so they are rescaled to the real stroke rate before being shown as probabilities.
6. **Deployment** — the model with the best cross-validated ROC AUC is refit on all the data, pinned with `vetiver` as `stroke_prediction_model`, and exposed via a `plumber` API.

## Getting Started

### Prerequisites

- R ≥ 4.2
- (Optional) RStudio

### Install Dependencies

The Rmd installs missing packages automatically, but you can pre-install them:

```r
install.packages(c(
  "tidyverse", "tidymodels", "skimr", "naniar",
  "themis", "glmnet", "ranger", "xgboost", "corrplot",
  "vetiver", "plumber", "pins", "gt", "vip", "future"
))
```

### Reproduce the Analysis

Open `stroke-prediction/Build-deploy-stroke-prediction-model-R.Rmd` in RStudio and knit it, or render from the command line:

```r
rmarkdown::render("stroke-prediction/Build-deploy-stroke-prediction-model-R.Rmd")
```

This takes about two minutes on four cores. It will re-train the models, regenerate the report, and re-pin the model into `model_board/`.

### Serve the Model API

```r
pr <- plumber::plumb("stroke-prediction/plumber.R")
pr$run(port = 8000)
```

Then open `http://127.0.0.1:8000/__docs__/` for the interactive API documentation.

### Run the Shiny App

The app in the screenshot is the notebook's `deploy-shiny` chunk, which is not run when knitting. In RStudio, run all the chunks above it and then the chunk itself.

### Example Prediction Request

```r
library(httr2)

# The API takes a JSON array of patients (one object per row), so wrap even a
# single patient in a list.
resp <- request("http://127.0.0.1:8000/predict") |>
  req_body_json(list(list(
    gender            = "Male",
    age               = 67,
    hypertension      = "0",
    heart_disease     = "1",
    ever_married      = "Yes",
    work_type         = "Private",
    Residence_type    = "Urban",
    avg_glucose_level = 228.69,
    bmi               = 36.6,
    smoking_status    = "formerly smoked"
  ))) |>
  req_perform()

resp_body_json(resp)
#> [[1]]
#> [[1]]$.pred_class
#> [1] "stroke"
```

The response holds the predicted class for each patient. A bare object (not in an array) gets an HTTP 500 from the vetiver endpoint.

## Key Findings

- **Age** is the single strongest predictor — stroke risk rises sharply after age 60.
- **Average glucose level** is the next most important feature, consistent with clinical literature. Hypertension and heart disease keep small weights in the deployed model, and its lasso penalty drops BMI, gender, residence type and marital status entirely.
- **Logistic regression** had the best cross-validated ROC AUC (0.842, against 0.823 for XGBoost and 0.805 for Random Forest in the committed report), so it is the model evaluated on the test set and deployed. The notebook picks the winner from the CV table, so a re-run that ranks the models differently deploys that model instead.
- On the held-out test set the deployed model has a ROC AUC of 0.819 and, at the default 0.5 threshold, a sensitivity of 0.78 and a specificity of 0.72: it catches most strokes at the cost of many false alarms. See the threshold note under Limitations.

- **Scores are not probabilities.** Test patients scored around 80% had a stroke 17% of the time. After the correction, predicted and actual rates agree closely:

![Table of test patients by score band: mean score, corrected probability and actual stroke rate](docs/calibration.png)

![ROC curve of the deployed logistic regression on the test set, AUC 0.8188](docs/roc.png)

## Limitations

- At the default threshold only 12% of the patients flagged in the test set had a stroke. A lower threshold (e.g., 0.3) would miss fewer strokes but raise still more false alarms.
- BMI is missing for ~3.9% of records; more sophisticated imputation (k-NN, MICE) could help.
- Feature importance reflects predictive correlation, not clinical causation.
- The model should be externally validated on a prospective dataset before any clinical use.

## License

This project is provided for educational and research purposes. The dataset is from the publicly available [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## Author

**DJ Leamen**
