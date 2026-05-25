# Stroke Prediction Model in R

An end-to-end machine learning project that builds, evaluates, and deploys a stroke prediction model in R using the [tidymodels](https://www.tidymodels.org/) framework. The final model is served as a REST API via [`plumber`](https://www.rplumber.io/) and [`vetiver`](https://vetiver.rstudio.com/).

According to the World Health Organization (WHO), stroke is the 2nd leading cause of death globally, responsible for approximately 11% of total deaths. This project uses clinical and demographic features to predict whether a patient is likely to suffer a stroke.

## Project Structure

```
stroke-prediction/
├── stroke-prediction/
│   ├── Build-deploy-stroke-prediction-model-R.Rmd  # Main analysis notebook
│   ├── Build-deploy-stroke-prediction-model-R.html # Rendered report
│   ├── healthcare-dataset-stroke-data.csv          # Source dataset (5,110 records)
│   ├── plumber.R                                   # Auto-generated REST API
│   └── model_board/                                # Versioned model artifacts (pinned via `pins`)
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
5. **Deployment** — the final Random Forest workflow is pinned with `vetiver` and exposed via a `plumber` API.

## Getting Started

### Prerequisites

- R ≥ 4.2
- (Optional) RStudio

### Install Dependencies

The Rmd installs missing packages automatically, but you can pre-install them:

```r
install.packages(c(
  "tidyverse", "tidymodels", "skimr", "naniar",
  "themis", "ranger", "xgboost", "corrplot",
  "vetiver", "plumber", "pins", "gt", "vip"
))
```

### Reproduce the Analysis

Open `stroke-prediction/Build-deploy-stroke-prediction-model-R.Rmd` in RStudio and knit it, or render from the command line:

```r
rmarkdown::render("stroke-prediction/Build-deploy-stroke-prediction-model-R.Rmd")
```

This will re-train the models, regenerate the report, and re-pin the model into `model_board/`.

### Serve the Model API

```r
pr <- plumber::plumb("stroke-prediction/plumber.R")
pr$run(port = 8000)
```

Then open `http://127.0.0.1:8000/__docs__/` for the interactive API documentation.

### Example Prediction Request

```r
library(httr2)

resp <- request("http://127.0.0.1:8000/predict") |>
  req_body_json(list(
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
  )) |>
  req_perform()

resp_body_json(resp)
```

## Key Findings

- **Age** is the single strongest predictor — stroke risk rises sharply after age 60.
- **Average glucose level** and **hypertension** are the next most important features, consistent with clinical literature.
- **BMI** alone is a weaker signal unless combined with glucose and age.
- The **Random Forest** model achieved the best balance of sensitivity and ROC AUC, which is important in clinical settings where missing a true stroke case is costly.

## Limitations

- Even with SMOTE, the model may under-predict stroke in the wild. A lower decision threshold (e.g., 0.3) can trade specificity for sensitivity.
- BMI is missing for ~3.9% of records; more sophisticated imputation (k-NN, MICE) could help.
- Feature importance reflects predictive correlation, not clinical causation.
- The model should be externally validated on a prospective dataset before any clinical use.

## License

This project is provided for educational and research purposes. The dataset is from the publicly available [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## Author

**DJ Leamen**
