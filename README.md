# Parkinson's Disease Prediction using Machine Learning (R)

Machine learning models for Parkinson's disease diagnosis and progression prediction using handwriting and voice-based biomedical datasets in R.

## Features

- Classifies Parkinson's disease using the Darwin Handwriting Dataset.
- Predicts motor UPDRS scores using the Parkinson's Telemonitoring Dataset.
- Compares Decision Tree, Random Forest, Linear Regression, and LASSO models.
- Includes model evaluation, cross-validation, feature importance, and SHAP analysis.

## Datasets

- **Darwin Handwriting Dataset** – Binary classification of Healthy vs Patient using handwriting characteristics.
- **Parkinson's Telemonitoring Dataset** – Regression analysis predicting motor UPDRS scores from biomedical voice measurements.

Dataset sources:

- https://archive.ics.uci.edu/dataset/732/darwin
- https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring

## Technologies

- R
- tidyverse
- caret
- randomForest
- rpart
- glmnet
- plotly
- pheatmap
- iml

## Installation

Clone the repository.

```bash
git clone https://github.com/yourusername/parkinsons-machine-learning.git
cd parkinsons-machine-learning
```

Install the required packages.

```r
install.packages(c(
  "tidyverse",
  "caret",
  "class",
  "rpart",
  "rpart.plot",
  "plotly",
  "randomForest",
  "pheatmap",
  "iml",
  "glmnet",
  "car"
))
```

## Running the Project

Open the project in **RStudio**.

Run:

- `Classification.R` for Parkinson's disease classification.
- `Regression.R` for UPDRS regression analysis.
- `Report.Rmd` to generate the project report.

## Repository Structure

```
├── Classification.R
├── Regression.R
├── Report.Rmd
├── Report.html
├── data.csv
├── parkinsons_updrs.data
├── rf_model.rds
├── decision_tree_pruned.rds
└── README.md
```

## Models

### Classification

- Decision Tree
- Pruned Decision Tree
- Random Forest

### Regression

- Multiple Linear Regression
- Stepwise Regression
- LASSO Regression

## License

This project is released under the MIT License.
