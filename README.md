# Predicting Heart Disease Using Machine Learning

## Project Overview
This project explores the UCI-style heart disease dataset and builds baseline machine learning classifiers to predict whether a patient has heart disease.

The current work is contained in `heart_disease_eda.ipynb`. It covers exploratory data analysis, feature/target preparation, a train/test split, and first-pass model comparisons.

## Dataset
- Source: `https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv`
- Target column: `target`
- Goal: binary classification of heart disease presence

## Current Progress
- Loaded the dataset directly from the remote CSV source.
- Explored the data with:
  - sample rows and class distribution
  - data types and summary statistics
  - target balance visualization
  - relationships by sex, age, chest pain type, and maximum heart rate
  - correlation matrix heatmap
- Prepared the modeling data:
  - `X`: all columns except `target`
  - `y`: target values
  - 80/20 train-test split with a fixed random seed
- Trained and compared baseline Scikit-Learn classifiers:
  - K-Nearest Neighbors
  - Logistic Regression
  - Random Forest

## Baseline Results
The latest notebook run reports the following test-set accuracy scores:

| Model | Accuracy |
| --- | ---: |
| KNN | 68.85% |
| Logistic Regression | 88.52% |
| Random Forest | 83.61% |

Logistic Regression is currently the strongest baseline model. The notebook also shows a convergence warning for Logistic Regression, so scaling features or adjusting solver settings should be considered before treating this as a final result.

## Requirements
The notebook uses:
- NumPy
- pandas
- matplotlib
- seaborn
- scikit-learn

Install the main dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## How to Run
1. Open `heart_disease_eda.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run the cells from top to bottom.
3. Review the EDA plots and model comparison chart.

## Next Steps
- Add feature scaling, especially for Logistic Regression and KNN.
- Use cross-validation for more reliable model comparison.
- Tune hyperparameters with `RandomizedSearchCV` or `GridSearchCV`.
- Add confusion matrix, classification report, precision, recall, F1 score, and ROC curve evaluation.
- Save the best-performing model once evaluation is complete.
