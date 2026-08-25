# ETA Prediction System

A machine learning project for forecasting food-delivery estimated arrival times using order, restaurant, and operational features.

## Demo

![ETA Prediction System Demo](demo.png)

The app provides a user-friendly Streamlit form where a user enters order and delivery details, such as time, city, customer profile, restaurant type, item count, distance, traffic, weather, and delivery-partner information. The model then returns an estimated delivery time in minutes.

## Overview

Food delivery platforms need reliable ETA estimates to improve customer experience, courier coordination, and operational planning. This project builds a regression model to predict the estimated delivery time for each order based on observable factors such as distance, preparation time, traffic conditions, and service context.

The system follows a standard ML workflow: raw data preparation, feature engineering, preprocessing, model comparison, validation, and final prediction. The final model selected for deployment is an XGBoost regressor trained to estimate ETA in minutes.

## Dataset

The dataset is a DoorDash-style food delivery dataset sourced from [Kaggle](https://www.kaggle.com/datasets/razanihababdellatif/food-delivery-orders-and-eta-logistics-dataset) and stored at [`data/raw/food_delivery_orders_dataset.csv`](data/raw/food_delivery_orders_dataset.csv). It contains order-level information, including:


- order and timestamp details
- store and restaurant metadata
- customer attributes and customer type
- item count and order value information
- distance, weather, and traffic context
- delivery-partner experience and rating
- restaurant preparation time and timing features

The target variable is the delivery time in minutes. In the preprocessing logic, the model uses engineered values such as cyclical hour/day signals, weekend flags, preparedness-to-distance ratios, and partner experience in years, while dropping identifiers and non-model columns that are irrelevant or leak target information.

## Machine Learning Pipeline

The project implements the following pipeline:

Raw Data → Preprocessing → Feature Engineering → Model Training → Model Selection → Evaluation → Prediction

### 1. Raw data ingestion
The raw dataset is loaded from [data/raw/food_delivery_orders_dataset.csv](data/raw/food_delivery_orders_dataset.csv). It includes metadata, order timing, distance, weather, traffic, and delivery operational fields.

### 2. Preprocessing and feature engineering
The preprocessing logic in [src/preprocessing.py](src/preprocessing.py) performs the following:

- derives order hour and weekday features from the timestamp
- creates cyclical time features using sine/cosine transforms for hour and day
- adds engineered features such as `prep_to_distance_ratio` and `partner_experience_years`
- caps extreme values using an IQR-based outlier rule for distance and preparation time
- converts categorical variables to one-hot encoded features
- drops irrelevant or leakage-prone columns such as IDs, timestamps, and actual delivery fields

### 3. Train/validation/test split
The training notebooks separate data for model comparison and final evaluation. The validation set is used for model selection, and the held-out test set is reserved for unbiased final assessment.

### 4. Model training and selection
The comparison notebook evaluates several regression models and selects the best-performing one for the final system. The saved model file is [models/xgboost_eta.json](models/xgboost_eta.json).

### 5. Inference
The production inference flow in [src/predict.py](src/predict.py) loads the saved XGBoost model and validates that the preprocessed feature set matches the model’s expected columns before producing a prediction.

## Data Leakage Prevention

Data leakage concerns were addressed by preserving the test split for final evaluation only and using validation performance to select the model. In addition, preprocessing is built around training-derived feature logic so the same transformation schema is used consistently across new orders and evaluation sets, without reusing target-related columns or raw post-order fields in the prediction input.

## Models Evaluated

The project compares the following regression models in [MODEL_COMPARISON.md](MODEL_COMPARISON.md):

| Model | Description |
|---|---|
| Linear Regression | Polynomial Ridge regression baseline |
| Decision Tree | Single nonlinear tree regressor |
| Random Forest | Bagging ensemble with multiple trees |
| XGBoost | Gradient-boosted regressor used for the final deployment model |

XGBoost was selected because it achieved the strongest validation performance across the tracked metrics, including the lowest validation MAE and RMSE and the highest validation R². The same model was then evaluated once on the untouched test set before being saved for inference.

## Model Evaluation

The final XGBoost model achieved the following test-set performance:

| Metric | Score |
|---|---:|
| MAE | 1.755 minutes |
| RMSE | 2.231 minutes |
| R² | 0.973 |
| Predictions within 5 minutes | 97.273% |
| Predictions within 10 minutes | 99.932% |
| Mean residual | +0.031 minutes |

These results indicate that the model is highly accurate for delivery-time estimation. In practical terms, the typical absolute error is under 2 minutes, and nearly all predictions fall within a 10-minute tolerance of the actual ETA.

## Residual Analysis

Residual analysis was used to investigate bias and model error patterns. Residuals are computed as actual delivery time minus predicted delivery time, so a positive residual means the model underestimates the actual ETA. The mean residual is approximately +0.031 minutes, which indicates the model is effectively unbiased with only a very small tendency to underestimate delivery time.

## Project Structure

```text
eta_predection_system/
├── app.py
├── demo.png
├── MODEL_COMPARISON.md
├── pyproject.toml
├── README.md
├── requirements.txt
├── config/
│   ├── __init__.py
│   └── paths.py
├── data/
│   ├── processed/
│   │   ├── X_test.csv
│   │   ├── X_test_scaled.csv
│   │   ├── X_train.csv
│   │   ├── X_train_scaled.csv
│   │   ├── X_val.csv
│   │   ├── X_val_scaled.csv
│   │   ├── y_test.csv
│   │   ├── y_train.csv
│   │   └── y_val.csv
│   └── raw/
│       └── food_delivery_orders_dataset.csv
├── models/
│   └── xgboost_eta.json
├── notebooks/
│   ├── 01_eta_preprocessing.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_xgb_error_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── predict.py
│   └── preprocessing.py
├── eta_predection_system.egg-info/
│   ├── dependency_links.txt
│   ├── PKG-INFO
│   ├── requires.txt
│   ├── SOURCES.txt
│   └── top_level.txt
└── .venv/
```

## Installation

Use a virtual environment and install the project dependencies from the repository root:

```bash
cd eta_predection_system
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project also includes [pyproject.toml](pyproject.toml) for package metadata, but the installed dependency list is defined in [requirements.txt](requirements.txt).

## Usage

Run the Streamlit app from the repository root:

```bash
streamlit run app.py
```

The application presents an ETA prediction form for order-level features. After the user submits the form, the app preprocesses the input, loads the saved XGBoost model, and displays the predicted delivery time in minutes.

## Example Prediction

The app is designed to accept real order inputs such as:

- order date and time
- city and customer type
- restaurant category and rating
- number of items
- distance in kilometers
- weather and traffic level
- partner experience and rating
- restaurant preparation time

After submission, it returns a model-predicted ETA in minutes for that specific order.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn

## Key Findings

- XGBoost delivered the strongest validation and test performance among the models evaluated.
- The final model generalized well to unseen data, with an R² of 0.973 on the test split.
- Prediction error remained low in absolute terms, with a test MAE of 1.755 minutes.
- The model was effectively unbiased, with a mean residual close to zero.
- Operational features such as distance, restaurant preparation time, time-of-day signals, and traffic/weather context were important contributors to the final prediction quality.

## Future Improvements

The project provides a strong baseline for ETA estimation, and several realistic enhancements could improve it further:

- add live traffic, weather, or map-based travel-time features
- retrain the model with more recent operational data
- monitor model drift and prediction quality over time
- estimate uncertainty or prediction intervals alongside the point estimate
- expose the model through an API or production backend service




