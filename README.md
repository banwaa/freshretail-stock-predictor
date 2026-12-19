# FreshRetail Stock Predictor
### Retail Demand Forecasting and Inventory Optimisation Using Machine Learning

## Project Overview

Retail businesses need to maintain sufficient inventory to meet customer demand without overstocking products. However, inaccurate demand forecasts can lead to stockouts, lost sales, and unnecessary inventory costs.

This project explores the use of machine learning to forecast next-day retail sales and support better inventory replenishment decisions using the FreshRetailNet-50K dataset.

The primary objective is to predict daily sales for individual store-product combinations and translate those predictions into practical inventory recommendations.

## Project Objectives

- Explore retail sales patterns across stores, products, cities, and time.
- Investigate how promotions, discounts, holidays, weather, and product availability influence observed sales.
- Develop and compare machine learning models for next-day sales forecasting.
- Evaluate model performance against simple forecasting baselines.
- Apply forecasting outputs to inventory replenishment decisions.
- Examine the trade-off between product availability, shortages, and excess inventory.

## Dataset

The project uses the [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).

The dataset contains approximately 4.5 million records covering:

- 50,000 store-product time series.
- 898 stores across 18 cities.
- 865 products.
- 90 days of retail observations, from March to June 2024.
- Hourly sales and stockout information.
- Discounts, promotions, holidays, and weather-related variables.

The dataset provides an opportunity to study retail demand patterns while accounting for the effect of product unavailability on observed sales.

## Methodology

### 1. Data Cleaning and Preprocessing

- Processed daily and hourly retail data.
- Examined missing values, data distributions, and inconsistencies.
- Investigated stockout patterns and product availability.
- Developed availability-related features to estimate demand that may have been missed during stockout periods.

### 2. Exploratory Data Analysis

Investigated sales patterns across:

- Days of the week and holidays.
- Cities, stores, and management groups.
- Individual products.
- Discounts and promotional activities.
- Weather conditions and hourly sales patterns.
- Product availability and stockout behaviour.

### 3. Feature Engineering

Developed features to capture historical demand and relevant retail conditions, including:

- Lagged sales features.
- Rolling averages over different historical windows.
- Store and product identifiers.
- Weekday and calendar information.
- Promotion and discount variables.
- Availability-related features.

### 4. Model Development

Compared traditional machine learning models and gradient boosting algorithms:

- Ridge Regression
- Support Vector Regression
- Random Forest
- XGBoost
- LightGBM

The models were evaluated against simple forecasting approaches, including naive forecasting and a seven-day moving average baseline.

A chronological validation and test strategy was used to reflect the time-dependent nature of demand forecasting.

### 5. Model Evaluation

Model performance was assessed using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)
- R-squared
- Forecast bias

### 6. Model Interpretation

Used feature importance and SHAP analysis to investigate the variables contributing to model predictions and understand the role of historical demand and other retail factors.

### 7. Inventory Optimisation

Explored how sales forecasts could support inventory replenishment through demand quantiles and order-up-to policies.

Compared replenishment strategies using:

- Demand served.
- Shortage frequency.
- Leftover inventory.
- Assumed shortage and waste cost scenarios.

## Key Findings

- Retail demand varied considerably across cities, stores, products, and days.
- Weekend and holiday periods showed higher relative sales than ordinary weekdays.
- Discounts and promotions were associated with changes in sales patterns.
- Stockouts affected observed sales, making it important to distinguish actual demand from sales constrained by product availability.
- Machine learning models provided improvements over simple forecasting baselines.
- Forecasting outputs can support more informed inventory decisions, although the preferred replenishment policy depends on the relative costs of shortages and excess stock.

## Tools and Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM
- XGBoost
- SHAP
- Matplotlib and Seaborn
- Jupyter Notebook

## Limitations

- The dataset covers a limited observation period.
- Actual inventory levels, product prices, and replenishment lead times are not fully available.
- Some inventory cost assumptions were introduced for the replenishment simulation.
- Weather information was treated as available for forecasting, whereas real-world deployment would require weather forecasts.
- Results from the test period may not generalise to every retail environment.

## Future Improvements

- Explore more advanced time-series forecasting approaches.
- Incorporate additional historical data and external demand drivers.
- Improve uncertainty estimation and inventory policy calibration.
- Evaluate the approach using real inventory costs and replenishment lead times.
- Develop a simple interactive application for generating demand forecasts and stock recommendations.

## Project Structure

```text
freshretail-stock-predictor/
│
├── freshretail_stock_predictor.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Author

**Abdulrahman Alao Olawale**

Microbiology Graduate | Data Science and Machine Learning | Computational Biology and Health AI

GitHub: [@banwaa](https://github.com/banwaa)

LinkedIn: [Abdulrahman A. Olawale](https://www.linkedin.com/in/abdulrahman-a-5270952b5)

---

*This project demonstrates the application of data analysis and machine learning to a practical retail demand forecasting and inventory management problem.*
