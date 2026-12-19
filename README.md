# FreshRetail Stock Predictor
### Retail Demand Forecasting and Inventory Optimisation Using Machine Learning

## Project Overview

Retail businesses need to maintain sufficient inventory to meet customer demand without overstocking products. Inaccurate demand forecasts can lead to stockouts, lost sales and unnecessary inventory costs.

This project applies machine learning to forecast next-day retail sales and explore how these predictions can support better inventory replenishment decisions using the FreshRetailNet-50K dataset.

The primary objective is to predict daily sales for individual store-product combinations and translate the forecasts into practical inventory recommendations.

## Project Objectives

- Explore retail sales patterns across stores, products, cities and time.
- Investigate how promotions, discounts, holidays, weather and product availability influence observed sales.
- Develop and compare machine learning models for next-day sales forecasting.
- Evaluate model performance against simple forecasting baselines.
- Apply forecasting outputs to inventory replenishment decisions.
- Examine the trade-off between product availability, shortages and excess inventory.

## Dataset

The project uses the [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).

The dataset contains approximately:
- 4.5 million records.
- 50,000 store-product time series.
- 898 stores across 18 cities.
- 865 products.
- 90 days of observations, from March to June 2024.

Available information includes hourly sales, stockout indicators, discounts, promotions, holidays and weather-related variables.

An important consideration is that observed sales may underestimate actual demand when products are unavailable.

## Methodology

### 1. Data Cleaning and Preprocessing

- Processed daily and hourly retail data.
- Examined missing values, distributions and inconsistencies.
- Investigated stockout patterns and product availability.
- Developed availability-related features to estimate demand potentially missed during stockout periods.

### 2. Exploratory Data Analysis

Investigated sales patterns across:
- Days of the week and holidays.
- Cities, stores and management groups.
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

Compared five machine learning algorithms:

- Ridge Regression
- Support Vector Regression (Nystroem + LinearSVR)
- Random Forest
- XGBoost
- LightGBM

The models were evaluated against three simple forecasting baselines:

- Naive forecasting (yesterday's sales).
- Seasonal naive forecasting (same weekday's sales from the previous week).
- Seven-day moving average.

Hyperparameter tuning was performed using a chronological training and validation strategy, followed by evaluation on a separate test period.

### 5. Model Evaluation

Model performance was assessed using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)
- Forecast Bias
- R-squared (R²)

## Model Performance

The following results were obtained on the final test set.

| Model | MAE | RMSE | WAPE | Bias | R² |
|---|---:|---:|---:|---:|---:|
| Naive (yesterday) | 0.4874 | 0.8197 | 40.74% | -1.41% | 0.8033 |
| Seasonal naive | 0.4934 | 0.8283 | 41.24% | -11.59% | 0.7992 |
| 7-day moving average | 0.4020 | 0.6672 | 33.61% | -5.70% | 0.8697 |
| Ridge Regression | 0.3935 | 0.6418 | 32.89% | -8.25% | 0.8794 |
| SVR | 0.3969 | 0.6708 | 33.17% | -8.79% | 0.8683 |
| Random Forest | 0.3708 | 0.6199 | 30.99% | -6.36% | 0.8875 |
| XGBoost | 0.3677 | 0.6243 | 30.73% | -7.82% | 0.8859 |
| **LightGBM** | **0.3669** | **0.6118** | **30.67%** | **-7.64%** | **0.8905** |

*Lower MAE, RMSE and WAPE indicate better performance. Higher R² indicates better explanatory performance. Negative bias indicates under-forecasting.*

### Key Model Findings

- LightGBM achieved the best overall performance, with an RMSE of 0.6118 and WAPE of 30.67%.
- Compared with the seven-day moving average, LightGBM reduced RMSE by approximately 8.3% and MAE by 8.7%.
- Random Forest was the second-best model by RMSE, followed closely by XGBoost.
- The seven-day moving average remained a strong baseline, demonstrating the importance of recent sales history in retail demand forecasting.
- All learned models showed negative forecast bias, partly reflecting the increase in demand during the test period.

### Model Interpretation

Feature importance and SHAP analysis were used to understand the variables influencing LightGBM predictions.

Recent sales history was the strongest predictive signal:

- Seven-day rolling mean: approximately 39% of gain importance.
- Next-day discount: approximately 21%.
- Product identity: approximately 10%.
- Twenty-eight-day rolling mean: approximately 9%.
- Estimated demand: approximately 8%.

The results indicate that recent demand patterns contributed more consistently to predictions than weather variables, while discount effects were more complicated and influenced by unusual observations.

## Inventory Planning and Replenishment

Beyond point forecasting, the project explored how demand forecasts could support inventory ordering decisions.

LightGBM quantile models were developed to estimate different demand levels, including P50, P70, P80, P90 and P95. The forecasts were calibrated using the validation period and evaluated through a simulated replenishment strategy on the test period.

### Inventory Simulation Results

| Ordering Strategy | Demand Served | Store-Product Days Short | Stock Left Over |
|---|---:|---:|---:|
| Seven-day average (manual) | 80.3% | 53.2% | 14.8% |
| Model-based P70 | 89% | 39% | 18.8% |
| Model-based P90 | 96.0% | 16.6% | 29.9% |

### Key Inventory Findings

- The calibrated P90 strategy served approximately 96% of observed demand, compared with 80.3% under the manual seven-day average strategy.
- Improved product availability came at the cost of increased leftover inventory.
- At a comparable service level, the model-based P70 strategy produced less leftover stock than a manual seven-day average with a 20% uplift.
- Under an assumed lost-sale-to-waste cost ratio of 4:1, P90 reduced simulated inventory cost by approximately 39% compared with the manual strategy.
- The appropriate replenishment policy depends on the relative costs of lost sales and excess inventory.

## Key Findings from Exploratory Analysis

- One city accounted for approximately 53% of total sales.
- Weekend sales were approximately 29% higher than weekday sales.
- Holiday sales were approximately 25% higher than a product's normal sales level.
- Promotional activity was associated with approximately 19% higher relative sales.
- Approximately 44% of store-product days experienced at least one stockout hour.
- Stockout-related sales censoring makes it difficult to observe true customer demand.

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

- The dataset covers a limited observation period of 90 days.
- Recorded sales may underestimate actual demand when products are unavailable.
- Actual inventory levels, product prices, replenishment lead times and operational costs are not fully available.
- Inventory cost comparisons rely on assumed shortage-to-waste cost ratios.
- Weather information was treated as available for forecasting, whereas real-world deployment would require weather forecasts.
- Evaluation was performed on one test week, which experienced unusually high demand.
- Inventory simulation assumes daily replenishment and no carry-over of leftover stock.

## Future Improvements

- Explore more advanced time-series forecasting approaches.
- Incorporate longer historical datasets and additional external demand drivers.
- Improve uncertainty estimation and inventory policy calibration.
- Evaluate replenishment policies using actual inventory costs and lead times.
- Develop an interactive application for generating demand forecasts and stock recommendations.

## Project Structure

```text
freshretail-stock-predictor/
│
├── freshretail-stock-predictor.ipynb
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

*This project demonstrates the application of data analysis and machine learning to retail demand forecasting and inventory replenishment planning.*
