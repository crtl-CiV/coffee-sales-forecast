# Iloilo Coffee Shop Daily Sales Forecaster

CS 105 Final Project – Machine Learning Model Development and Deployment (Web)

A web app that forecasts how many cups a coffee shop branch in Iloilo City will sell on a given day and explains why, so branch managers can plan baristas, beans, milk and promotions.

**Live app:** _add your Streamlit Community Cloud link here_

> ⚠️ **Disclaimer:** This project uses a synthetic dataset (S4, provided by the instructor). Forecasts are for educational purposes only and are not for real business or financial decisions.

## Group members
| Name | Role |
|---|---|
| _Member 1_ | _e.g., Project lead / report_ |
| _Member 2_ | _e.g., EDA & preprocessing_ |
| _Member 3_ | _e.g., Modeling & tuning_ |
| _Member 4_ | _e.g., Evaluation & interpretability_ |
| _Member 5_ | _e.g., Web app (Streamlit)_ |
| _Member 6_ | _e.g., Deployment & presentation_ |

## The model
- **Task:** supervised regression – forecast `cups_sold` per branch per day.
- **Final model:** Linear Regression in a scikit-learn pipeline (one-hot encoding for branch, standard scaling for numbers), chosen for the lowest validation MAE against Ridge, Random Forest and XGBoost.
- **Split:** time-based – train Jan 2023–Jun 2024, validation Jul–Dec 2024, test all of 2025 (used once).
- **Test results (2025):** MAE 19.4 cups, RMSE 25.2, R² 0.864, MAPE 6.8% (the naive "same day last week" forecast has MAE 39.7).
- **Features:** branch, weekend, holiday, Dinagyang, school in session, promotion, nearby event, rainfall, temperature, time of year, day of week, growth trend, and recent sales (yesterday, same day last week, 7- and 30-day averages).
- **Interpretability:** SHAP values for global importance and single-prediction explanations.

## Web app features
- **One day:** enter branch, date, weather, day conditions and recent sales → forecast in cups, likely range (about 8 in 10 days), a verdict against the branch's typical day, and the factors that raised or lowered the forecast.
- **Many days:** upload a CSV (template provided) to forecast up to 1,000 rows at once; invalid rows are skipped with the reason; results download as CSV.
- **About the model:** algorithm, test metrics, models compared, most important factors, data limits.
- Input validation with clear messages, friendly error handling, and the synthetic-data disclaimer on every tab.

## Project structure
```
coffee-sales-forecast/
├── .streamlit/config.toml      app colour theme
├── app/
│   ├── app.py                  Streamlit web app
│   └── fonts/                  embedded fonts (SIL Open Font License)
├── data/                       S4_iloilo_coffee_shop_daily_sales.csv
├── models/
│   ├── coffee_sales_model.joblib   saved pipeline (preprocessing + model)
│   └── model_metadata.json         metrics, features and values used by the app
├── notebooks/coffee_sales_model.ipynb   EDA, preprocessing, training, tuning, evaluation, SHAP
├── reports/figures/            charts used in the report (01–15)
├── src/features.py             feature engineering shared by the notebook and the app
├── requirements.txt            library versions used for training and deployment
└── README.md
```

## How to run

### Option A – Use the live app
Open the link at the top of this page. Nothing to install.

### Option B – Run the notebook in Google Colab
1. Upload the `coffee-sales-forecast` folder to **My Drive** in Google Drive.
2. Open `notebooks/coffee_sales_model.ipynb` with **Google Colaboratory**.
3. Click **Runtime → Run all** and allow access to Google Drive.
4. The notebook finds the project folder, trains and evaluates the models, saves the charts to `reports/figures/`, and saves the model to `models/`.

### Option C – Run on your own computer (Python 3.11–3.13)
```bash
git clone <your-repo-url>
cd coffee-sales-forecast
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app/app.py       # opens the app at http://localhost:8501
```
To re-train, run `notebooks/coffee_sales_model.ipynb` in Jupyter.

## Deployment (Streamlit Community Cloud)
1. Push this repository to GitHub (public).
2. At **share.streamlit.io**, choose **Create app → Deploy a public app from GitHub**.
3. Repository: this repo · Branch: `main` · Main file path: `app/app.py`.
4. Under **Advanced settings**, choose the same Python version used to train the model in Colab.
5. Click **Deploy**.

## Dataset
S4 – Iloilo Coffee Shop Daily Sales (synthetic, instructor-provided): 4,384 rows × 13 columns, four branches (City Proper, Jaro, Mandurriao, Molo), daily records from 2023-01-01 to 2025-12-31. No personal data is collected or stored by the app (Data Privacy Act of 2012, RA 10173).
