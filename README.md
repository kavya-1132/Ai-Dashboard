# Interactive Data Dashboard

This is a single-file Python web application built with Streamlit that allows for interactive data analysis, visualization, and predictive modeling.

## Features

- **CSV Upload**: Upload your own CSV files directly through the web interface.
- **Automatic Data Processing**: The app automatically cleans data, handles missing values, parses dates, and removes duplicates.
- **Dynamic Visualizations**: Generates time-series line charts, categorical box plots, and numeric histograms that update instantly as the data changes.
- **KPI Dashboards**: View key metrics like row counts, column counts, and missing values.
- **Predictive Modeling**: 
    - Select a target variable and train a machine learning model (RandomForest Regressor or Classifier) with a single click.
    - View model performance metrics like R² score, RMSE, or accuracy.
    - Visualize model performance with Actual vs. Predicted plots or a confusion matrix.
- **Alerts**: Define custom thresholds on your data (e.g., alert if average sales > 1000) and see visual alerts when conditions are met.
- **Data Management**: Preview the full dataset in an interactive table and clear all data to start fresh.
- **Persistence**: The application automatically saves the last uploaded dataset and trained model, so your session is remembered when you reopen the app.

## How to Install and Run

1.  **Prerequisites**:
    - Python 3.7+

2.  **Clone the repository or download the files**:
    - `app.py`
    - `requirements.txt`

3.  **Install the required libraries**:
    Open your terminal or command prompt and run:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the application**:
    In the same directory, run the following command:
    ```bash
    streamlit run app.py
    ```

5.  **Access the dashboard**:
    Open your web browser and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).

## Example CSV Format

While the app is flexible, it works best with datasets that have a mix of data types. Here is an example structure:

```csv
Date,Category,Sales,UnitsSold,Region
2023-01-15,Electronics,1200.50,5,North
2023-01-16,Books,150.75,10,West
2023-01-17,Clothing,450.00,8,North
2023-01-18,Electronics,2100.00,3,South
```

- **Date columns** will be automatically detected for time-series analysis.
- **Categorical columns** (like `Category` or `Region`) will be used for grouping and comparisons.
- **Numeric columns** (like `Sales` or `UnitsSold`) can be used for visualizations, KPIs, and as targets for predictive modeling.
