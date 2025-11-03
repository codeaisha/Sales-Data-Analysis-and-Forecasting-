# forecast.py
import pandas as pd
from prophet import Prophet

def generate_forecast(df: pd.DataFrame, periods=6):
    """
    Generate sales forecast using Prophet.
    Automatically detects 'Date' and 'Sales' columns.
    """
    date_col = None
    sales_col = None
    for col in df.columns:
        if 'date' in col.lower():
            date_col = col
        if 'sales' in col.lower() or 'amount' in col.lower() or 'total' in col.lower():
            sales_col = col

    if not date_col or not sales_col:
        raise ValueError("Dataset must have 'Date' and 'Sales' columns.")

    df = df.groupby(date_col)[sales_col].sum().reset_index()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: 'ds', sales_col: 'y'})

    model = Prophet()
    model.fit(df)

    future = model.make_future_dataframe(periods=periods, freq='M')
    forecast = model.predict(future)

    return model, forecast
