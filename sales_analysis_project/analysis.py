import pandas as pd

def detect_column(df, keywords):
    for col in df.columns:
        for keyword in keywords:
            if keyword.lower() in col.lower():
                return col
    return None

def analyze_sales_data(df: pd.DataFrame):
    analysis = {}

    # Basic info
    analysis['shape'] = df.shape
    analysis['columns'] = list(df.columns)
    analysis['missing_values'] = df.isnull().sum().to_dict()

    # Detect key columns
    date_col = detect_column(df, ['date'])
    sales_col = detect_column(df, ['sales'])
    product_col = detect_column(df, ['product'])
    region_col = detect_column(df, ['region'])

    # Numeric summary
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    analysis['numeric_summary'] = df[numeric_cols].describe().round(2).to_dict() if numeric_cols else "No numeric columns"

    # Categorical summary
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    cat_summary = {col: df[col].value_counts().head(5).to_dict() for col in categorical_cols}
    analysis['categorical_summary'] = cat_summary if cat_summary else "No categorical columns"

    # Correlation
    analysis['correlation'] = df[numeric_cols].corr().round(2) if len(numeric_cols) > 1 else None

    # Date columns
    analysis['date_columns'] = [date_col] if date_col else []

    # Key columns for filters
    analysis['key_columns'] = {
        'date': date_col,
        'sales': sales_col,
        'product': product_col,
        'region': region_col
    }

    return analysis
