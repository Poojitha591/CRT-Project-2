import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    df['CustomerName'] = df['CustomerName'].astype(str)
    return df


def format_annual_income(df, source='AnnualIncomeINR', target='AnnualIncomeINR_Text'):
    df = df.copy()
    df[target] = df[source].apply(lambda x: f"₹{int(x):,}")
    return df


def add_rfm_proxies(df):
    df = df.copy()
    df['Recency'] = (100 - df['SpendingScore']).clip(lower=1)
    df['Frequency'] = (df['SpendingScore'] / 10).round().astype(int).clip(lower=1)
    df['Monetary'] = df['AnnualIncomeINR']
    return df


def build_feature_matrix(df, feature_columns=None):
    if feature_columns is None:
        feature_columns = ['Age', 'AnnualIncomeINR', 'SpendingScore']
    return df[feature_columns]


def scale_features(df, feature_columns):
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[feature_columns])
    return scaled_data, scaler