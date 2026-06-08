def cluster_summary(df):
    columns = ['Age', 'AnnualIncomeINR', 'SpendingScore', 'Recency', 'Frequency', 'Monetary']
    summary = df.groupby('Cluster')[columns].mean().round(1)
    summary['Count'] = df.groupby('Cluster').size()
    return summary.sort_index()


def top_customers(df, cluster, n=5):
    return df[df['Cluster'] == cluster].sort_values('SpendingScore', ascending=False)[
        ['CustomerID', 'CustomerName', 'AnnualIncomeINR_Text', 'SpendingScore', 'Recency', 'Frequency']
    ].head(n)