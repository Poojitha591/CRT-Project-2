import os
from src.data_preprocessing import (
    load_data,
    format_annual_income,
    add_rfm_proxies,
    build_feature_matrix,
    scale_features,
)
from clustering import reduce_dimensionality, find_clusters
from cluster_profiling import cluster_summary, top_customers
from visualization import plot_clusters, plot_feature_distributions


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(project_root, 'data', 'mall_customers_india.csv')

    df = load_data(csv_path)
    df = format_annual_income(df)
    df = add_rfm_proxies(df)

    feature_columns = ['Age', 'AnnualIncomeINR', 'SpendingScore']
    X = build_feature_matrix(df, feature_columns)
    X_scaled, _ = scale_features(df, feature_columns)
    reduced_data, _ = reduce_dimensionality(X_scaled, n_components=2)

    model, labels = find_clusters(reduced_data, n_clusters=4)
    df['Cluster'] = labels

    print('Sample customers with formatted income:')
    print(df[['CustomerID', 'CustomerName', 'AnnualIncomeINR_Text', 'Age', 'SpendingScore']].head(), '\n')

    print('Cluster profile summary:')
    print(cluster_summary(df), '\n')

    print('Top customers in Cluster 0:')
    print(top_customers(df, cluster=0), '\n')

    plot_clusters(reduced_data, labels)
    plot_feature_distributions(df)


if __name__ == '__main__':
    main()
