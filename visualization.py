import matplotlib.pyplot as plt

def plot_clusters(data, labels):
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        data[:, 0],
        data[:, 1],
        c=labels,
        cmap='tab10',
        s=80,
        alpha=0.8
    )
    plt.title('Customer Segments in 2D PCA Space')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(scatter, label='Cluster')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_feature_distributions(df):
    plt.figure(figsize=(10, 6))
    df.boxplot(column=['Age', 'AnnualIncomeINR', 'SpendingScore'], by='Cluster')
    plt.suptitle('Feature distribution by cluster')
    plt.tight_layout()
    plt.show()