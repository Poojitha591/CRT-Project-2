from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def reduce_dimensionality(data, n_components=2):
    pca = PCA(n_components=n_components, random_state=42)
    reduced_data = pca.fit_transform(data)
    return reduced_data, pca


def find_clusters(data, n_clusters=5):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(data)
    return model, labels