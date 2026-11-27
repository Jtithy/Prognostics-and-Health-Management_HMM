# K-Means Clustering to convert a dataset into clusters


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from random_25_t2_arrays import (
    arr178, arr164, arr64, arr188, arr14,
    arr4, arr90, arr192, arr106, arr60,
    arr53, arr187, arr110, arr190, arr10,
    arr191, arr210, arr141, arr133, arr34,
    arr50, arr173, arr85, arr33, arr61
)

data = np.array(
    arr178 + arr164 + arr64 + arr188 + arr14 +
    arr4 + arr90 + arr192 + arr106 + arr60 +
    arr53 + arr187 + arr110 + arr190 + arr10 +
    arr191 + arr210 + arr141 + arr133 + arr34 +
    arr50 + arr173 + arr85 + arr33 + arr61
).reshape(-1, 1)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans.fit(data)

centroids = kmeans.cluster_centers_.flatten()
sorted_centroids = np.sort(centroids)

label_map = {
    label: i + 1
    for i, label in enumerate(np.argsort(centroids))
}

discrete_values = np.array([
    label_map[label] for label in kmeans.labels_
])

print("Total elements:", len(data))
print("Centroids:", sorted_centroids)
print("Discrete values:")
print(np.array2string(discrete_values, threshold=np.inf))

plt.scatter(
    range(len(data)),
    data.flatten(),
    c=discrete_values,
    cmap="viridis"
)

plt.xlabel("Data Index")
plt.ylabel("Original Temperature")
plt.title("K-Means: Continuous to Discrete Values")
plt.show()
