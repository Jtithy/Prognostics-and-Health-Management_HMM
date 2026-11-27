# K-Means Clustering to convert a dataset into clusters


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from random_50_t2_arrays import (
    arr5, arr9, arr11, arr14, arr15, arr21, arr27, arr39, arr42, arr48,
    arr56, arr61, arr69, arr71, arr75, arr78, arr79, arr81, arr86, arr87,
    arr91, arr93, arr95, arr104, arr108, arr109, arr118, arr121, arr131,
    arr132, arr133, arr139, arr144, arr147, arr155, arr157, arr158, arr159,
    arr160, arr165, arr166, arr180, arr181, arr189, arr190, arr199, arr202,
    arr207, arr209, arr214
)

arrays = [arr5, arr9, arr11, arr14, arr15, arr21, arr27, arr39, arr42, arr48,
          arr56, arr61, arr69, arr71, arr75, arr78, arr79, arr81, arr86, arr87,
          arr91, arr93, arr95, arr104, arr108, arr109, arr118, arr121, arr131,
          arr132, arr133, arr139, arr144, arr147, arr155, arr157, arr158, arr159,
          arr160, arr165, arr166, arr180, arr181, arr189, arr190, arr199, arr202,
          arr207, arr209, arr214]

data = np.concatenate(arrays).reshape(-1, 1)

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
