# K-Means Clustering to convert a dataset into clusters

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from random_75_t2_arrays import (
    arr1, arr5, arr10, arr11, arr12, arr13, arr14, arr15, arr19, arr24, arr25, arr30, arr32, arr35, arr36, 
    arr37, arr38, arr39, arr42, arr43, arr44, arr45, arr48, arr50, arr51, arr56, arr59, arr68, arr74, arr82, 
    arr83, arr85, arr91, arr93, arr100, arr101, arr104, arr105, arr106, arr108, arr110, arr113, arr114, arr122, 
    arr123, arr134, arr135, arr137, arr138, arr140, arr142, arr146, arr147, arr151, arr155, arr157, arr164, 
    arr165, arr167, arr168, arr170, arr174, arr175, arr179, arr193, arr198, arr199, arr202, arr203, arr204, arr206, arr209, arr212, arr217, arr218
)

arrays = [arr1, arr5, arr10, arr11, arr12, arr13, arr14, arr15, arr19, arr24, arr25, arr30, arr32, arr35, arr36, 
    arr37, arr38, arr39, arr42, arr43, arr44, arr45, arr48, arr50, arr51, arr56, arr59, arr68, arr74, arr82, 
    arr83, arr85, arr91, arr93, arr100, arr101, arr104, arr105, arr106, arr108, arr110, arr113, arr114, arr122, 
    arr123, arr134, arr135, arr137, arr138, arr140, arr142, arr146, arr147, arr151, arr155, arr157, arr164, 
    arr165, arr167, arr168, arr170, arr174, arr175, arr179, arr193, arr198, arr199, arr202, arr203, arr204, arr206, arr209, arr212, arr217, arr218]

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
