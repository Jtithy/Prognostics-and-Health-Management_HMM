# K-Means Clustering to convert a dataset into clusters

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from random_100_t2_arrays import (
    arr1, arr2, arr5, arr7, arr8, arr9, arr10, arr12, arr13, arr15,
    arr17, arr18, arr19, arr21, arr27, arr30, arr31, arr44, arr46, arr48,
    arr49, arr51, arr52, arr55, arr57, arr58, arr60, arr63, arr65, arr67,
    arr71, arr74, arr76, arr79, arr83, arr84, arr85, arr86, arr89, arr91,
    arr92, arr93, arr98, arr100, arr101, arr103, arr104, arr105, arr108, arr111,
    arr112, arr116, arr117, arr122, arr123, arr124, arr126, arr127, arr131, arr137,
    arr141, arr143, arr145, arr147, arr149, arr150, arr152, arr154, arr155, arr157,
    arr160, arr161, arr166, arr167, arr168, arr169, arr170, arr171, arr172, arr175,
    arr177, arr181, arr183, arr186, arr189, arr191, arr192, arr193, arr195, arr196,
    arr197, arr200, arr203, arr206, arr207, arr208, arr211, arr214, arr215, arr218
)

arrays = [arr1, arr2, arr5, arr7, arr8, arr9, arr10, arr12, arr13, arr15,
    arr17, arr18, arr19, arr21, arr27, arr30, arr31, arr44, arr46, arr48,
    arr49, arr51, arr52, arr55, arr57, arr58, arr60, arr63, arr65, arr67,
    arr71, arr74, arr76, arr79, arr83, arr84, arr85, arr86, arr89, arr91,
    arr92, arr93, arr98, arr100, arr101, arr103, arr104, arr105, arr108, arr111,
    arr112, arr116, arr117, arr122, arr123, arr124, arr126, arr127, arr131, arr137,
    arr141, arr143, arr145, arr147, arr149, arr150, arr152, arr154, arr155, arr157,
    arr160, arr161, arr166, arr167, arr168, arr169, arr170, arr171, arr172, arr175,
    arr177, arr181, arr183, arr186, arr189, arr191, arr192, arr193, arr195, arr196,
    arr197, arr200, arr203, arr206, arr207, arr208, arr211, arr214, arr215, arr218]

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
