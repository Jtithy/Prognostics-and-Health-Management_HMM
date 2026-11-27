# K-Means Clustering to convert a dataset into clusters


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from random_125_t2_arrays import (
    arr2, arr4, arr6, arr9, arr10, arr12, arr13, arr15, arr16, arr18, arr20, arr24, 
    arr26, arr27, arr30, arr33, arr35, arr36, arr37, arr38, arr40, arr43, arr45, 
    arr47, arr48, arr52, arr54, arr55, arr56, arr58, arr59, arr60, arr61, arr62, 
    arr63, arr65, arr67, arr69, arr70, arr71, arr72, arr73, arr77, arr78, arr79, 
    arr82, arr83, arr84, arr85, arr86, arr87, arr88, arr90, arr92, arr94, arr95, 
    arr97, arr98, arr101, arr105, arr106, arr108, arr109, arr110, arr111, arr112, 
    arr113, arr114, arr116, arr119, arr120, arr122, arr123, arr127, arr129, arr130, 
    arr131, arr132, arr133, arr135, arr137, arr139, arr140, arr141, arr142, arr143, 
    arr146, arr148, arr149, arr152, arr155, arr156, arr159, arr162, arr163, arr164, 
    arr167, arr168, arr170, arr171, arr172, arr173, arr174, arr176, arr177, arr178, 
    arr179, arr180, arr183, arr184, arr186, arr189, arr191, arr192, arr193, arr197, 
    arr199, arr201, arr202, arr203, arr207, arr213, arr214, arr217, arr218
)

data = np.array(
    arr2 + arr4 + arr6 + arr9 + arr10 + arr12 + arr13 + arr15 + arr16 + arr18 + 
    arr20 + arr24 + arr26 + arr27 + arr30 + arr33 + arr35 + arr36 + arr37 + arr38 
    + arr40 + arr43 + arr45 + arr47 + arr48 + arr52 + arr54 + arr55 + arr56 + arr58 
    + arr59 + arr60 + arr61 + arr62 + arr63 + arr65 + arr67 + arr69 + arr70 + arr71 
    + arr72 + arr73 + arr77 + arr78 + arr79 + arr82 + arr83 + arr84 + arr85 + arr86 
    + arr87 + arr88 + arr90 + arr92 + arr94 + arr95 + arr97 + arr98 + arr101 + arr105 
    + arr106 + arr108 + arr109 + arr110 + arr111 + arr112 + arr113 + arr114 + arr116 
    + arr119 + arr120 + arr122 + arr123 + arr127 + arr129 + arr130 + arr131 + arr132 
    + arr133 + arr135 + arr137 + arr139 + arr140 + arr141 + arr142 + arr143 + arr146 
    + arr148 + arr149 + arr152 + arr155 + arr156 + arr159 + arr162 + arr163 + arr164 
    + arr167 + arr168 + arr170 + arr171 + arr172 + arr173 + arr174 + arr176 + arr177 
    + arr178 + arr179 + arr180 + arr183 + arr184 + arr186 + arr189 + arr191 + arr192 
    + arr193 + arr197 + arr199 + arr201 + arr202 + arr203 + arr207 + arr213 + arr214 
    + arr217 + arr218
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
