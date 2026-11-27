# K-Means Clustering to convert a dataset into clusters


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from random_150_t2_arrays import (
    arr2,arr3,arr4,arr5,arr6,arr8,arr9,arr10,arr12,arr13,
    arr14,arr16,arr17,arr18,arr19,arr20,arr21,arr23,arr26,
    arr27,arr29,arr30,arr31,arr35,arr36,arr37,arr38,arr43,
    arr45,arr47,arr50,arr51,arr55,arr56,arr58,arr59,arr60,
    arr61,arr62,arr63,arr64,arr65,arr66,arr67,arr72,arr73,
    arr76,arr77,arr79,arr80,arr81,arr82,arr83,arr85,arr86,
    arr87,arr88,arr89,arr92,arr93,arr94,arr97,arr98,arr101,
    arr102,arr103,arr104,arr106,arr107,arr108,arr112,arr113,
    arr114,arr115,arr116,arr117,arr119,arr120,arr121,arr123,
    arr125,arr126,arr127,arr128,arr130,arr131,arr132,arr134,
    arr138,arr139,arr142,arr143,arr144,arr145,arr146,arr147,
    arr148,arr149,arr151,arr152,arr153,arr154,arr155,arr156,
    arr157,arr159,arr160,arr161,arr162,arr163,arr164,arr165,
    arr166,arr167,arr170,arr171,arr172,arr173,arr174,arr175,
    arr176,arr177,arr178,arr179,arr180,arr181,arr183,arr185,
    arr189,arr190,arr191,arr192,arr193,arr195,arr196,arr197,
    arr199,arr201,arr202,arr203,arr204,arr206,arr207,arr208,
    arr210,arr212,arr213,arr214,arr217,arr218
)

data = np.array(
    arr2 + arr3 + arr4 + arr5 + arr6 + arr8 + arr9 + arr10 + 
    arr12 + arr13 + arr14 + arr16 + arr17 + arr18 + arr19 + 
    arr20 + arr21 + arr23 + arr26 + arr27 + arr29 + arr30 + 
    arr31 + arr35 + arr36 + arr37 + arr38 + arr43 + arr45 + 
    arr47 + arr50 + arr51 + arr55 + arr56 + arr58 + arr59 + 
    arr60 + arr61 + arr62 + arr63 + arr64 + arr65 + arr66 + 
    arr67 + arr72 + arr73 + arr76 + arr77 + arr79 + arr80 + 
    arr81 + arr82 + arr83 + arr85 + arr86 + arr87 + arr88 + 
    arr89 + arr92 + arr93 + arr94 + arr97 + arr98 + arr101 + 
    arr102 + arr103 + arr104 + arr106 + arr107 + arr108 + arr112 
    + arr113 + arr114 + arr115 + arr116 + arr117 + arr119 + 
    arr120 + arr121 + arr123 + arr125 + arr126 + arr127 + arr128 
    + arr130 + arr131 + arr132 + arr134 + arr138 + arr139 + 
    arr142 + arr143 + arr144 + arr145 + arr146 + arr147 + 
    arr148 + arr149 + arr151 + arr152 + arr153 + arr154 + 
    arr155 + arr156 + arr157 + arr159 + arr160 + arr161 + arr162 
    + arr163 + arr164 + arr165 + arr166 + arr167 + arr170 + 
    arr171 + arr172 + arr173 + arr174 + arr175 + arr176 + 
    arr177 + arr178 + arr179 + arr180 + arr181 + arr183 + 
    arr185 + arr189 + arr190 + arr191 + arr192 + arr193 + 
    arr195 + arr196 + arr197 + arr199 + arr201 + arr202 + 
    arr203 + arr204 + arr206 + arr207 + arr208 + arr210 + 
    arr212 + arr213 + arr214 + arr217 + arr218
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
