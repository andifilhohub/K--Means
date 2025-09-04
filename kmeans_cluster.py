import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Carregar dados do arquivo
X = []
with open('observacoescluster.txt', 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            X.append([float(parts[0]), float(parts[1])])
X = np.array(X)

# Definir número de clusters (exemplo: 3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X)
labels = kmeans.labels_
centers = kmeans.cluster_centers_

# Visualização
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', label='Observações')
plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=100, label='Centroides')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('K-Means Clustering')
plt.legend()
plt.show()
