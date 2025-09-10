import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# تولید 30 عدد تصادفی بین 0 تا 100
np.random.seed(42)  # برای تثبیت نتایج تصادفی
data = np.random.randint(0, 100, 30)

# تبدیل داده به فرمت مناسب برای KMeans
data = data.reshape(-1, 1)

# اعمال الگوریتم KMeans با 2 خوشه
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(data)

# پیش‌بینی خوشه‌ها
labels = kmeans.cluster_centers_.flatten()
clusters = kmeans.labels_

# نمایش نتایج
print("Random numbers generated:", data.flatten())
print("Cluster centers:", labels)
print("Cluster assignments:", clusters)

# رسم نمودار
plt.scatter(data, np.zeros_like(data), c=clusters, cmap='viridis')
plt.scatter(labels, np.zeros_like(labels), c='red', marker='x', s=200, label='Centroids')
plt.title('K-Means Clustering of Student Scores')
plt.xlabel('Scores')
plt.legend()
plt.show()