import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Select features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Find optimal clusters using WCSS
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Train final model
model = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = model.fit_predict(X)

# Add cluster column
data['Cluster'] = clusters

# Plot clusters
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=clusters)
plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    s=200,
    marker='X'
)

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation')

plt.savefig("clustering_plot.png")
plt.show()

# Save output
with open("output.txt", "w") as file:
    file.write("Customer segmentation completed successfully\n")
    file.write("Number of clusters: 5\n")
    file.write("Cluster centers:\n")
    file.write(str(model.cluster_centers_))

print("Customer segmentation completed successfully")
print("Results saved to output.txt")
print("Plot saved as clustering_plot.png")