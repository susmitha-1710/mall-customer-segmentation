# ==========================================
# Mall Customer Segmentation
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/Mall_Customers.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# ==========================================
# Basic Information
# ==========================================

print("\nDataset Information:")
print(df.info())

# ==========================================
# Select Features
# ==========================================

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

print("\nSelected Features:")
print(X.head())

# ==========================================
# Elbow Method
# Finding Optimal Number of Clusters
# ==========================================

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42
    )

    kmeans.fit(X)

    wcss.append(kmeans.inertia_)

# ==========================================
# Plot Elbow Graph
# ==========================================

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()

# ==========================================
# K-Means Model
# ==========================================

kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42
)

# Predict Clusters
y_kmeans = kmeans.fit_predict(X)

# ==========================================
# Add Cluster Labels to Dataset
# ==========================================

df['Cluster'] = y_kmeans

print("\nDataset with Cluster Labels:")
print(df.head())

# ==========================================
# Cluster Visualization
# ==========================================

plt.figure(figsize=(10,7))

plt.scatter(
    X.iloc[y_kmeans == 0, 0],
    X.iloc[y_kmeans == 0, 1],
    s=100,
    label='Cluster 1'
)

plt.scatter(
    X.iloc[y_kmeans == 1, 0],
    X.iloc[y_kmeans == 1, 1],
    s=100,
    label='Cluster 2'
)

plt.scatter(
    X.iloc[y_kmeans == 2, 0],
    X.iloc[y_kmeans == 2, 1],
    s=100,
    label='Cluster 3'
)

plt.scatter(
    X.iloc[y_kmeans == 3, 0],
    X.iloc[y_kmeans == 3, 1],
    s=100,
    label='Cluster 4'
)

plt.scatter(
    X.iloc[y_kmeans == 4, 0],
    X.iloc[y_kmeans == 4, 1],
    s=100,
    label='Cluster 5'
)

# Plot Centroids
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    marker='X',
    label='Centroids'
)

plt.title("Customer Segments")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.legend()

plt.show()

# ==========================================
# Cluster Counts
# ==========================================

print("\nCustomers in Each Cluster:")
print(df['Cluster'].value_counts())

# ==========================================
# Save Output Dataset
# ==========================================

df.to_csv(
    "data/customer_segments_output.csv",
    index=False
)

print("\nSegmented dataset saved successfully!")