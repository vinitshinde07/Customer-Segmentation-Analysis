import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/menu.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Drop rows with missing values
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

print("\nDescriptive Statistics:")
print(df.describe())

features = df[['Calories', 'Total Fat', 'Sugars', 'Protein']]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

kmeans = KMeans(n_clusters=4, random_state=42)
df['Segment'] = kmeans.fit_predict(scaled_features)

plt.figure(figsize=(8,6))
sns.scatterplot(
    x='Calories',
    y='Sugars',
    hue='Segment',
    data=df,
    palette='Set2'
)
plt.title("Customer Segments based on Nutrition Pattern")
plt.show()

segment_summary = df.groupby('Segment')[['Calories', 'Sugars', 'Protein']].mean()
print(segment_summary)
