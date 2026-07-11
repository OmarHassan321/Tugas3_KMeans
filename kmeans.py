import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# Load data
baca = pd.read_csv("go_track_tracks.csv")

# Hapus kolom yang tidak digunakan
baca = baca.drop(["linha"], axis=1)

# Pilih fitur
baca_x = baca.iloc[:,1:3]

# Ubah ke array
x_array = np.array(baca_x)

# Normalisasi
scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(x_array)

# Model KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(x_scaled)

# Tambahkan cluster
baca["cluster"] = kmeans.labels_

# Visualisasi
plt.scatter(
    baca["distance"],
    baca["speed"],
    c=baca["cluster"],
    cmap="viridis"
)

plt.xlabel("Distance")
plt.ylabel("Speed")
plt.title("K-Means Clustering")
plt.savefig("kmeans_result.png")
plt.close()

print(baca.head())