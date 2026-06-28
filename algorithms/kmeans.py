import pandas as pd
import os
from sklearn.cluster import KMeans

# dataset path
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "../dataset/student_data.csv")

# load dataset
data = pd.read_csv(data_path)

# features for clustering
X = data[['hours','attendance','previous_marks','sleep']]

# model
model = KMeans(n_clusters=3, random_state=42)

# train model
model.fit(X)

# clusters
clusters = model.predict(X)

# add cluster column
data['cluster'] = clusters

print(data)