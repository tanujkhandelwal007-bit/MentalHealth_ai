import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# dataset path fix
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "../dataset/student_data.csv")

# load dataset
data = pd.read_csv(data_path)

# features
X = data[['hours','attendance','previous_marks','sleep']]

# target
y = data['pass']

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# create model
model = KNeighborsClassifier(n_neighbors=3)

# train model
model.fit(X_train, y_train)

# prediction
new_student = [[5,75,60,6]]
prediction = model.predict(new_student)

print("Prediction:", prediction)

# accuracy check
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)