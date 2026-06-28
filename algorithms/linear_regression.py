import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# dataset path
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "../dataset/student_data.csv")

# load dataset
data = pd.read_csv(data_path)

# features
X = data[['hours']]

# target
y = data['previous_marks']

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# create model
model = LinearRegression()

# train model
model.fit(X_train, y_train)

# prediction
predicted_marks = model.predict([[6]])

print("Predicted Marks for 6 hours study:", predicted_marks)