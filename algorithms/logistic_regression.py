import pandas as pd
from sklearn.linear_model import LogisticRegression

# load dataset
data = pd.read_csv("dataset/student_data.csv")

# features
X = data[['hours','attendance','previous_marks','sleep']]

# target
y = data['pass']

# model
model = LogisticRegression()

# training
model.fit(X, y)

# prediction
sample = pd.DataFrame([[6, 80, 70, 7]], columns=['hours', 'attendance', 'previous_marks', 'sleep'])
prediction = model.predict(sample)

print("Prediction:", prediction)