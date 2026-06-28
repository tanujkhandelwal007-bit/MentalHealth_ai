import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("dataset/student_data.csv")

X = data[['hours','attendance','previous_marks','sleep']]
y = data['pass']

model = DecisionTreeClassifier()

model.fit(X,y)

prediction = model.predict([[4,70,60,6]])

print("Prediction:",prediction)