import joblib
import numpy as np
import pandas as pd

# load model
model = joblib.load("models/Logistic_Regression.pkl")

# load scaler
scaler = joblib.load("models/scaler.pkl")

print("Enter Student Data")

hours = float(input("Study Hours: "))
attendance = float(input("Attendance: "))
marks = float(input("Previous Marks: "))
sleep = float(input("Sleep Hours: "))

data = pd.DataFrame(
    [[hours, attendance, marks, sleep]],
    columns=['hours', 'attendance', 'previous_marks', 'sleep']
)

# apply scaling
data = scaler.transform(data)

prediction = model.predict(data)

if prediction[0] == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")