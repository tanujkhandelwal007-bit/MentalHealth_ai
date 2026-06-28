from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def preprocess_data(data):

    X = data[['hours','attendance','previous_marks','sleep']]
    y = data['pass']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # scaler save
    joblib.dump(scaler, "models/scaler.pkl")

    return X_train, X_test, y_train, y_test