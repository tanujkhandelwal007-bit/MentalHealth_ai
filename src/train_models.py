from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os

def train_models(X_train, y_train):

    models = {

        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "KNN": KNeighborsClassifier(n_neighbors=3)

    }

    trained_models = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        trained_models[name] = model

        # save model
        model_path = os.path.join("models", name.replace(" ", "_") + ".pkl")

        joblib.dump(model, model_path)

    return trained_models