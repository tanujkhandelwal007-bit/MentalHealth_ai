from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate_models(models, X_test, y_test):

    results = {}

    for name, model in models.items():

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        cm = confusion_matrix(y_test, y_pred)

        print("\nModel:", name)
        print("Accuracy:", accuracy)
        print("Confusion Matrix:\n", cm)

        results[name] = accuracy

    return results