from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train_models import train_models
from src.evaluate_models import evaluate_models


data = load_data()

X_train, X_test, y_train, y_test = preprocess_data(data)

models = train_models(X_train, y_train)

results = evaluate_models(models, X_test, y_test)

print("\nModel Comparison\n")

for model, acc in results.items():
    print(model, "Accuracy:", acc)

best_model = max(results, key=results.get)

print("\nBest Model:", best_model)