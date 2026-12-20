import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


class ModelBenchmark:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = [
            ("LogReg (Unscaled)", LogisticRegression(max_iter=1000, random_state=random_state), False),
            ("LogReg (Scaled)", LogisticRegression(max_iter=1000, random_state=random_state), True),
            ("KNN (k=3)", KNeighborsClassifier(n_neighbors=3), True),
            ("KNN (k=7)", KNeighborsClassifier(n_neighbors=7), True),
            ("Decision Tree (Unconstrained)", DecisionTreeClassifier(random_state=random_state), False),
            ("Decision Tree (depth=8)", DecisionTreeClassifier(max_depth=8, random_state=random_state), False),
            ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1), False),
        ]
        self.results_df = None
        self.conf_matrices = {}

    # Train and evaluate all classifiers on the same split
    def run(self, data):
        rows = []
        self.conf_matrices = {}
        y_train = data["y_train"]
        y_test = data["y_test"]

        for name, model, use_scaled in self.models:
            X_train = data["X_train_scaled"] if use_scaled else data["X_train_unscaled"]
            X_test = data["X_test_scaled"] if use_scaled else data["X_test_unscaled"]
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            self.conf_matrices[name] = confusion_matrix(y_test, test_pred)
            rows.append({
                "Model": name,
                "Train Accuracy": round(accuracy_score(y_train, train_pred), 4),
                "Test Accuracy": round(accuracy_score(y_test, test_pred), 4),
                "Precision (Weighted)": round(precision_score(y_test, test_pred, average="weighted", zero_division=0), 4),
                "Recall (Weighted)": round(recall_score(y_test, test_pred, average="weighted", zero_division=0), 4),
                "F1 (Weighted)": round(f1_score(y_test, test_pred, average="weighted", zero_division=0), 4),
                "F1 (Macro)": round(f1_score(y_test, test_pred, average="macro", zero_division=0), 4),
            })

        self.results_df = pd.DataFrame(rows)
        return self.results_df, self.conf_matrices

    # Save metrics table to CSV
    def save_results(self, dataset_name):
        prefix = dataset_name.lower().replace(" ", "_")
        path = f"{prefix}_results_summary.csv"
        self.results_df.to_csv(path, index=False)
        return path