## main.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# Load dataset from CSV
# -------------------------------
data = pd.read_csv('breast_cancer_data.csv')  # Place CSV in same folder
X = data.drop(columns=['id', 'target'])
y = data['target']

# -------------------------------
# Split data
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Initialize models
# -------------------------------
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='linear', probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

# -------------------------------
# Prepare for plotting confusion matrices
# -------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18,5))
fig.suptitle("Confusion Matrices", fontsize=16)

# -------------------------------
# Train, predict, evaluate
# -------------------------------
for idx, (name, model) in enumerate(models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # Print results in terminal
    print(f"## {name} Results")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("-"*40)
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[idx], cmap='Blues')
    axes[idx].set_title(f"{name} (Acc: {acc:.2f})")
    axes[idx].set_xlabel("Predicted")
    axes[idx].set_ylabel("Actual")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("images/confusion_matrices.png")  # save figure
plt.show()

# -------------------------------
# Feature importance for Random Forest
# -------------------------------
rf_model = models["Random Forest"]
plt.figure(figsize=(10,6))
importance = rf_model.feature_importances_
plt.barh(X.columns, importance)
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("images/feature_importance.png")
plt.show()