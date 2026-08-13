import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import joblib
columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]
df = pd.read_csv(
    "data/iris.data",
    header=None,
    names=columns
)
print("FIRST 5 ROWS:")
print(df.head())
print("\nLAST 5 ROWS:")
print(df.tail())
print("\nDATASET INFO:")
print(df.info())
print("\nDATASET DESCRIPTION:")
print(df.describe())
print("\nDATASET SHAPE:")
print(df.shape)
print("\nMISSING VALUES:")
print(df.isnull().sum())
print("\nSPECIES:")
print(df["species"].value_counts())
setosa = df[df["species"] == "Iris-setosa"]
versicolor = df[df["species"] == "Iris-versicolor"]
virginica = df[df["species"] == "Iris-virginica"]
plt.figure(figsize=(10, 6))
plt.scatter(
    setosa["petal_length"],
    setosa["petal_width"],
    label="Iris-setosa"
)
plt.scatter(
    versicolor["petal_length"],
    versicolor["petal_width"],
    label="Iris-versicolor"
)
plt.scatter(
    virginica["petal_length"],
    virginica["petal_width"],
    label="Iris-virginica"
)
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Petal Length vs Petal Width")
plt.legend()
plt.grid(True)
plt.savefig(
    "outputs/petal_length_vs_petal_width.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
pairplot = sns.pairplot(
    df,
    hue="species"
)
pairplot.savefig(
    "outputs/pairplot.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
correlation = df.drop(
    "species",
    axis=1
).corr()
plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.savefig(
    "outputs/feature_correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.figure(figsize=(10, 6))
df["species"].value_counts().plot(
    kind="bar"
)
plt.title("Species Distribution")
plt.xlabel("Species")
plt.ylabel("Number of Flowers")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.savefig(
    "outputs/species_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
X = df.drop(
    "species",
    axis=1
)
y = df["species"]
print("\nFEATURES:")
print(X.head())
print("\nTARGET:")
print(y.head())
print("\nFEATURES SHAPE:")
print(X.shape)
print("\nTARGET SHAPE:")
print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("\nTRAINING FEATURES SHAPE:")
print(X_train.shape)
print("\nTESTING FEATURES SHAPE:")
print(X_test.shape)
print("\nTRAINING TARGET SHAPE:")
print(y_train.shape)
print("\nTESTING TARGET SHAPE:")
print(y_test.shape)
logistic_model=LogisticRegression(max_iter=200)
logistic_model.fit(X_train,y_train)
print("model trained successfully")
x_pred_logistic=logistic_model.predict(X_test)
print("First 10 predictions")
print(x_pred_logistic[:10])
y_pred_logistic=logistic_model.predict(X_test)
logistic_accuracy=accuracy_score(y_test,x_pred_logistic)
print("Logistic Regression Accuracy:",logistic_accuracy)
print("\nClassification Report:")
print(classification_report(y_test,y_pred_logistic))
print("\nConfusion Matrix:")
cm=confusion_matrix(y_test,y_pred_logistic)
print("confusion matrix")
print(cm)
plt.figure(figsize=(8,6))
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=logistic_model.classes_,yticklabels=logistic_model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.savefig(
    "outputs/confusion_matrix_logistic_regression.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
decision_tree_model = DecisionTreeClassifier(
    random_state=42
)
decision_tree_model.fit(
    X_train,
    y_train
)
print("\nDecision Tree model trained successfully!")
y_pred_tree = decision_tree_model.predict(
    X_test
)
print("\nFirst 10 Decision Tree Predictions:")
print(y_pred_tree[:10])
tree_accuracy = accuracy_score(
    y_test,
    y_pred_tree
)
print("\nDecision Tree Accuracy:")
print(tree_accuracy)
print("\nDecision Tree Classification Report:")

print(
    classification_report(
        y_test,
        y_pred_tree
    )
)
tree_cm = confusion_matrix(
    y_test,
    y_pred_tree
)
print("\nDecision Tree Confusion Matrix:")
print(tree_cm)
plt.figure(figsize=(8, 6))
sns.heatmap(
    tree_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=decision_tree_model.classes_,
    yticklabels=decision_tree_model.classes_
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Decision Tree")
plt.savefig(
    "outputs/confusion_matrix_decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": decision_tree_model.feature_importances_
})
print("\nDecision Tree Feature Importance:")
print(feature_importance)
plt.figure(figsize=(8, 6))
plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.title("Decision Tree Feature Importance")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.savefig(
    "outputs/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
knn_model = KNeighborsClassifier(
    n_neighbors=5
)
knn_model.fit(
    X_train,
    y_train
)
print("\nKNN model trained successfully!")
y_pred_knn = knn_model.predict(
    X_test
)
print("\nFirst 10 KNN Predictions:")
print(y_pred_knn[:10])
knn_accuracy = accuracy_score(
    y_test,
    y_pred_knn
)
print("\nKNN Accuracy:")
print(knn_accuracy)
print("\nKNN Classification Report:")
print(
    classification_report(
        y_test,
        y_pred_knn
    )
)
knn_cm = confusion_matrix(
    y_test,
    y_pred_knn
)
print("\nKNN Confusion Matrix:")
print(knn_cm)
plt.figure(figsize=(8, 6))
sns.heatmap(
    knn_cm,
    annot=True,
    fmt="d",
    cmap="Oranges",
    xticklabels=knn_model.classes_,
    yticklabels=knn_model.classes_
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - KNN")
plt.savefig(
    "outputs/confusion_matrix_knn.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "KNN"
    ],
    "Accuracy": [
        logistic_accuracy,
        tree_accuracy,
        knn_accuracy
    ]
})
print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)
print(results)
plt.figure(figsize=(8, 6))
plt.bar(
    results["Model"],
    results["Accuracy"]
)
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.grid(
    axis="y"
)
plt.savefig(
    "outputs/model_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
best_model_name = results.loc[
    results["Accuracy"].idxmax(),
    "Model"
]
best_accuracy = results["Accuracy"].max()
print("\nBest Model:")
print(best_model_name)
print("\nBest Accuracy:")
print(best_accuracy)
if best_model_name == "Logistic Regression":
    best_model = logistic_model
elif best_model_name == "Decision Tree":
    best_model = decision_tree_model
else:

    best_model = knn_model
joblib.dump(
    best_model,
    "model/iris_model.pkl"
)
print("\nBest model saved successfully!")
