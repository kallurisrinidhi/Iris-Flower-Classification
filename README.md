# Iris Flower Classification using Machine Learning

## Project Description

This project predicts the species of an Iris flower using its sepal and petal measurements with Machine Learning classification models.

The project covers the complete machine learning workflow, including:

- Data Loading
- Data Exploration
- Missing Value Checking
- Data Visualization
- Feature Selection
- Train-Test Split
- Model Training
- Prediction
- Model Evaluation
- Model Comparison
- Best Model Selection
- Model Saving

---

## Project Structure
```text
Iris-Flower-Classification/
│
├── data/
│ └── iris.data
│
├── model/
│ └── iris_model.pkl
│
├── outputs/
│ ├── petal_length_vs_petal_width.png
│ ├── pairplot.png
│ ├── feature_correlation_heatmap.png
│ ├── species_distribution.png
│ ├── confusion_matrix_logistic_regression.png
│ ├── confusion_matrix_decision_tree.png
│ ├── confusion_matrix_knn.png
│ ├── feature_importance.png
│ └── model_accuracy_comparison.png
│
├── iris_classification.py
├── README.md
├── requirements.txt
└── .gitignore
```
---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

---

## Machine Learning Algorithms

The following classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)

---

## Machine Learning Workflow

1. Load the dataset
2. Explore the dataset
3. Check missing values
4. Visualize feature relationships
5. Separate features and target
6. Split the dataset into training and testing sets
7. Train the Logistic Regression model
8. Train the Decision Tree model
9. Train the KNN model
10. Make predictions
11. Evaluate the models
12. Compare model performance
13. Select the best-performing model
14. Save the trained model

---

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | **96.67%** |
| Decision Tree | **93.33%** |
| KNN | **100%** |

### Best Model

**K-Nearest Neighbors (KNN)**

Accuracy: **100%**

The KNN model achieved the highest accuracy on the 20% held-out test set used in this project.

---

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 📷 Visualizations

### Petal Length vs Petal Width

![Petal Length vs Petal Width](outputs/petal_length_vs_petal_width.png)

---

### Pairplot

![Pairplot](outputs/pairplot.png)

---

### Feature Correlation Heatmap

![Feature Correlation Heatmap](outputs/feature_correlation_heatmap.png)

---

### Species Distribution

![Species Distribution](outputs/species_distribution.png)

---

### Logistic Regression Confusion Matrix

![Logistic Regression Confusion Matrix](outputs/confusion_matrix_logistic_regression.png)

---

### Decision Tree Confusion Matrix

![Decision Tree Confusion Matrix](outputs/confusion_matrix_decision_tree.png)

---

### KNN Confusion Matrix

![KNN Confusion Matrix](outputs/confusion_matrix_knn.png)

---

### Decision Tree Feature Importance

![Feature Importance](outputs/feature_importance.png)

---

### Model Accuracy Comparison

![Model Accuracy Comparison](outputs/model_accuracy_comparison.png)

---

# How to Run

Clone the repository

```bash
git clone https://github.com/kallurisrinidhi/Iris-Flower-Classification.git
How to Run

Clone the repository

git clone https://github.com/kallurisrinidhi/Iris-Flower-Classification.git

Go to the project folder

cd Iris-Flower-Classification

Install dependencies

pip install -r requirements.txt

Run the project

python iris_classification.py
Dataset

Iris Flower Dataset from the UCI Machine Learning Repository.

The dataset contains:

150 samples
4 features
3 flower species
Features
Sepal Length
Sepal Width
Petal Length
Petal Width
Target
Iris-setosa
Iris-versicolor
Iris-virginica
Author

Kalluri Srinidhi Reddy

B.Tech (Artificial Intelligence & Machine Learning)