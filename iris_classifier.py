import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
iris = load_iris()

print("Dataset Loaded Successfully!")

print("\nFeature Names:")
print(iris.feature_names)

print("\nTarget Names:")
print(iris.target_names)

print("\nDataset Shape:")
print(iris.data.shape)

df = pd.DataFrame(iris.data, columns=iris.feature_names)

print("\nFirst Five Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())


print("\nApplying Feature Scaling...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(iris.data)

print("Feature Scaling Completed Successfully!")

print("\nFirst 5 Rows After Scaling:")

print(X_scaled[:5])
print("\nSplitting Dataset into Training and Testing Data...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    iris.target,
    test_size=0.2,
    random_state=42
)

print("Dataset Split Successfully!")

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
print("\nCreating K-Nearest Neighbors (KNN) Model...")

model = KNeighborsClassifier(n_neighbors=5)

print("KNN Model Created Successfully!")
print("\nTraining the AI Model...")

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")
print("\nMaking Predictions...")

y_pred = model.predict(X_test)

print("Predictions Completed Successfully!")
print("\nFirst 10 Predictions:")

print(y_pred[:10])
print("\nActual Values:")

print(y_test[:10])
print("\nEvaluating Model Accuracy...")

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Accuracy Percentage: {:.2f}%".format(accuracy * 100))
print("\nConfusion Matrix:")

cm = confusion_matrix(y_test, y_pred)

print(cm)
print("\nClassification Report:")

print(classification_report(y_test, y_pred, target_names=iris.target_names))