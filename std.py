import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("student_data.csv")

# Display Dataset
print("Student Dataset")
print(data)

# Encode Result Column
encoder = LabelEncoder()
data["Result"] = encoder.fit_transform(data["Result"])

# Features and Target
X = data[["Marks"]]
y = data["Result"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# User Prediction
print("\n===== Student Performance Prediction =====")

marks = float(input("Enter Student Marks (0-100): "))

prediction = model.predict([[marks]])

if prediction[0] == 1:
    print("Prediction : PASS")
else:
    print("Prediction : FAIL")
