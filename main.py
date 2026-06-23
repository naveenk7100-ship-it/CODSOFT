import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
data = pd.read_csv("customer_churn.csv")


print("Dataset Loaded Successfully")
print(data.head())


# Remove unnecessary columns if available

for col in ["RowNumber", "CustomerId", "Surname"]:
    if col in data.columns:
        data = data.drop(col, axis=1)



# Convert text columns into numbers

data = pd.get_dummies(
    data,
    drop_first=True
)


# Check missing values

data = data.fillna(0)



# Features and Target

X = data.drop("Exited", axis=1)

y = data["Exited"]



# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



print("Training Started...")



# Model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


model.fit(
    X_train,
    y_train
)



print("Training Completed")



# Prediction

prediction = model.predict(
    X_test
)



# Accuracy

accuracy = accuracy_score(
    y_test,
    prediction
)


print("\nModel Accuracy:")
print(accuracy)



print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction
    )
)



# Test customer

sample = X_test.iloc[0:1]

result = model.predict(sample)


if result[0] == 1:
    print("\nCustomer may leave (Churn)")
else:
    print("\nCustomer will stay")