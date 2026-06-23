import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Remove extra columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Features and Target
X = df['message']
y = df['label']

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("=" * 50)
print("Spam SMS Detection")
print("=" * 50)

print("\nAccuracy :", accuracy_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nTry Your Own SMS")
print("Type 'exit' to quit.\n")

while True:
    msg = input("Enter SMS : ")

    if msg.lower() == "exit":
        break

    msg_vector = vectorizer.transform([msg])

    prediction = model.predict(msg_vector)

    if prediction[0] == 1:
        print("🚨 SPAM MESSAGE\n")
    else:
        print("✅ NOT SPAM (HAM)\n")

print("Project Finished.")