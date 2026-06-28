import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Show basic info
print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------
# DATA CLEANING (FIXED)
# -----------------------

# Fill missing Age
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Fill missing Embarked
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin (too many missing values)
df = df.drop(columns=["Cabin"])

# Encode categorical values
le_sex = LabelEncoder()
df["Sex"] = le_sex.fit_transform(df["Sex"])

le_embarked = LabelEncoder()
df["Embarked"] = le_embarked.fit_transform(df["Embarked"])

# -----------------------
# FEATURES & TARGET
# -----------------------

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]

X = df[features]
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("\nAccuracy:", accuracy)

# Save model
joblib.dump(model, "titanic_model.pkl")

print("\nModel Saved Successfully!")