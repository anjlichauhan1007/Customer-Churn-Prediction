import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Load dataset
df = pd.read_csv("cust.csv")

# 2. Check dataset
print("Columns:", df.columns)
print(df.head())

# 3. Remove missing values
df = df.dropna()

# 4. Check if Churn exists
if "Churn" not in df.columns:
    print(" ERROR: 'Churn' column not found")
    exit()

# 5. Separate target FIRST (IMPORTANT)
y = df["Churn"]
X = df.drop("Churn", axis=1)


# 6. Convert categorical
X = pd.get_dummies(X, drop_first=True)

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 9. Accuracy
print("Accuracy:", model.score(X_test, y_test))

# 10. Save model
pickle.dump(model, open("model.pkl", "wb"))

print(" Model saved successfully")