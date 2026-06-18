import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import joblib

print("Loading dataset...")
df = pd.read_csv("train.csv")

# Remove id column
df = df.drop("id", axis=1)

# Categorical columns
categorical_columns = [
    "road_type",
    "curvature",
    "lighting",
    "weather",
    "time_of_day"
]

encoders = {}

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Features and target
X = df.drop("accident_risk", axis=1)
y = df["accident_risk"]
print(X.columns)
print("Number of features:", len(X.columns))
# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scale
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
print("Training model...")
model = LinearRegression()

model.fit(X_train, y_train)

# Save
joblib.dump(model, "model.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(encoders, "encoders.joblib")

print("Done!")