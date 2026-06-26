# SMART PREDICTIVE MAINTENANCE
# MODEL TRAINING
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("=* 50")
print("SMART PREDICTIVE MAINTENANCE")
print("MODEL TRAINING")
print("=" * 50)

# LOAD DATASET

print("\nLoading Dataset...")

df = pd.read_csv("ai4i2020.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape :", df.shape)

# DATA CLEANING

print("\nRemoving Unnecessary Columns...")

df.drop(["UDI", "Product ID"], axis=1, inplace=True)

print("Columns Removed Successfully")

print("\nMissing Values :", df.isnull().sum().sum())
print("Duplicate Rows :", df.duplicated().sum())

# ENCODING

print("\nEncoding Type Column...")

encoder = LabelEncoder()

df["Type"] = encoder.fit_transform(df["Type"])

print("Encoding Completed")

# FEATURE SELECTION

X = df.drop(
    [
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ],
    axis=1
)

y = df["Machine failure"]

print("\nFeature Selection Completed")

# FEATURE SCALING

print("\nScaling Features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaling Completed")

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42
)

print("Train Test Split Completed")

#TRAIN FINAL MODEL

print("\nTraining Final Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed")

# SAVE MODEL

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nmodel.pkl Saved Successfully")
print("scaler.pkl Saved Successfully")

print("\nPROJECT READY FOR DEPLOYMENT")