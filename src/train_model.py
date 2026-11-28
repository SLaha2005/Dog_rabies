import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

# ==========================================
# 1. LOAD DATA
# ==========================================
tabular_path = Path("data/tabular/encoded_animals.csv")

if not tabular_path.exists():
    print(f"ERROR: Could not find {tabular_path}. Make sure the Zenodo dataset is in data/tabular/")
    exit()

df = pd.read_csv(tabular_path)
print(f"[+] Loaded dataset with shape: {df.shape}")

# ==========================================
# 2. DATA CLEANING & PREPROCESSING
# ==========================================
# Drop human-centric columns to maintain a strict veterinary focus
columns_to_drop = [col for col in df.columns if any(term in col.lower() for term in ['victim', 'human', 'zip', 'owner', 'date'])]
df = df.drop(columns=columns_to_drop, errors='ignore')

# Identify target column (adjust 'rabies_status' or equivalent target column name based on your CSV structure)
# Let's inspect column names first or assume a standard target column. 
# Print columns so you can verify the target name in your terminal.
print("Available columns:", list(df.columns))

# Assuming the target label indicating rabies status is named 'rabies_status' or 'result'
# (Modify 'rabies_status' below if your CSV uses a different column name for the final diagnosis)
target_col = 'rabies_status' if 'rabies_status' in df.columns else df.columns[-1]
print(f"[+] Target prediction column identified as: '{target_col}'")

X = df.drop(columns=[target_col])
y = df[target_col]

# Handle categorical variables (encode text columns into numbers)
for col in X.select_dtypes(include=['object', 'category']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

# ==========================================
# 3. HANDLE CLASS IMBALANCE WITH SMOTE
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Before SMOTE - Training class distribution:", y_train.value_counts().to_dict())

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("After SMOTE - Training class distribution:", y_train_resampled.value_counts().to_dict())

# ==========================================
# 4. TRAIN XGBOOST MODEL
# ==========================================
print("[+] Training XGBoost model...")
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X_train_resampled, y_train_resampled)

# ==========================================
# 5. EVALUATE & SAVE MODEL
# ==========================================
y_pred = model.predict(X_test)
print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# Save the trained model to the models/ folder
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
model_path = model_dir / "rabies_xgboost.pkl"
joblib.dump(model, model_path)
print(f"[+] Trained model successfully saved to: {model_path}")