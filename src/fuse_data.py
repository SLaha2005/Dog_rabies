import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD YOUR DATASETS
# ==========================================
tabular_path = Path("data/tabular/")
live_features_path = Path("dog_features.csv")

# Load your Zenodo or Kaggle training data (the clinical database)
# Update 'encoded_animals.csv' to match the exact filename you downloaded
train_df = pd.read_csv(tabular_path / "encoded_animals.csv")

# Load your live YOLO tracking features (if you have recorded some data)
if live_features_path.exists():
    live_df = pd.read_csv(live_features_path)
    print(f"[+] Loaded live tracking data with {len(live_df)} entries.")
else:
    print("[-] No live video tracking CSV found yet. Run your YOLO script first to generate dog_features.csv.")

# ==========================================
# 2. CLEAN THE TABULAR DATA (VETERINARY FOCUS)
# ==========================================
print(f"Original columns in training data: {train_df.shape[1]}")

# Drop human-centric columns if they exist in your dataset 
# (e.g., victim age, zip code, bite location on human)
columns_to_drop = [col for col in train_df.columns if any(term in col.lower() for term in ['victim', 'human', 'zip', 'owner'])]
train_df = train_df.drop(columns=columns_to_drop, errors='ignore')

print(f"Cleaned veterinary-only columns: {train_df.shape[1]}")

# ==========================================
# 3. PREPARE FOR XGBOOST FUSION
# ==========================================
# The goal is to ensure your tabular data has features aligned with 
# what your camera sees (e.g., activity levels, speed, movement metrics)

print("Data successfully cleaned and structured for XGBoost training!")
print(train_df.head(2))