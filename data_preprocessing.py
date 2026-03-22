import pandas as pd
import joblib
import os
import numpy as np
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder

# --- 1. SETUP PATHS ---
FOLDERS = [".", "dataset"]
keywords = {
    "Speaker": ["Speaker", "Bluetooth"],
    "Smartwatch": ["Smartwatch"],
    "Mobile": ["Smartphone", "Phone", "Mobile"],
    "Powerbank": ["Power", "Bank"],
    "Earbuds": ["Earbuds", "Headphone", "Airdopes"]
}

def find_file(tags):
    for folder in FOLDERS:
        if os.path.exists(folder):
            for filename in os.listdir(folder):
                if any(tag.lower() in filename.lower() for tag in tags):
                    return os.path.join(folder, filename)
    return None

# --- 2. LOAD & MERGE ---
dataframes = []

for category, tags in keywords.items():
    path = find_file(tags)
    if path:
        print(f"✅ Loading {category} from: {path}")
        df = pd.read_csv(path, encoding='latin1')

        df.columns = df.columns.str.strip()
        df = df.loc[:, ~df.columns.duplicated()]
        df['Category'] = category

        df.rename(columns={
            'Selling_price': 'Selling_Price',
            'Selling Price': 'Selling_Price',
            'Original_price': 'Original_Price',
            'Original Price': 'Original_Price',
            'Discount_percentage': 'Discount_Percentage',
            'Discount Percentage': 'Discount_Percentage',
            'Rating Count': 'Rating_Count',
            'Rating_count': 'Rating_Count',
            'Offer Type': 'Offer_Type'
        }, inplace=True)

        desired = ['Category', 'Selling_Price', 'Original_Price', 'Discount_Percentage', 'Rating', 'Rating_Count', 'Offer_Type']
        valid = [c for c in desired if c in df.columns]
        df = df[valid].copy()

        for col in ['Selling_Price', 'Original_Price', 'Discount_Percentage', 'Rating_Count', 'Rating']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(r'[₹,]', '', regex=True)
                df[col] = pd.to_numeric(df[col], errors='coerce')

        df.dropna(inplace=True)
        dataframes.append(df)

# --- 3. TRAIN MODEL ---
if dataframes:

    master_df = pd.concat(dataframes, ignore_index=True)

    # Remove invalid values
    master_df = master_df[master_df['Selling_Price'] > 0]
    master_df = master_df[master_df['Original_Price'] > 0]
    master_df = master_df[master_df['Rating_Count'] > 0]

    print(f"\n📊 Total Cleaned Rows: {len(master_df)}")

    # Encoding
    le_cat = LabelEncoder()
    master_df['Category_Encoded'] = le_cat.fit_transform(master_df['Category'])

    le_off = LabelEncoder()
    master_df['Offer_Type'] = master_df['Offer_Type'].fillna('Standard')
    master_df['Offer_Type_Encoded'] = le_off.fit_transform(master_df['Offer_Type'])

    # ===== IMPORTANT FIX =====
    # Log transform target → prevents negative predictions
    master_df['Target'] = np.log1p(master_df['Rating_Count'])

    X = master_df[['Selling_Price', 'Original_Price', 'Discount_Percentage', 'Rating', 'Category_Encoded', 'Offer_Type_Encoded']]
    y = master_df['Target']

    # Better model config
    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump({
        'model': model,
        'le_category': le_cat,
        'le_offer': le_off
    }, "marketing_campaign_model.pkl")

    print("Improved Model Saved Successfully!")

else:
    print("No files found. Check dataset path!")
