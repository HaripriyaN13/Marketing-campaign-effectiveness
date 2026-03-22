import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor, plot_importance
from sklearn.metrics import r2_score, mean_absolute_error,root_mean_squared_error

print("⏳Loading data...")
df = pd.read_csv("master_marketing_data.csv")

# --- CHANGE: WE KEEP THE DUPLICATES NOW ---
# We treat duplicates as "volume" or "multiple impressions" for this simulation.
print(f"📊 Dataset Size: {len(df)} rows")

# --- 1. PREPARE ENCODERS ---
le_category = LabelEncoder()
df['Category_Encoded'] = le_category.fit_transform(df['Category'])

df['Offer_Type'] = df['Offer_Type'].fillna('Standard')
le_offer = LabelEncoder()
df['Offer_Type_Encoded'] = le_offer.fit_transform(df['Offer_Type'].astype(str))

# --- 2. DEFINE FEATURES ---
X = df[['Selling_Price', 'Original_Price', 'Discount_Percentage', 'Rating', 'Category_Encoded', 'Offer_Type_Encoded']]
y = df['Rating_Count']

# --- 3. TRAIN MODEL ---
print("🚀Training Model...")
# We use a random_state to ensure the split is shuffled and fair
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Tuned XGBoost for better performance on this dataset
model = XGBRegressor(
    n_estimators=200, 
    learning_rate=0.1, 
    max_depth=7, 
    random_state=42
)
model.fit(X_train, y_train)

# --- 4. EVALUATE ---
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred) 
rmse = root_mean_squared_error(y_test,y_pred)

print(f"\n✅ Model Trained Successfully!")
print(f"   R2 Score: {r2:.4f}")
print(f"   MAE: {mae:.0f}")  
print(f"   RMSE : {rmse:.0f}") 


# --- 5. VISUALIZE IMPORTANCE ---
plt.figure(figsize=(10, 6))
plot_importance(model, max_num_features=10)
plt.title("What drives the Customer Response?")
plt.show()

# --- 6. SAVE ARTIFACTS ---
artifacts = {
    'model': model,
    'le_category': le_category,
    'le_offer': le_offer
}
joblib.dump(artifacts, "marketing_campaign_model.pkl")
print("💾 Model saved to 'marketing_campaign_model.pkl'")  