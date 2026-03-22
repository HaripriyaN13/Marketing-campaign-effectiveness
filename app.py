import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import sqlite3

# ================= DATABASE =================

def create_database():
    conn = sqlite3.connect("./campaign_data.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS campaign_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            offer_type TEXT,
            original_price REAL,
            selling_price REAL,
            discount REAL,
            rating REAL,
            predicted_response INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def insert_result(category, offer, orig_price, sell_price, discount, rating, prediction):
    conn = sqlite3.connect("./campaign_data.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO campaign_results 
        (category, offer_type, original_price, selling_price, discount, rating, predicted_response)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (category, offer, orig_price, sell_price, discount, rating, prediction))
    conn.commit()
    conn.close()

def get_all_results():
    conn = sqlite3.connect("./campaign_data.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM campaign_results ORDER BY id DESC")
    data = cursor.fetchall()
    conn.close()
    return data

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Marketing Campaign Effectiveness",
    page_icon="📊",
    layout="wide"
)

create_database()

# ================= LOAD MODEL =================

artifacts = joblib.load("marketing_campaign_model.pkl")
model = artifacts['model']
le_cat = artifacts['le_category']
le_off = artifacts['le_offer']

# ================= SIDEBAR =================

st.title("📊 Marketing Campaign Effectiveness & Response Prediction")
st.markdown("---")

st.sidebar.header("📥 Campaign Input")

category = st.sidebar.selectbox("Product Category", le_cat.classes_)
offer = st.sidebar.selectbox("Offer Type", le_off.classes_)
orig_price = st.sidebar.number_input("Original Price (₹)", value=2000.0)
sell_price = st.sidebar.number_input("Selling Price (₹)", value=1200.0)
rating = st.sidebar.slider("Product Rating", 1.0, 5.0, 4.3)

discount = ((orig_price - sell_price) / orig_price) * 100 if orig_price > 0 else 0

# ================= SUMMARY =================

left, right = st.columns([1, 2])

with left:
    st.subheader("📌 Campaign Summary")
    st.write(f"Category: {category}")
    st.write(f"Offer Type: {offer}")
    st.write(f"Original Price: ₹{orig_price:,.0f}")
    st.write(f"Selling Price: ₹{sell_price:,.0f}")
    st.write(f"Discount: {discount:.2f}%")
    st.write(f"Rating: {rating}")

with right:
    st.subheader("🚀 Run Prediction")

    if st.button("Predict Campaign Performance", use_container_width=True):

        input_data = pd.DataFrame({
            'Selling_Price': [sell_price],
            'Original_Price': [orig_price],
            'Discount_Percentage': [discount],
            'Rating': [rating],
            'Category_Encoded': [le_cat.transform([category])[0]],
            'Offer_Type_Encoded': [le_off.transform([offer])[0]]
        })

        raw_prediction = model.predict(input_data)[0]
        final_count = int(round(max(0, raw_prediction)))

        insert_result(category, offer, orig_price, sell_price, discount, rating, final_count)

        st.markdown("---")

        # ================= MAIN RESULT GRID =================

        r1c1, r1c2, r1c3 = st.columns(3)

        # RESPONSE
        with r1c1:
            st.subheader("🎯 Expected Response")
            if final_count < 1000:
                st.warning(f"{final_count:,} Users")
            else:
                st.success(f"{final_count:,} Users")

        # FINANCIAL
        estimated_revenue = final_count * sell_price
        estimated_cost = final_count * (0.5 * orig_price)
        estimated_profit = estimated_revenue - estimated_cost
        roi = (estimated_profit / estimated_cost) * 100 if estimated_cost > 0 else 0

        with r1c2:
            st.subheader("💰 Financial Impact")
            st.metric("Revenue", f"₹{estimated_revenue:,.0f}")
            st.metric("Profit", f"₹{estimated_profit:,.0f}")
            st.metric("ROI", f"{roi:.2f}%")

        # HYBRID AI SCORE
        with r1c3:
            st.subheader("AI Intelligence")

            score = 0
            score += 30 if discount > 30 else 15
            score += 30 if rating > 4 else 10
            score += 40 if final_count > 5000 else 20

            st.metric("Campaign Score", f"{score}/100")

            if score >= 80:
                st.success("🔥 High Impact Campaign")
            elif score >= 50:
                st.info("✅ Moderate Campaign")
            else:
                st.warning("⚠ Weak Campaign")

        st.markdown("")

        # ================= SECOND ROW =================

        r2c1, r2c2 = st.columns([1, 1.2])

        # AI RECOMMENDATIONS
        with r2c1:
            st.subheader("AI Recommendations")

            recommendations = []

            if discount < 15:
                recommendations.append("Increase discount to improve engagement.")
            if rating < 4:
                recommendations.append("Improve product rating to build trust.")
            if final_count < 1000:
                recommendations.append("Use multi-channel promotion (Ads + Email + SMS).")
            if estimated_profit < 0:
                recommendations.append("Adjust pricing strategy to avoid loss.")
            if not recommendations:
                recommendations.append("Campaign configuration looks optimal.")

            for rec in recommendations:
                st.write("✔", rec)

        # SHAP ANALYSIS
        with r2c2:
            st.subheader("📈 Key Campaign Drivers")

            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_data)

                if isinstance(shap_values, list):
                    shap_values = shap_values[0]

                impact_df = pd.DataFrame({
                    "Feature": input_data.columns,
                    "Impact": shap_values[0]
                })

                impact_df = impact_df[impact_df["Feature"] != "Category_Encoded"]
                impact_df["Importance"] = impact_df["Impact"].abs()
                impact_df = impact_df.sort_values(by="Importance")

                fig, ax = plt.subplots(figsize=(5,3))
                ax.barh(impact_df["Feature"], impact_df["Importance"])
                ax.set_xlabel("Influence Strength")
                st.pyplot(fig, use_container_width=True)

            except:
                st.info("Feature impact unavailable")

# ================= HISTORY =================

st.markdown("---")
st.subheader("📊 Past Campaign Predictions")

if st.button("📂 View Campaign History"):
    data = get_all_results()

    if data:
        df_history = pd.DataFrame(data, columns=[
            "ID", "Category", "Offer Type",
            "Original Price", "Selling Price",
            "Discount (%)", "Rating",
            "Predicted Response", "Created At"
        ])
        st.dataframe(df_history, use_container_width=True)
    else:
        st.info("No campaign data available yet.")

st.markdown("---")
st.caption("Marketing Campaign Effectiveness & Response Prediction System")