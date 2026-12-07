import streamlit as st
import pandas as pd
import joblib
from datetime import date

st.set_page_config(page_title="ChurnLens — Customer Churn Predictor", layout="centered")
st.title("ChurnLens — Customer Churn Predictor")
st.write("Customer ki details daalo — model batayega ki wo jaane ka chance kitna hai, aur kitne paise at risk hain.")

# Model load karo
model = joblib.load('churn_model.pkl')

# Dropdown options ke liye data load karo
df = pd.read_csv('data/customers.csv')

st.header("Customer Details")
col1, col2 = st.columns(2)
with col1:
    country = st.selectbox("Country", sorted(df['country'].unique()))
    gender = st.selectbox("Gender", sorted(df['gender'].unique()))
    membership_tier = st.selectbox("Membership Tier", sorted(df['membership_tier'].unique()))
    preferred_category = st.selectbox("Preferred Category", sorted(df['preferred_category'].unique()))
    preferred_device = st.selectbox("Preferred Device", sorted(df['preferred_device'].unique()))
    preferred_payment_method = st.selectbox("Preferred Payment Method", sorted(df['preferred_payment_method'].unique()))
    acquisition_channel = st.selectbox("Acquisition Channel", sorted(df['acquisition_channel'].unique()))
with col2:
    age = st.number_input("Age", 18, 80, 35)
    registration_date = st.date_input("Registration Date", date(2024, 1, 1))
    total_orders = st.number_input("Total Orders", 0, 100, 15)
    total_spend_usd = st.number_input("Total Spend (USD)", 0.0, 50000.0, 1500.0)
    avg_order_value_usd = st.number_input("Avg Order Value (USD)", 0.0, 1000.0, 95.0)
    days_since_last_purchase = st.number_input("Days Since Last Purchase", 0, 365, 60)
    reviews_given = st.number_input("Reviews Given", 0, 20, 3)
    avg_review_score = st.slider("Avg Review Score", 1.0, 5.0, 4.0)
    returns_made = st.number_input("Returns Made", 0, 20, 1)
    wishlist_items = st.number_input("Wishlist Items", 0, 50, 5)
    newsletter_subscribed = st.selectbox("Newsletter Subscribed", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

if st.button("Predict Churn"):
    # Custom features banao (notebook jaisi hi)
    ref_date = pd.to_datetime('2026-03-31')
    tenure_days = max((ref_date - pd.to_datetime(registration_date)).days, 1)
    orders_per_month = total_orders / (tenure_days / 30)
    inactive_ratio = days_since_last_purchase / tenure_days
    engagement_score = reviews_given + wishlist_items + newsletter_subscribed

    input_df = pd.DataFrame([{
        'country': country, 'age': age, 'gender': gender, 'membership_tier': membership_tier,
        'total_orders': total_orders, 'total_spend_usd': total_spend_usd,
        'avg_order_value_usd': avg_order_value_usd, 'days_since_last_purchase': days_since_last_purchase,
        'preferred_category': preferred_category, 'preferred_device': preferred_device,
        'preferred_payment_method': preferred_payment_method, 'acquisition_channel': acquisition_channel,
        'reviews_given': reviews_given, 'avg_review_score': avg_review_score,
        'returns_made': returns_made, 'wishlist_items': wishlist_items,
        'newsletter_subscribed': newsletter_subscribed,
        'tenure_days': tenure_days, 'orders_per_month': orders_per_month,
        'inactive_ratio': inactive_ratio, 'engagement_score': engagement_score
    }])

    churn_prob = model.predict_proba(input_df)[0][1]
    threshold = 0.3
    will_churn = churn_prob >= threshold
    revenue_at_risk = churn_prob * total_spend_usd

    st.header("Result")
    st.metric("Churn Probability", f"{churn_prob:.1%}")
    st.metric("Revenue at Risk", f"${revenue_at_risk:,.2f}")
    if will_churn:
        st.error("High Churn Risk — is customer ko retention offer do (discount / personalised email)!")
    else:
        st.success("Low Churn Risk — customer rukne ka chance zyada hai.")