import streamlit as st
import pandas as pd
import plotly.express as px
from xgboost import XGBClassifier

st.set_page_config(page_title="Home Care Optimizer", layout="wide")
st.title("🏠 Home Health Care Retention & Scheduling Optimizer")

@st.cache_data
def load_data():
    caregivers = pd.read_csv('caregivers.csv', parse_dates=['hire_date'])
    shifts = pd.read_csv('shifts.csv')
    # Force date conversion with dayfirst=True (DD-MM-YYYY)
    shifts['date'] = pd.to_datetime(shifts['date'], dayfirst=True, errors='coerce')
    # Drop any rows with invalid dates (just in case)
    shifts = shifts.dropna(subset=['date'])
    return caregivers, shifts

caregivers, shifts = load_data()

# Train churn model
@st.cache_resource
def train_churn_model():
    features = ['tenure_days', 'satisfaction', 'weekly_hours', 'travel_time']
    X = caregivers[features]
    y = caregivers['left']
    model = XGBClassifier(scale_pos_weight=len(y[y==0])/len(y[y==1]), random_state=42)
    model.fit(X, y)
    return model, features

model, features = train_churn_model()
caregivers['churn_risk'] = model.predict_proba(caregivers[features])[:,1]

st.sidebar.header("Filters")
high_risk_threshold = st.sidebar.slider("Churn Risk Threshold", 0.0, 1.0, 0.7)

st.subheader("Caregiver Churn Risk")
high_risk = caregivers[caregivers['churn_risk'] > high_risk_threshold]
st.metric("High-Risk Caregivers", len(high_risk))
st.dataframe(high_risk[['caregiver_id', 'satisfaction', 'travel_time', 'churn_risk']])

st.subheader("Missed Shifts Trend")
# Ensure date column is datetime
shifts['date_only'] = shifts['date'].dt.date
missed_by_date = shifts.groupby('date_only')['missed'].sum().reset_index()
missed_by_date.columns = ['date', 'missed_count']
fig = px.line(missed_by_date, x='date', y='missed_count', title='Daily Missed Shifts')
st.plotly_chart(fig)

st.subheader("Retention Incentive ROI")
turnover_cost = 10000
current_turnover = caregivers['left'].mean()
current_cost = current_turnover * len(caregivers) * turnover_cost
st.metric("Current Annual Turnover Cost", f"₹{current_cost:,.0f}")
if st.button("Simulate ₹2,000 Retention Bonus"):
    new_turnover = current_turnover * 0.7
    new_cost = new_turnover * len(caregivers) * turnover_cost
    savings = current_cost - new_cost
    bonus_cost = len(caregivers) * 0.6 * 2000
    net = savings - bonus_cost
    st.success(f"Net annual savings: ₹{net:,.0f}")