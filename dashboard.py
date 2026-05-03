import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="Airline Delay Analysis",
    page_icon="✈️",
    layout="wide"
)

# ===== TITLE =====
st.title("✈️ Airline Delay Pattern Analysis Dashboard")
st.markdown("**Advanced Data Analytics Project | Python + Streamlit + ML**")
st.divider()

# ===== LOAD DATA =====
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/Airline Project/Airline delay Data/DelayedFlights.csv")
    df = df.dropna(subset=['ArrDelay', 'DepDelay', 'CarrierDelay', 
                            'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay'])
    df['ArrDelay'] = df['ArrDelay'].clip(lower=0)
    df['DepDelay'] = df['DepDelay'].clip(lower=0)
    month_map = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun',
                 7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
    df['MonthName'] = df['Month'].map(month_map)
    df['DepHour'] = df['CRSDepTime'] // 100
    df['DelayLabel'] = (df['ArrDelay'] > 15).astype(int)
    return df

with st.spinner("Data load ho raha hai..."):
    df = load_data()

# ===== KPI METRICS =====
st.subheader("📊 Key Metrics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("✈️ Total Flights", f"{len(df):,}")
with col2:
    st.metric("⏱️ Avg Arrival Delay", f"{df['ArrDelay'].mean():.1f} mins")
with col3:
    st.metric("🏢 Airlines", f"{df['UniqueCarrier'].nunique()}")
with col4:
    st.metric("🏙️ Airports", f"{df['Origin'].nunique()}")

st.divider()

# ===== SIDEBAR FILTERS =====
st.sidebar.header("🔍 Filters")
selected_month = st.sidebar.multiselect(
    "Month Select Karo",
    options=df['MonthName'].unique(),
    default=df['MonthName'].unique()
)

selected_airline = st.sidebar.multiselect(
    "Airline Select Karo",
    options=df['UniqueCarrier'].unique(),
    default=df['UniqueCarrier'].unique()
)

# Filter data
filtered_df = df[
    (df['MonthName'].isin(selected_month)) &
    (df['UniqueCarrier'].isin(selected_airline))
]

st.sidebar.metric("Filtered Flights", f"{len(filtered_df):,}")

# ===== ROW 1: DELAY CAUSES + AIRLINE ANALYSIS =====
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔍 Delay Causes")
    delay_causes = {
        'Carrier': filtered_df['CarrierDelay'].mean(),
        'Weather': filtered_df['WeatherDelay'].mean(),
        'NAS': filtered_df['NASDelay'].mean(),
        'Security': filtered_df['SecurityDelay'].mean(),
        'Late Aircraft': filtered_df['LateAircraftDelay'].mean()
    }
    fig = px.pie(
        values=list(delay_causes.values()),
        names=list(delay_causes.keys()),
        title='Delay Causes Distribution',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🏆 Top Airlines by Delay")
    top_n = st.slider("Top N Airlines", 5, 20, 10)
    airline_delay = filtered_df.groupby('UniqueCarrier')['ArrDelay'].mean().sort_values(ascending=False).head(top_n).reset_index()
    fig = px.bar(airline_delay, x='UniqueCarrier', y='ArrDelay',
                 color='ArrDelay', color_continuous_scale='RdYlGn_r',
                 labels={'UniqueCarrier': 'Airline', 'ArrDelay': 'Avg Delay (mins)'},
                 title=f'Top {top_n} Airlines - Average Delay')
    st.plotly_chart(fig, use_container_width=True)

# ===== ROW 2: MONTHLY TREND + HOURLY ANALYSIS =====
col1, col2 = st.columns(2)

with col1:
    st.subheader("📅 Monthly Delay Trend")
    monthly = filtered_df.groupby('Month')['ArrDelay'].mean().reset_index()
    month_map = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun',
                 7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
    monthly['MonthName'] = monthly['Month'].map(month_map)
    fig = px.line(monthly, x='MonthName', y='ArrDelay',
                  markers=True,
                  labels={'ArrDelay': 'Avg Delay (mins)', 'MonthName': 'Month'},
                  color_discrete_sequence=['#FF6B6B'])
    fig.update_traces(line=dict(width=3), marker=dict(size=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🕐 Hourly Delay Analysis")
    hourly = filtered_df.groupby('DepHour')['DepDelay'].mean().reset_index()
    fig = px.bar(hourly, x='DepHour', y='DepDelay',
                 labels={'DepHour': 'Hour of Day', 'DepDelay': 'Avg Delay (mins)'},
                 color='DepDelay', color_continuous_scale='Blues',
                 title='Average Departure Delay by Hour')
    st.plotly_chart(fig, use_container_width=True)

# ===== ROW 3: HEATMAP =====
st.subheader("🗺️ Delay Heatmap — Day of Week vs Month")
pivot = filtered_df.pivot_table(
    values='ArrDelay',
    index='DayOfWeek',
    columns='Month',
    aggfunc='mean'
)
pivot = filtered_df.pivot_table(
    values='ArrDelay',
    index='DayOfWeek',
    columns='Month',
    aggfunc='mean'
)
fig = px.imshow(pivot,
                labels=dict(x='Month', y='Day of Week', color='Avg Delay'),
                color_continuous_scale='YlOrRd',
                title='Average Delay — Day vs Month')
fig.update_layout(
    yaxis=dict(tickvals=list(range(1,8)),
               ticktext=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])
)
st.plotly_chart(fig, use_container_width=True)

# ===== ROW 4: TOP AIRPORTS =====
st.subheader("🏙️ Most Delayed Airports")
top_airports = filtered_df.groupby('Origin')['ArrDelay'].mean().sort_values(ascending=False).head(15).reset_index()
fig = px.bar(top_airports, x='Origin', y='ArrDelay',
             color='ArrDelay', color_continuous_scale='Reds',
             labels={'Origin': 'Airport', 'ArrDelay': 'Avg Delay (mins)'},
             title='Top 15 Most Delayed Airports')
st.plotly_chart(fig, use_container_width=True)

# ===== ML MODEL =====
st.divider()
st.subheader("🤖 ML Model — Flight Delay Prediction")

if st.button("🚀 Model Train Karo"):
    with st.spinner("Model train ho raha hai..."):
        features = ['Month', 'DayOfWeek', 'DepHour', 'Distance',
                    'CarrierDelay', 'WeatherDelay', 'NASDelay', 'LateAircraftDelay']
        ml_df = df[features + ['DelayLabel']].dropna()
        X = ml_df[features]
        y = ml_df['DelayLabel']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred) * 100

        col1, col2 = st.columns(2)
        with col1:
            st.success(f"✅ Model Accuracy: **{accuracy:.2f}%**")
            st.info(f"📊 Training Samples: {len(X_train):,}")
            st.info(f"📊 Testing Samples: {len(X_test):,}")

        with col2:
            importance = pd.DataFrame({
                'Feature': features,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            fig = px.bar(importance, x='Feature', y='Importance',
                         title='Feature Importance',
                         color='Importance',
                         color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)

# ===== FOOTER =====
st.divider()
st.markdown("**✈️ Airline Delay Pattern Analysis | Made with Python & Streamlit**")