# ================================================
# E-commerce Customer Behavior Intelligence
# Interactive Dashboard - Streamlit App
# ================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# ── Page Configuration ──
st.set_page_config(
    page_title="E-commerce Intelligence",
    page_icon="🛒",
    layout="wide"
)

# ── Load Data ──
@st.cache_data
def load_data():
    df = pd.read_csv('data/data.csv', encoding='latin-1')
    df = df.dropna(subset=['CustomerID'])
    df = df.dropna(subset=['Description'])
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    df['CustomerID'] = df['CustomerID'].astype(int)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    df['Month'] = df['InvoiceDate'].dt.month
    df['Year'] = df['InvoiceDate'].dt.year
    df['DayOfWeek'] = df['InvoiceDate'].dt.day_name()
    df['MonthYear'] = df['InvoiceDate'].dt.to_period('M').astype(str)
    return df

@st.cache_data
def compute_rfm(df):
    reference_date = df['InvoiceDate'].max() + timedelta(days=1)
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'TotalPrice': 'sum'
    }).reset_index()
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    rfm['R_Score'] = pd.qcut(rfm['Recency'], q=5, labels=[5,4,3,2,1])
    rfm['F_Score'] = pd.qcut(
        rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'], q=5, labels=[1,2,3,4,5])
    rfm['RFM_Score'] = (rfm['R_Score'].astype(int) +
                        rfm['F_Score'].astype(int) +
                        rfm['M_Score'].astype(int))
    def segment(score):
        if score >= 13: return 'Champions'
        elif score >= 10: return 'Loyal Customers'
        elif score >= 7: return 'Potential Loyalists'
        elif score >= 5: return 'At Risk'
        else: return 'Lost Customers'
    rfm['Segment'] = rfm['RFM_Score'].apply(segment)
    return rfm

@st.cache_data
def predict_revenue(df):
    monthly = df.groupby(['Year','Month'])['TotalPrice'].sum().reset_index()
    monthly['TimeIndex'] = range(len(monthly))
    X = monthly[['TimeIndex']]
    y = monthly['TotalPrice']
    model = LinearRegression()
    model.fit(X, y)
    future_index = pd.DataFrame({
        'TimeIndex': range(len(monthly), len(monthly) + 6)})
    predictions = model.predict(future_index)
    return monthly, predictions

df = load_data()
rfm = compute_rfm(df)
monthly_data, predictions = predict_revenue(df)

# ── Sidebar ──
st.sidebar.title("Filters")
st.sidebar.markdown("---")

years = sorted(df['Year'].unique())
selected_years = st.sidebar.multiselect(
    "Select Year", years, default=years)

countries = sorted(df['Country'].unique())
selected_countries = st.sidebar.multiselect(
    "Select Countries", countries, 
    default=['United Kingdom'])

segments = rfm['Segment'].unique().tolist()
selected_segments = st.sidebar.multiselect(
    "Customer Segments", segments, default=segments)

# ── Filter ──
df_f = df[
    (df['Year'].isin(selected_years)) &
    (df['Country'].isin(selected_countries))]
rfm_f = rfm[rfm['Segment'].isin(selected_segments)]

# ── Title ──
st.markdown(
    "<h1 style='color:#00d4aa'>E-commerce Customer Behavior Intelligence</h1>",
    unsafe_allow_html=True)
st.markdown("Advanced analytics with RFM segmentation, cohort analysis and revenue forecasting")
st.markdown("---")

# ── Tabs ──
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview", 
    "Customer Segmentation", 
    "Geographic Analysis",
    "Revenue Forecast"])

# ════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Revenue",
                  f"£{df_f['TotalPrice'].sum():,.0f}")
    with col2:
        st.metric("Total Customers",
                  f"{df_f['CustomerID'].nunique():,}")
    with col3:
        st.metric("Total Transactions",
                  f"{df_f['InvoiceNo'].nunique():,}")
    with col4:
        avg = df_f.groupby('InvoiceNo')['TotalPrice'].sum().mean()
        st.metric("Average Basket", f"£{avg:,.2f}")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Monthly Revenue Trend")
        monthly = df_f.groupby(['Year','Month'])[
            'TotalPrice'].sum().reset_index()
        monthly['Date'] = pd.to_datetime(
            monthly[['Year','Month']].assign(DAY=1))
        monthly = monthly.sort_values('Date')
        fig = px.area(monthly, x='Date', y='TotalPrice',
                      color_discrete_sequence=['#00d4aa'])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Sales by Day of Week")
        day_order = ['Monday','Tuesday','Wednesday',
                     'Thursday','Friday','Sunday']
        day_sales = df_f.groupby('DayOfWeek')[
            'TotalPrice'].sum().reindex(day_order).reset_index()
        fig = px.bar(day_sales, x='DayOfWeek', y='TotalPrice',
                     color_discrete_sequence=['#e74c3c'])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 Products")
        top_p = df_f.groupby('Description')[
            'TotalPrice'].sum().sort_values(
            ascending=True).tail(10).reset_index()
        fig = px.bar(top_p, x='TotalPrice', y='Description',
                     orientation='h',
                     color_discrete_sequence=['#f39c12'])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Top 10 Countries")
        top_c = df_f.groupby('Country')[
            'TotalPrice'].sum().sort_values(
            ascending=True).tail(10).reset_index()
        fig = px.bar(top_c, x='TotalPrice', y='Country',
                     orientation='h',
                     color_discrete_sequence=['#3498db'])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════
# TAB 2 — CUSTOMER SEGMENTATION
# ════════════════════════════════
with tab2:
    st.subheader("RFM Customer Segmentation")

    col1, col2 = st.columns(2)
    with col1:
        segment_counts = rfm_f['Segment'].value_counts()
        colors = ['#2ecc71','#3498db','#f39c12',
                  '#e74c3c','#95a5a6']
        fig = px.pie(values=segment_counts.values,
                     names=segment_counts.index,
                     color_discrete_sequence=colors)
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        seg_rev = rfm_f.groupby('Segment')[
            'Monetary'].sum().sort_values(
            ascending=True).reset_index()
        fig = px.bar(seg_rev, x='Monetary', y='Segment',
                     orientation='h',
                     color_discrete_sequence=['#9b59b6'])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("RFM Scatter Analysis")
    fig = px.scatter(rfm_f, x='Recency', y='Monetary',
                     color='Segment', size='Frequency',
                     hover_data=['CustomerID'],
                     color_discrete_sequence=colors)
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segment Summary")
    summary = rfm_f.groupby('Segment').agg(
        Customers=('CustomerID','count'),
        Avg_Recency=('Recency','mean'),
        Avg_Frequency=('Frequency','mean'),
        Total_Revenue=('Monetary','sum'),
        Avg_Revenue=('Monetary','mean')
    ).round(2).reset_index()
    st.dataframe(summary, use_container_width=True)

# ════════════════════════════════
# TAB 3 — GEOGRAPHIC ANALYSIS
# ════════════════════════════════
with tab3:
    st.subheader("Global Sales Map")
    country_rev = df.groupby('Country')[
        'TotalPrice'].sum().reset_index()
    country_rev.columns = ['Country', 'Revenue']

    fig = px.choropleth(
        country_rev,
        locations='Country',
        locationmode='country names',
        color='Revenue',
        color_continuous_scale='Viridis',
        title='Revenue by Country')
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Revenue by Country")
    top_20 = country_rev.sort_values(
        'Revenue', ascending=True).tail(20)
    fig = px.bar(top_20, x='Revenue', y='Country',
                 orientation='h',
                 color='Revenue',
                 color_continuous_scale='Viridis')
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════
# TAB 4 — REVENUE FORECAST
# ════════════════════════════════
with tab4:
    st.subheader("Revenue Forecast - Next 6 Months")

    monthly_data['Date'] = pd.to_datetime(
        monthly_data[['Year','Month']].assign(DAY=1))
    last_date = monthly_data['Date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=6, freq='MS')

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_data['Date'],
        y=monthly_data['TotalPrice'],
        name='Historical Revenue',
        line=dict(color='#00d4aa', width=2)))
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=predictions,
        name='Forecasted Revenue',
        line=dict(color='#e74c3c', width=2, dash='dash')))
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_title='Date',
        yaxis_title='Revenue (£)')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast Details")
    forecast_df = pd.DataFrame({
        'Month': future_dates.strftime('%B %Y'),
        'Predicted Revenue': [f"£{p:,.0f}" for p in predictions]
    })
    st.dataframe(forecast_df, use_container_width=True)

# ── Footer ──
st.markdown("---")
st.markdown(
    "Built with Python, Streamlit & Plotly | "
    "Data: UCI ML Repository - Online Retail Dataset")