import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from sklearn.linear_model import LinearRegression
from datetime import date, timedelta

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Stock & Crypto Market Forecast", page_icon="📈", layout="wide")

st.title("📈 Stock & Crypto Market Trend Forecasting App")
st.write("View real-time market data, visualize trends, and forecast future prices using Machine Learning.")

# ---------- SIDEBAR INPUT SECTION ----------
asset_type = st.sidebar.radio("Select Asset Type", ["Stock", "Crypto"])

# Default suggestions
if asset_type == "Stock":
    default_ticker = "AAPL"  # Apple
else:
    default_ticker = "BTC-USD"  # Bitcoin

ticker = st.sidebar.text_input("Enter ticker symbol", value=default_ticker, help="Examples: AAPL, TSLA, BTC-USD, ETH-USD")

# Date range selector
today = date.today()
one_year_ago = today - timedelta(days=365)

start_date = st.sidebar.date_input("Start date", value=one_year_ago)
end_date = st.sidebar.date_input("End date", value=today)

# Forecast range slider
forecast_days = st.sidebar.slider(
    "Forecast next N days",
    min_value=3,
    max_value=30,
    value=7,
    help="Number of future days to predict"
)

# Load data button
load_button = st.sidebar.button("Load & Analyze Data")

# ---------- FETCH HISTORICAL DATA ----------
@st.cache_data
def load_data(symbol, start, end):
    df = yf.download(symbol, start=start, end=end)
    df.reset_index(inplace=True)
    return df


if load_button:
    if not ticker.strip():
        st.error("❌ Please enter a valid Ticker symbol.")
        st.stop()

    with st.spinner("Fetching market data..."):
        data = load_data(ticker, start_date, end_date)

    if data.empty:
        st.error("No data found for the given symbol and date range.")
        st.stop()

    st.success(f"Loaded {len(data)} records for **{ticker}**.")

    # ---------- SHOW RAW DATA ----------
    st.subheader("📄 Recent Data Preview")
    st.dataframe(data.tail())

    # ---------- CLOSING PRICE LINE CHART ----------
    st.subheader("📉 Closing Price Over Time")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["Date"], y=data["Close"], mode="lines", name="Close Price"))
    fig.update_layout(xaxis_title="Date", yaxis_title="Price", template="plotly_white", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # ---------- MOVING AVERAGE TREND ----------
    st.subheader("📊 Simple Moving Average Trend")

    window = st.slider("Moving Average Window (Days)", min_value=5, max_value=60, value=20, step=5)

    data["SMA"] = data["Close"].rolling(window=window).mean()

    fig_ma = go.Figure()
    fig_ma.add_trace(go.Scatter(x=data["Date"], y=data["Close"], mode="lines", name="Close Price"))
    fig_ma.add_trace(go.Scatter(x=data["Date"], y=data["SMA"], mode="lines", name=f"{window}-Day SMA"))
    fig_ma.update_layout(xaxis_title="Date", yaxis_title="Price", template="plotly_white", height=400)
    st.plotly_chart(fig_ma, use_container_width=True)

    # ---------- ML FORECAST (LINEAR REGRESSION) ----------
    st.subheader(f"🤖 ML Forecast for Next {forecast_days} Days")

    # Prepare model data
    data_model = data[["Date", "Close"]].dropna()
    data_model["t"] = np.arange(len(data_model))
    X = data_model[["t"]].values
    y = data_model["Close"].values

    lr_model = LinearRegression()
    lr_model.fit(X, y)

    # Future prediction
    last_t = data_model["t"].iloc[-1]
    future_t = np.arange(last_t + 1, last_t + 1 + forecast_days)
    X_future = future_t.reshape(-1, 1)
    y_future = lr_model.predict(X_future)

    # Create forecast dataframe
    last_date = data_model["Date"].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D")

    df_forecast = pd.DataFrame({"Date": future_dates, "Predicted_Close": y_future})

    # Forecast plot
    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(x=data_model["Date"], y=data_model["Close"], mode="lines", name="Historical"))
    fig_forecast.add_trace(go.Scatter(x=df_forecast["Date"], y=df_forecast["Predicted_Close"], mode="lines", name="Forecast", line=dict(dash="dash")))
    fig_forecast.update_layout(xaxis_title="Date", yaxis_title="Price", template="plotly_white", height=400)
    st.plotly_chart(fig_forecast, use_container_width=True)

    st.write("📌 Predicted Values")
    st.dataframe(df_forecast)

    # ---------- TREND ANALYSIS ----------
    last_close = data_model["Close"].iloc[-1]
    final_pred = df_forecast["Predicted_Close"].iloc[-1]
    change = final_pred - last_close

    if change > 0:
        trend = "📈 UP"
    elif change < 0:
        trend = "📉 DOWN"
    else:
        trend = "➖ FLAT"

    st.success(f"**Last Close:** {last_close:.2f} | **Predicted After {forecast_days} Days:** {final_pred:.2f} | **Trend:** {trend}")

