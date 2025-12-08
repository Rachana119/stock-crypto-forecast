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

default_ticker = "AAPL" if asset_type == "Stock" else "BTC-USD"

ticker = st.sidebar.text_input(
    "Enter ticker symbol",
    value=default_ticker,
    help="Examples: AAPL, TSLA, BTC-USD, ETH-USD"
)

today = date.today()
one_year_ago = today - timedelta(days=365)

start_date = st.sidebar.date_input("Start date", value=one_year_ago)
end_date = st.sidebar.date_input("End date", value=today)

forecast_days = st.sidebar.slider(
    "Forecast next N days",
    min_value=3,
    max_value=30,
    value=7,
    help="Number of future days to predict"
)

# ---------- FETCH HISTORICAL DATA ----------
@st.cache_data
def load_data(symbol, start, end):
    df = yf.download(symbol, start=start, end=end, auto_adjust=False)

    # 🔹 IMPORTANT: flatten MultiIndex columns (e.g. ('Adj Close', 'AAPL'))
    if isinstance(df.columns, pd.MultiIndex):
        # drop the ticker level, keep only price names: 'Adj Close', 'Close', ...
        df.columns = df.columns.droplevel(-1)

    df.reset_index(inplace=True)
    return df

# ---------- MAIN LOGIC ----------
if not ticker.strip():
    st.error("❌ Please enter a valid ticker symbol.")
else:
    if end_date > today:
        st.warning("⚠ End date is in the future. Using today's date instead.")
        end_date = today

    with st.spinner("Fetching market data..."):
        data = load_data(ticker, start_date, end_date)

    if data.empty:
        st.error("No data found for the given symbol and date range.")
    else:
        # -------- DATA CLEANING --------
        data["Date"] = pd.to_datetime(data["Date"])

        # Only keep numeric conversion for columns that actually exist
        numeric_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in data.columns]
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        # Drop rows where Close is NaN
        data = data.dropna(subset=["Close"])
        data = data.sort_values("Date").reset_index(drop=True)

        st.success(f"Loaded {len(data)} records for **{ticker}**.")

        # ---------- SHOW RAW DATA ----------
        st.subheader("📄 Recent Data Preview")
        st.dataframe(data.tail())

        # ---------- CLOSING PRICE LINE CHART ----------
        st.subheader("📉 Closing Price Over Time")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data["Close"],
                mode="lines+markers",
                name="Close Price"
            )
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True, key="closing_price_chart")

        # ---------- MOVING AVERAGE ----------
        st.subheader("📊 Simple Moving Average Trend")

        window = st.slider("Moving Average Window (Days)", 5, 60, 20, 5)
        data["SMA"] = data["Close"].rolling(window=window).mean()

        fig_ma = go.Figure()
        fig_ma.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data["Close"],
                mode="lines",
                name="Close Price"
            )
        )
        fig_ma.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data["SMA"],
                mode="lines",
                name=f"{window}-Day SMA"
            )
        )
        fig_ma.update_layout(
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig_ma, use_container_width=True, key="sma_chart")

        # ---------- ML FORECAST (LINEAR REGRESSION) ----------
        st.subheader(f"🤖 ML Forecast for Next {forecast_days} Days")

        data_model = data[["Date", "Close"]].dropna().copy()
        data_model["t"] = np.arange(len(data_model))
        X = data_model[["t"]].values
        y = data_model["Close"].values

        if len(data_model) < 5:
            st.warning("Not enough data points for forecasting. Try a larger date range.")
        else:
            lr_model = LinearRegression()
            lr_model.fit(X, y)

            last_t = int(data_model["t"].iloc[-1])
            future_t = np.arange(last_t + 1, last_t + 1 + forecast_days, dtype=int)
            X_future = future_t.reshape(-1, 1)

            y_future = lr_model.predict(X_future)
            y_future = np.asarray(y_future).reshape(-1).tolist()

            last_date = data_model["Date"].iloc[-1]
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=forecast_days,
                freq="D"
            ).to_pydatetime().tolist()

            df_forecast = pd.DataFrame({
                "Date": future_dates,
                "Predicted_Close": y_future
            })

            # ---------- FORECAST PLOT ----------
            fig_forecast = go.Figure()
            fig_forecast.add_trace(
                go.Scatter(
                    x=data_model["Date"],
                    y=data_model["Close"],
                    mode="lines",
                    name="Historical"
                )
            )
            fig_forecast.add_trace(
                go.Scatter(
                    x=df_forecast["Date"],
                    y=df_forecast["Predicted_Close"],
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(dash="dash")
                )
            )
            fig_forecast.update_layout(
                xaxis_title="Date",
                yaxis_title="Price",
                template="plotly_white",
                height=400
            )
            st.plotly_chart(fig_forecast, use_container_width=True, key="forecast_chart")

            st.subheader("📌 Predicted Values")
            st.dataframe(df_forecast)

            # ---------- TREND ANALYSIS ----------
            last_close = float(data_model["Close"].iloc[-1])
            final_pred = float(df_forecast["Predicted_Close"].iloc[-1])
            change = final_pred - last_close

            if change > 0:
                trend = "📈 UP"
            elif change < 0:
                trend = "📉 DOWN"
            else:
                trend = "➖ FLAT"

            st.success(
                f"**Last Close:** {last_close:.2f} | "
                f"**Predicted After {forecast_days} Days:** {final_pred:.2f} | "
                f"**Trend:** {trend}"
            )
