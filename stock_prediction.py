import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import datetime
import altair as alt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ---------------- CONFIG ----------------
WINDOW_SIZE = 100

# ---------------- PAGE ----------------
st.set_page_config(page_title="StockVerse", layout="wide")
st.title("📈 Stock Price Prediction System")

# ---------------- FUNCTIONS ----------------
def convert_df_to_csv(df):
    return df.to_csv(index=True).encode("utf-8")

@st.cache_data(ttl=60 * 60 * 4)
def get_stock_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    if df.empty:
        return None
    return df

@st.cache_resource
def load_or_train_model(x_train, y_train, model_path):
    """
    Safe loader:
    - Keras 3 compatible
    - Auto retrain if old model breaks
    """
    if os.path.exists(model_path):
        try:
            return load_model(model_path, compile=False)
        except Exception:
            st.warning("⚠️ Old model incompatible. Retraining...")

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)),
        Dropout(0.2),
        LSTM(60, return_sequences=True),
        Dropout(0.3),
        LSTM(80),
        Dropout(0.4),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1,
        verbose=0
    )

    model.save(model_path)
    return model

# ---------------- INPUT ----------------
c1, c2, c3 = st.columns(3)
with c1:
    ticker = st.text_input("Stock Ticker", "AAPL")
with c2:
    start_date = st.date_input("Start Date", datetime.date(2010, 1, 1))
with c3:
    end_date = st.date_input("End Date", datetime.date.today())

MODEL_FILE = f"lstm_model_{ticker}.keras"

# ---------------- DATA ----------------
df = get_stock_data(ticker, start_date, end_date)
if df is None:
    st.error("❌ No data found for this ticker")
    st.stop()

st.subheader("Raw Stock Data")
st.write(df.tail())

# ---------------- ALTAIR CHART ----------------
st.subheader("Closing Price History")

df_chart = df.reset_index()
df_chart["Date"] = pd.to_datetime(df_chart["Date"])

chart = alt.Chart(df_chart).mark_line().encode(
    x="Date:T",
    y="Close:Q",
    tooltip=["Date:T", "Open:Q", "High:Q", "Low:Q", "Close:Q"]
).interactive()

st.altair_chart(chart, use_container_width=True)

# ---------------- CSV ----------------
st.download_button(
    "Download CSV",
    convert_df_to_csv(df),
    f"{ticker}_data.csv",
    "text/csv"
)

# ---------------- MOVING AVERAGE ----------------
st.subheader("Moving Average Analysis")

ma100 = df["Close"].rolling(100).mean()
ma200 = df["Close"].rolling(200).mean()

fig1, ax1 = plt.subplots(figsize=(12, 6))
ax1.plot(df.index, df["Close"], label="Close")
ax1.plot(df.index, ma100, label="MA 100")
ax1.plot(df.index, ma200, label="MA 200")
ax1.legend()
ax1.set_xlabel("Date")
ax1.set_ylabel("Price")
st.pyplot(fig1)

# ---------------- DATA PREP ----------------
data = df[["Close"]]
train_size = int(len(data) * 0.7)

train_data = data.iloc[:train_size]
test_data = data.iloc[train_size:]

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)

x_train, y_train = [], []
for i in range(WINDOW_SIZE, len(train_scaled)):
    x_train.append(train_scaled[i - WINDOW_SIZE:i])
    y_train.append(train_scaled[i])

x_train = np.array(x_train)
y_train = np.array(y_train)
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)

# ---------------- MODEL ----------------
model = load_or_train_model(x_train, y_train, MODEL_FILE)

# ---------------- TEST ----------------
past_100 = train_data.tail(WINDOW_SIZE)
final_df = pd.concat([past_100, test_data])

input_scaled = scaler.transform(final_df)

x_test, y_test = [], []
for i in range(WINDOW_SIZE, len(input_scaled)):
    x_test.append(input_scaled[i - WINDOW_SIZE:i])
    y_test.append(input_scaled[i])

x_test = np.array(x_test).reshape(-1, WINDOW_SIZE, 1)
y_test = np.array(y_test)

y_pred = model.predict(x_test, verbose=0)

y_test_inv = scaler.inverse_transform(y_test)
y_pred_inv = scaler.inverse_transform(y_pred)

# ---------------- PREDICTION GRAPH ----------------
st.subheader("Prediction vs Actual Price")

test_dates = df.index[train_size:]
test_dates = test_dates[-len(y_test_inv):]

fig2, ax2 = plt.subplots(figsize=(12, 6))
ax2.plot(test_dates, y_test_inv, label="Actual Price")
ax2.plot(test_dates, y_pred_inv, label="Predicted Price")
ax2.legend()
ax2.set_xlabel("Date")
ax2.set_ylabel("Price")
st.pyplot(fig2)

# ---------------- SIGNAL ----------------
st.subheader("Trading Signal")

last_actual = y_test_inv[-1][0]
last_pred = y_pred_inv[-1][0]
diff = ((last_pred - last_actual) / last_actual) * 100

if diff > 1:
    st.success(f"BUY 📈 (+{diff:.2f}%)")
elif diff < -1:
    st.error(f"SELL 📉 ({diff:.2f}%)")
else:
    st.warning(f"HOLD 🤝 ({diff:.2f}%)")

# ---------------- RETRAIN ----------------
if st.button("Retrain Model"):
    st.cache_resource.clear()
    st.rerun()
