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

# --- CONFIGURATION & CONSTANTS ---
WINDOW_SIZE = 100
MODEL_FILE = 'lstm_stock_model.h5'
DATA_CACHE_TTL = 60 * 60 * 4  # 4 hours

# --- HELPER FUNCTIONS ---

def convert_df_to_csv(df):
    return df.to_csv(index=True).encode('utf-8')

@st.cache_data(ttl=DATA_CACHE_TTL)
def get_stock_data(ticker, start_date, end_date):
    try:
        df = yf.download(ticker, start_date, end_date)
        if df.empty:
            st.error("No data found. Check ticker symbol.")
            return None
        return df
    except Exception as e:
        st.error(e)
        return None

@st.cache_resource
def build_and_train_model(x_train, y_train, input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(60, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(80))
    model.add(Dropout(0.4))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')
    model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0)

    model.save(MODEL_FILE)
    return model

@st.cache_resource
def load_or_train_model(x_train, y_train):
    if os.path.exists(MODEL_FILE):
        return load_model(MODEL_FILE)
    else:
        return build_and_train_model(x_train, y_train, (x_train.shape[1], 1))

# --- APP SETUP ---
st.set_page_config(page_title="StockVerse", layout="wide")
st.title("📈 Stock Price Prediction")

# --- USER INPUT ---
col1, col2, col3 = st.columns(3)
with col1:
    ticker = st.text_input("Stock Ticker", "AAPL")
with col2:
    start_date = st.date_input("Start Date", datetime.date(2010, 1, 1))
with col3:
    end_date = st.date_input("End Date", datetime.date.today())

# --- DATA ---
df = get_stock_data(ticker, start_date, end_date)
if df is None:
    st.stop()

st.subheader("Raw Data")
st.write(df.tail())

# --- DATA PREPARATION ---
data = df[['Close']]
train_size = int(len(data) * 0.7)
train_data = data[:train_size]
test_data = data[train_size:]

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)

x_train, y_train = [], []
for i in range(WINDOW_SIZE, len(train_scaled)):
    x_train.append(train_scaled[i-WINDOW_SIZE:i])
    y_train.append(train_scaled[i])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)

# --- MODEL ---
model = load_or_train_model(x_train, y_train)

# --- TEST DATA ---
past_100 = train_data.tail(WINDOW_SIZE)
final_df = pd.concat([past_100, test_data])
input_data = scaler.transform(final_df)

x_test, y_test = [], []
for i in range(WINDOW_SIZE, len(input_data)):
    x_test.append(input_data[i-WINDOW_SIZE:i])
    y_test.append(input_data[i])

x_test = np.array(x_test).reshape(-1, WINDOW_SIZE, 1)
y_test = np.array(y_test)

# --- PREDICTION ---
y_pred = model.predict(x_test)
y_test_inv = scaler.inverse_transform(y_test)
y_pred_inv = scaler.inverse_transform(y_pred)

# --- PLOT ---
st.subheader("Prediction vs Actual")
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(y_test_inv, label="Actual")
ax.plot(y_pred_inv, label="Predicted")
ax.legend()
st.pyplot(fig)

# --- SIGNAL ---
last_actual = y_test_inv[-1][0]
last_pred = y_pred_inv[-1][0]

if last_pred > last_actual * 1.01:
    st.success("BUY 📈")
elif last_pred < last_actual * 0.99:
    st.error("SELL 📉")
else:
    st.warning("HOLD 🤝")

# --- RETRAIN BUTTON ---
if st.button("Retrain Model"):
    st.cache_resource.clear()
    st.rerun()
