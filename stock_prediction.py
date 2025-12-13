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
import joblib
joblib.dump(model, "model.pkl")

# --- CONFIGURATION & CONSTANTS ---
WINDOW_SIZE = 100 # Number of days to look back for prediction
MODEL_FILE = 'lstm_stock_model.h5'
DATA_CACHE_TTL = 60 * 60 * 4 # 4 hours for stock data cache

# --- HELPER FUNCTIONS ---

def convert_df_to_csv(df):
    """Converts a DataFrame to a CSV format for download."""
    return df.to_csv(index=True).encode('utf-8')

@st.cache_data(ttl=DATA_CACHE_TTL)
def get_stock_data(ticker, start_date, end_date):
    """Fetches stock data using yfinance and caches it."""
    try:
        df = yf.download(ticker, start_date, end_date)
        if df.empty:
            st.error(f"Could not retrieve data for ticker: {ticker}. Please check the symbol or date range.")
            return None
        return df
    except Exception as e:
        st.error(f"An error occurred while fetching data: {e}")
        return None

@st.cache_resource
def build_and_train_model(x_train, y_train, input_shape):
    """Builds, trains, and saves a new LSTM model."""
    with st.spinner("Model file not found. Building and training a new LSTM model..."):
        # 1. Build the LSTM Model
        model = Sequential()
        model.add(LSTM(units=50, activation='relu', return_sequences=True,
                       input_shape=input_shape))
        model.add(Dropout(0.2))
        
        model.add(LSTM(units=60, activation='relu', return_sequences=True))
        model.add(Dropout(0.3))

        model.add(LSTM(units=80, activation='relu'))
        model.add(Dropout(0.4))
        
        model.add(Dense(units=1))

        # 2. Compile and Train
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        # Reduced epochs for Streamlit demonstration
        model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0)
        
        # 3. Save the Model
        try:
            model.save(MODEL_FILE)
            st.success(f"Model trained and saved as '{MODEL_FILE}'.")
        except Exception as e:
            st.warning(f"Could not save the model to disk: {e}")
            
        return model

@st.cache_resource
def load_or_train_model(x_train, y_train):
    """Loads an existing model or trains a new one."""
    # Ensure a directory check/creation is not strictly necessary for single file
    
    if os.path.exists(MODEL_FILE):
        try:
            # We enforce a clear cache button logic instead of auto-retrain on load error
            return load_model(MODEL_FILE)
        except Exception as e:
            st.warning(f"Error loading existing model: {e}. Training new model.")
            # Clear resource cache to prevent using bad model reference
            st.cache_resource.clear()
            return build_and_train_model(x_train, y_train, (x_train.shape[1], 1))
    else:
        # Train if file does not exist
        return build_and_train_model(x_train, y_train, (x_train.shape[1], 1))

# --- APP SETUP ---

st.set_page_config(
    page_title="StockVerse - Trend Prediction", 
    page_icon=":moneybag:",
    layout="wide"
)

# Custom Header/Styling (Simplified)
st.markdown("""
    <style>
        .custom-header {
            background-color: #1e3a8a; 
            color: white;
            padding: 15px 30px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            font-size: 2em;
            font-weight: 800;
            border-radius: 0 0 10px 10px;
            margin-bottom: 20px;
        }
    </style>
    <div class="custom-header">StockVerse</div>
""", unsafe_allow_html=True)

st.title('📈 Stock Price Prediction ')

# --- USER INPUTS ---

col1, col2, col3 = st.columns(3)
with col1:
    user_input = st.text_input('Enter stock ticker', 'AAPL')
with col2:
    start_date = st.date_input('Start Date', datetime.date(2010, 1, 1))
with col3:
    end_date = st.date_input('End Date', datetime.date(2025, 2, 2))


# --- DATA FETCHING ---
df = get_stock_data(user_input, start_date, end_date)

if df is None:
    st.stop()

# --- 1. RAW DATA & CLOSING PRICE CHART ---
st.subheader(f' Raw Data & Closing Price History for {user_input}')
st.write(df.tail())

df_chart_1 = df.reset_index()

chart_1 = alt.Chart(df_chart_1).mark_line().encode(
    x='Date:T',
    y=alt.Y('Close:Q', title='Price (USD)'),
    tooltip=[
        alt.Tooltip('Date:T', format='%Y-%m-%d'),
        'Open:Q',
        'High:Q',
        'Close:Q',
        'Volume:Q' 
    ]
).properties(
    title=f'{user_input} Closing Price History'
).interactive()

st.altair_chart(chart_1, use_container_width=True)

st.download_button(
    label="Download Full Stock Data (.csv)",
    data=convert_df_to_csv(df), 
    file_name=f'{user_input}_full_stock_data.csv',
    mime='text/csv',
)
st.markdown("---")

# --- 2. MOVING AVERAGES ---
st.subheader('Closing Price with 100-day & 200-day Moving Averages')
ma100 = df.Close.rolling(WINDOW_SIZE).mean()
ma200 = df.Close.rolling(200).mean()

fig3, ax = plt.subplots(figsize=(12, 6))
ax.plot(ma100, 'r', label='MA100')
ax.plot(ma200, 'g', label='MA200')
ax.plot(df.Close, 'b', label='Close Price', alpha=0.5)
ax.legend()
ax.set_title(f'{user_input} Price vs Moving Averages')
ax.set_xlabel('Date')
ax.set_ylabel('Price (USD)')
st.pyplot(fig3)
st.markdown("---")

# --- 3. DATA PREPARATION FOR MODEL ---

# Splitting Data (70% Training, 30% Testing)
data_training = pd.DataFrame(df['Close'][0:int(len(df) * 0.70)])
data_testing = pd.DataFrame(df['Close'][int(len(df) * 0.70): int(len(df))])

# Scaling Training Data (Fit ONLY on Training Data)
scaler = MinMaxScaler(feature_range=(0, 1))
data_training_array = scaler.fit_transform(data_training)

# Create training sequences (X_train and Y_train)
x_train = []
y_train = []
for i in range(WINDOW_SIZE, data_training_array.shape[0]):
    x_train.append(data_training_array[i - WINDOW_SIZE:i])
    y_train.append(data_training_array[i])

x_train, y_train = np.array(x_train), np.array(y_train)

# Reshape for LSTM (samples, timesteps, features)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# --- MODEL LOADING/TRAINING ---

model = load_or_train_model(x_train, y_train)

# --- PREPARE TESTING DATA ---
past_100_days = data_training.tail(WINDOW_SIZE)
final_df = pd.concat([past_100_days, data_testing], ignore_index=True)

# Scale all test input data using the same scaler fitted on training data
input_data = scaler.transform(final_df) 

# Create test sequences (X_test and Y_test)
x_test = []
y_test = []

for i in range(WINDOW_SIZE, input_data.shape[0]):
    x_test.append(input_data[i - WINDOW_SIZE:i])
    # The actual value (y_test) is the price point *after* the 100-day window
    y_test.append(input_data[i]) 

x_test, y_test = np.array(x_test), np.array(y_test)

# Reshape for LSTM (samples, timesteps, features)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# Making Predictions
y_predicted = model.predict(x_test)

# --- 4. Reverse Scaling (Denormalization) ---
# IMPORTANT: Inverse transform the Y data (actual and predicted) back to actual prices
y_test_unscaled = scaler.inverse_transform(y_test)
y_predicted_unscaled = scaler.inverse_transform(y_predicted)

# --- PREDICTION PLOT ---
st.subheader(' Prediction vs Original Price')

# Create a clean date index for the test data segment
test_dates = df.index[int(len(df) * 0.70):]
if len(test_dates) > len(y_test_unscaled):
    # Align the test dates with the length of the predicted array (due to WINDOW_SIZE offset)
    test_dates = test_dates[-len(y_test_unscaled):]

fig4, ax = plt.subplots(figsize=(12, 6))

ax.plot(test_dates, y_test_unscaled, 'r', label='Original Price')
ax.plot(test_dates, y_predicted_unscaled, 'g', label='Predicted Price')

ax.set_xlabel('Date')
ax.set_ylabel('Price (USD)')
ax.set_title(f'{user_input} Stock Price Prediction vs Actual')
ax.legend()
st.pyplot(fig4)
st.markdown("---")

# --- 5. TRADING SIGNAL GENERATION ---
st.subheader('Trading Signal')

# Get the last data points
last_actual = y_test_unscaled[-1][0]
last_pred = y_predicted_unscaled[-1][0]

# Percentage difference
diff = ((last_pred - last_actual) / last_actual) * 100

# ---- FIXED Decision Logic ----
if last_pred > last_actual * 1.01:   # predicted price 1% above actual
    signal = "BUY 📈"
    color = "#10b981"
    reason = f"Predicted price is higher than the current market price (+{diff:.2f}%)."

elif last_pred < last_actual * 0.99:  # predicted price 1% below actual
    signal = "SELL 📉"
    color = "#ef4444"
    reason = f"Predicted price is lower than the current market price (-{abs(diff):.2f}%)."

else:
    signal = "HOLD 🤝"
    color = "#f59e0b"
    reason = f"Market expected to stay flat ({diff:.2f}%)."

# Display Signal
st.markdown(f"""
    <div style='text-align:center; padding:20px; border: 2px solid {color}; 
    border-radius:12px; background-color:#fef3c7;'>
        <h2 style='color:{color}; margin-top:0;'>{signal}</h2>
        <p style='font-size:16px;'>{reason}</p>
        <p><b>Last Actual Price:</b> ${last_actual:.2f}   |  
        <b>Predicted Price:</b> ${last_pred:.2f}</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# Footer
st.markdown("""
<div style="text-align: center; padding: 10px; font-size: 0.8em; color: gray;">
    © 2025 StockVerse. Data provided by yfinance.
</div>
""", unsafe_allow_html=True)

if st.button('Retrain Model (Clear Cache)', help='Click to train new model'):
    st.cache_resource.clear()
    st.rerun()
