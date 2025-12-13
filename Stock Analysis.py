import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go 
from plotly.subplots import make_subplots
import datetime 
import ta # Technical Analysis library

# --- Configuration ---
st.set_page_config(
    page_title ="Stock Analysis ",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Utility Functions ---
@st.cache_data
def calculate_technical_indicators(data):
    """Calculates SMAs and RSI for the stock data."""
    # Simple Moving Averages
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['SMA_200'] = data['Close'].rolling(window=200).mean()
    
    # FIX for ValueError: Force the 'Close' data to be a 1D Series 
    close_prices = data['Close'].squeeze() 
    
    # Relative Strength Index (RSI) - using the fixed Series
    data['RSI'] = ta.momentum.RSIIndicator(close_prices).rsi()
    return data

@st.cache_data
def get_stock_info(ticker_symbol):
    """Fetches stock info safely."""
    stock = yf.Ticker(ticker_symbol)
    return stock.info

# --- Title and Input Columns ---
st.title("Stock Analysis Dashboard")
col1, col2, col3 = st.columns(3)

today = datetime.date.today() 
# FIX: Calculate yesterday's date to avoid issues with incomplete current-day market data
yesterday = today - datetime.timedelta(days=1) 

with col1:
    ticker = st.text_input("Enter Ticker Symbol (e.g., AAPL)", value="AAPL")
with col2:
    start_date = st.date_input('Start Date', datetime.date(2010, 1, 1))
with col3:
    # Set the default End Date to yesterday
    end_date = st.date_input('End Date', yesterday) 

# --- Data Fetching and Display Logic ---
if ticker:
    try:
        # 1. Download data and calculate indicators
        data = yf.download(ticker, start=start_date, end=end_date)
        data = calculate_technical_indicators(data)
        stock_info = get_stock_info(ticker)
        
        # Guard clause: Check if data was downloaded
        if data.empty:
             st.error(f"No historical data available for '{ticker}' in the specified date range. Please ensure the dates are correct.")
             st.stop()


        # --- Display Profile ---
        st.subheader(f"Company Profile: {ticker}")
        
        # Display key metrics using safe .get()
        st.write(stock_info.get('longBusinessSummary', 'Business Summary Not Available')) 
        st.markdown(f"**Sector:** {stock_info.get('sector', 'N/A')} | **Full-Time Employees:** {stock_info.get('fullTimeEmployees', 'N/A')} | **Website:** [{stock_info.get('website', 'N/A')}]({stock_info.get('website', '#')})")
        st.markdown(f"**P/E Ratio:** {stock_info.get('trailingPE', 'N/A'):.2f} | **Market Cap:** {'${:,.0f}'.format(stock_info.get('marketCap', 0))}")


        # --- Visualization Section (Charts) ---
        st.markdown("---")
        st.subheader("Price & Technical Analysis")
        
        # 2. Create Subplots for Price/Volume and RSI (60/20/20 split)
        fig = make_subplots(rows=3, cols=1, 
                            shared_xaxes=True, 
                            vertical_spacing=0.02,
                            row_heights=[0.6, 0.2, 0.2])

        # --- Row 1: Candlestick Chart with Moving Averages ---
        
        # Candlestick Trace
        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Candlestick',
            increasing_line_color='green', 
            decreasing_line_color='red'
        ), row=1, col=1)

        # 50-day SMA
        fig.add_trace(go.Scatter(x=data.index, y=data['SMA_50'], line=dict(color='blue', width=1), name='SMA 50'), row=1, col=1)
        # 200-day SMA
        fig.add_trace(go.Scatter(x=data.index, y=data['SMA_200'], line=dict(color='orange', width=1), name='SMA 200'), row=1, col=1)
        
        # --- Row 2: Volume Plot ---
        fig.add_trace(go.Bar(
            x=data.index, 
            y=data['Volume'], 
            name='Volume', 
            marker_color='grey',
            opacity=0.5
        ), row=2, col=1)
        
        # --- Row 3: RSI Plot ---
        fig.add_trace(go.Scatter(x=data.index, y=data['RSI'], line=dict(color='purple', width=1.5), name='RSI'), row=3, col=1)
        
        # Add Overbought (70) and Oversold (30) lines for RSI
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1, name='Overbought')
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1, name='Oversold')
        fig.update_yaxes(range=[0, 100], row=3, col=1, title="RSI")


        # --- Layout Customization ---
        fig.update_layout(
            title={'text': f'{ticker} Price, Volume, and Technical Indicators', 'x': 0.5},
            height=800,
            # Hide redundant x-axis labels on upper plots
            xaxis1_showticklabels=False,
            xaxis2_showticklabels=False,
            
            # Improve chart appearance
            template="plotly_white",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        # Clean up axes titles
        fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=3, col=1)
        
        # Ensure Rangeslider is visible and functional
        fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.05, row=1, col=1)


        # Display the final interactive chart
        st.plotly_chart(fig, use_container_width=True)


    except Exception as e:
        # Catch errors from yfinance or processing
        st.error(f"Error fetching or processing data for ticker '{ticker}'. Please ensure the ticker symbol is valid and the date range is appropriate.")
        st.exception(e)