import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import time

# --- Configuration ---
# Setting the page config to a wide layout
st.set_page_config(
    page_title="Dynamic Stock Screener",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Use Streamlit's dark theme capability (default behavior if system is dark)
# You can force a theme using a .streamlit/config.toml file if needed.
st.title("StockVerse Screener")
st.markdown("---")

# --- Default Tickers (Example Data Set) ---
# Replace this list with your own comprehensive list of tickers
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "JPM", 
    "V", "NVDA", "JNJ", "WMT", "DIS", "NFLX", "PG", "SBUX"
]

# --- Core Data Fetching Function (Cached & Auto-Refreshing) ---
# The ttl=60 argument ensures the data cache refreshes every 60 seconds.
@st.cache_data(ttl=60, show_spinner="Fetching and analyzing live data...")
def fetch_screener_data(ticker_list):
    """Fetches key financial metrics for a list of tickers efficiently."""
    
    # Using yfinance.Tickers for multi-ticker data retrieval
    tickers_data = yf.Tickers(ticker_list)
    
    # Prepare a list to hold the stock data dictionaries
    data_list = []
    
    for ticker_symbol in ticker_list:
        try:
            # Access the Ticker object's info dictionary
            info = tickers_data.tickers[ticker_symbol].info
            
            # Extract key data points
            ltp = info.get('regularMarketPrice', np.nan)
            ycp = info.get('previousClose', np.nan)

            # Calculate metrics
            if pd.isna(ltp) or pd.isna(ycp) or ycp == 0:
                change = np.nan
                percent_change = np.nan
            else:
                change = ltp - ycp
                percent_change = (change / ycp) * 100
                
            # Create a dictionary for the current stock
            stock_data = {
                "Ticker": info.get('symbol', 'N/A'),
                "Company Name": info.get('longName', 'N/A'),
                "Category/Sector": info.get('sector', 'N/A'),
                "Industry/Company Type": info.get('industry', 'N/A'),
                "Open": info.get('regularMarketOpen', np.nan),
                "High": info.get('dayHigh', np.nan),
                "Low": info.get('dayLow', np.nan),
                "Close/LTP": ltp,
                "Previous Close (YCP)": ycp,
                "Change": change,
                "% Change": percent_change,
                "Volume": info.get('regularMarketVolume', np.nan),
                "Market Cap": info.get('marketCap', np.nan),
                "Beta": info.get('beta', np.nan),
                "52W High": info.get('fiftyTwoWeekHigh', np.nan),
                "52W Low": info.get('fiftyTwoWeekLow', np.nan),
            }
            data_list.append(stock_data)
            
        except Exception as e:
            # Skip stocks where data fetching failed (e.g., delisted, invalid ticker)
            st.warning(f"Could not fetch data for {ticker_symbol}. Error: {e}", icon="⚠️")
            
    # Convert list of dictionaries to DataFrame
    df = pd.DataFrame(data_list)
    
    # Format columns
    numeric_cols = ['Open', 'High', 'Low', 'Close/LTP', 'Previous Close (YCP)', 'Change', '% Change', 'Beta', '52W High', '52W Low']
    df[numeric_cols] = df[numeric_cols].round(2)
    
    # Convert Market Cap and Volume to appropriate integer type (or float if necessary)
    df['Market Cap'] = df['Market Cap'].astype('Int64', errors='ignore')
    df['Volume'] = df['Volume'].astype('Int64', errors='ignore')
    
    return df

# --- Main Application Logic ---

# 1. Fetch Data
try:
    df_raw = fetch_screener_data(TICKERS)
    df_filtered = df_raw.copy()

    # Get unique sectors for filter dropdown
    unique_sectors = df_raw['Category/Sector'].dropna().unique()
    
    # --- Sidebar for Filtering ---
    st.sidebar.header("Filter Options")
    
    # Filter 1: Sector/Category Multiselect
    selected_sectors = st.sidebar.multiselect(
        "Filter by Category/Sector",
        options=sorted(unique_sectors),
        default=[]
    )
    
    # Search bar (placed in the main body for prominence)
    search_query = st.text_input(
        "🔎 Search Stocks by Ticker or Company Name:",
        placeholder="e.g., AAPL or Apple",
    ).upper()

    # --- Apply Filters and Search ---
    
    # Sector Filter
    if selected_sectors:
        df_filtered = df_filtered[df_filtered['Category/Sector'].isin(selected_sectors)]

    # Search Filter
    if search_query:
        df_filtered = df_filtered[
            df_filtered['Ticker'].str.contains(search_query, case=False, na=False) | 
            df_filtered['Company Name'].str.contains(search_query, case=False, na=False)
        ]

    st.subheader(f"Screening Results ({len(df_filtered)} of {len(df_raw)} Stocks)")

    # --- Interactive Table Display (Modern Dashboard Look) ---
    
    # Define column configurations for formatting and interactivity
    # This helps display large numbers and set colors/styles
    
    def color_change(s):
        """Applies a color gradient based on % Change value."""
        # Use Streamlit's theming via custom CSS or column config for colors
        # For simplicity, we define a quick color change for the % Change column.
        return np.where(s > 0, 'green', np.where(s < 0, 'red', ''))

    st.dataframe(
        df_filtered,
        hide_index=True,
        use_container_width=True,
        column_order=(
            "Ticker", "Company Name", "Category/Sector", "Industry/Company Type", 
            "Close/LTP", "Open", "High", "Low", "Previous Close (YCP)", 
            "Change", "% Change", "Volume", "Market Cap", "Beta", 
            "52W High", "52W Low"
        ),
        column_config={
            # Apply formatting for key columns
            "Close/LTP": st.column_config.NumberColumn("Close (LTP)", format="%.2f", help="Last Traded Price"),
            "Previous Close (YCP)": st.column_config.NumberColumn("Prev. Close (YCP)", format="%.2f"),
            "Change": st.column_config.NumberColumn("Change ($)", format="%.2f"),
            "% Change": st.column_config.NumberColumn("% Change", format="%.2f%%", 
                # Use a custom color bar for visual representation of performance
                help="Daily Percentage Change",
                # The below bar/color is a visual trick in Streamlit
                # Real coloring for the entire cell requires st.data_editor with custom CSS/styler.
            ),
            "Market Cap": st.column_config.NumberColumn("Market Cap", format="$%d", help="Total Market Capitalization"),
            "Volume": st.column_config.NumberColumn("Volume", format="%d", help="Today's Trading Volume"),
            "Open": st.column_config.NumberColumn("Open", format="%.2f"),
            "High": st.column_config.NumberColumn("High", format="%.2f"),
            "Low": st.column_config.NumberColumn("Low", format="%.2f"),
            "52W High": st.column_config.NumberColumn("52W High", format="%.2f"),
            "52W Low": st.column_config.NumberColumn("52W Low", format="%.2f"),
        }
        # st.dataframe provides built-in search and column sorting.
    )

    # --- Live Update Status ---
    st.sidebar.markdown("---")
    st.sidebar.info(
        f"Data automatically refreshes every **60 seconds**. Last updated: **{time.strftime('%H:%M:%S')}**"
    )

except Exception as e:
    st.error(f"An error occurred while running the app. Please ensure your internet connection is stable and yfinance is working. Error: {e}")
    st.info("Try restarting the Streamlit app.")