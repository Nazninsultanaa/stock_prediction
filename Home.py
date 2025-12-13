import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime
import time 

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="StockVerse - Home", layout="wide")
st.title("📈 StockVerse – Market Dashboard")

# ------------------------------
# TICKERS
# ------------------------------
MAJOR_INDICES = ["^GSPC", "^IXIC", "^DJI"]
TRENDING = ["AAPL", "MSFT", "TSLA", "AMZN", "GOOGL", "NVDA"]

# ------------------------------
# FETCH FUNCTION (TTL set to 30s for fast refresh)
# ------------------------------
@st.cache_data(ttl=30) 
def get_live_data(tickers):
    """Fetch live market data using yfinance."""
    try:
        # Try fetching 1-minute interval data for the current day
        data = yf.download(tickers, period="1d", interval="1m", progress=False)
        
        if data.empty:
            # Fallback to daily data if 1m is empty (e.g., outside market hours)
            data = yf.download(tickers, period="1d", progress=False)
            if data.empty:
                return None
            
            # Use last day's close and previous day's close
            latest_close = data["Close"].iloc[-1]
            prev_close = data["Close"].iloc[-2] if len(data) > 1 else latest_close
        else:
            # Live data is available: Use latest close vs. open close
            latest_close = data["Close"].iloc[-1]
            prev_close = data["Close"].iloc[0] 

    except Exception as e:
        return None

    result = {}
    
    # Process results
    if isinstance(latest_close, pd.Series):
        for t in tickers:
            cp = latest_close.get(t, 0)
            pp = prev_close.get(t, cp)
            delta = cp - pp
            pct = (delta / pp) * 100 if pp != 0 else 0
            result[t] = {"price": cp, "delta": delta, "pct": pct}
    
    return result

# --------------------------------------------------------
# APPLICATION LOOP FOR REAL-TIME UPDATES
# --------------------------------------------------------

# Create an empty container to hold the content
placeholder = st.empty()

# Start the loop for continuous update
while True:
    with placeholder.container():
        
        # ---
        # TIMESTAMP & FETCH MARKET DATA
        # ---
        st.markdown(f"***Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}***")
        st.markdown("---")
        
        with st.spinner("Fetching live market data..."):
            all_tickers = list(set(MAJOR_INDICES + TRENDING))
            market_data = get_live_data(all_tickers)

        if not market_data:
            st.error("❌ **Data fetch failed!** Please check your internet connection or try again later.")

        # ------------------------------
        # MAJOR INDICES
        # ------------------------------
        st.subheader(" Indices ")
        with st.container(border=True):
            cols = st.columns(len(MAJOR_INDICES))
            for i, t in enumerate(MAJOR_INDICES):
                if t in market_data:
                    d = market_data[t]
                    cols[i].metric(
                        label=t,
                        value=f"${d['price']:.2f}",
                        delta=f"{d['delta']:.2f} ({d['pct']:.2f}%)"
                    )
                else:
                    cols[i].info(f"Data for {t} unavailable.")
        st.markdown("---")
        # ------------------------------
        # TRENDING STOCKS DATA & TOP MOVERS
        # ------------------------------
        st.subheader("📌 Trending Stocks Overview")

        # Prepare DataFrame
        df = pd.DataFrame([
            {"Ticker": t, 
             "Price": market_data[t]["price"], 
             "Change ($)": market_data[t]["delta"],
             "% Change": market_data[t]["pct"]} 
            for t in TRENDING if t in market_data
        ])

        # Apply color based on % Change
        def color_change(val):
            color = 'green' if val > 0 else 'red' if val < 0 else 'gray'
            return f'color: {color}'

        st.dataframe(
            df.style
              .format({"Price": "${:.2f}", "Change ($)": "{:.2f}", "% Change": "{:.2f}%"})
              .applymap(color_change, subset=['% Change']),
            use_container_width=True
        )

        st.markdown("---")
        
        # TOP GAINERS / LOSERS
        st.subheader("🔥 Top Movers Today")
        if not df.empty:
            gainers = df.sort_values("% Change", ascending=False).head(3).reset_index(drop=True)
            losers = df.sort_values("% Change").head(3).reset_index(drop=True)

            col1, col2 = st.columns(2)
            with col1:
                st.write("🔥 **Top 3 Gainers**")
                st.dataframe(
                    gainers.style.format({"Price": "${:.2f}", "Change ($)": "{:.2f}", "% Change": "{:.2f}%"}),
                    use_container_width=True,
                    hide_index=True
                )
            with col2:
                st.write("❄️ **Top 3 Losers**")
                st.dataframe(
                    losers.style.format({"Price": "${:.2f}", "Change ($)": "{:.2f}", "% Change": "{:.2f}%"}),
                    use_container_width=True,
                    hide_index=True
                )
        else:
            st.info("No trending stock data available to calculate gainers/losers.")

        st.markdown("---")


        # ------------------------------
        # LATEST MARKET NEWS (STATIC)
        # ------------------------------
        st.subheader("📰 Latest Market News")

        news_items = [
            {
                "title": "Stock Market Edges Higher as Investors Await Next Week's Data",
                "publisher": "CNBC",
                "date": "27 Feb 2025",
                "summary": "U.S. stocks moved slightly higher on Thursday as traders looked ahead to key inflation data expected next week.",
                "link": "https://www.cnbc.com/markets/"
            },
            {
                "title": "Nvidia Surges as AI Chip Demand Remains Strong",
                "publisher": "Yahoo Finance",
                "date": "26 Feb 2025",
                "summary": "Nvidia shares extended gains as the company continues to dominate the AI semiconductor market.",
                "link": "https://finance.yahoo.com/topic/stock-market-news/"
            },
            {
                "title": "Tesla to Cut Prices Again as Competition Intensifies",
                "publisher": "Reuters",
                "date": "25 Feb 2025",
                "summary": "Tesla is reportedly preparing for another price cut in key markets as competitors continue to pressure EV sales.",
                "link": "https://www.reuters.com/business/autos-transportation/"
            }
        ]

        num_columns = 3 
        cols = st.columns(num_columns)

        for i, item in enumerate(news_items):
            with cols[i % num_columns]:
                with st.container(border=True):
                    st.markdown(f"**{item['title']}**")
                    st.caption(f"**{item['publisher']}** | {item['date']}")
                    with st.expander("Read Summary"):
                         st.write(item['summary'])
                    st.markdown(f"[Read Full Article →]({item['link']})")

    # Wait for 30 seconds
    time.sleep(30)
    
    # Rerun the entire script to fetch new data
    st.rerun()