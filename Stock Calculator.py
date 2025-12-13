import streamlit as st
import numpy as np

# --- Configuration and Setup ---
st.set_page_config(
    page_title="StockVerse - Financial Calculators",
    page_icon="🧮",
    layout="wide"
)

# Website Name for context
WEBSITE_NAME = "StockVerse" 
CALCULATOR_OPTIONS = [
    "Profit / Loss Calculator",
    "Average Buy Price Calculator",
    "SIP Calculator",
    "CAGR Calculator",
    "Position Size Calculator",
    "Intrinsic Value Calculator (Graham Formula)",
    "Dividend Yield Calculator",
    "CAPM Expected Return Calculator",
    "Stop-Loss / Target Calculator",
    "Investment Growth (Future Value)",
    "Break-Even Calculator",
    "Tax & Brokerage Calculator"
]

# --- Calculation Functions ---

def render_profit_loss():
    st.markdown("Calculate the gain or loss realized from a stock trade.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        buy_price = st.number_input("Buying Price per Share ($)", min_value=0.01, value=100.0, format="%.2f")
    with col2:
        sell_price = st.number_input("Selling Price per Share ($)", min_value=0.01, value=115.0, format="%.2f")
    with col3:
        quantity = st.number_input("Number of Shares", min_value=1, value=100, step=1)

    if buy_price and sell_price and quantity:
        p_l = (sell_price - buy_price) * quantity
        p_l_pct = (p_l / (buy_price * quantity)) * 100
        
        st.metric(label="Total Profit / Loss", value=f"${p_l:,.2f}", delta=f"{p_l_pct:,.2f}%")
    else:
        st.info("Enter all required inputs to calculate P/L.")

def render_average_buy_price():
    st.markdown("Determine your average acquisition price after multiple purchases.")
    
    st.subheader("Purchase 1")
    col1, col2 = st.columns(2)
    with col1:
        q1 = st.number_input("Quantity 1", min_value=0, value=50, key="q1")
    with col2:
        p1 = st.number_input("Price 1 ($)", min_value=0.0, value=100.0, key="p1")

    st.subheader("Purchase 2")
    col3, col4 = st.columns(2)
    with col3:
        q2 = st.number_input("Quantity 2", min_value=0, value=75, key="q2")
    with col4:
        p2 = st.number_input("Price 2 ($)", min_value=0.0, value=90.0, key="p2")

    total_amount = (q1 * p1) + (q2 * p2)
    total_quantity = q1 + q2

    if total_quantity > 0:
        avg_price = total_amount / total_quantity
        st.metric(label="Average Buy Price", value=f"${avg_price:,.2f}")
    else:
        st.info("Enter valid quantities and prices.")
        
def render_sip():
    st.markdown("Estimate the future value of your Systematic Investment Plan (SIP).")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        monthly_investment = st.number_input("Monthly Investment ($)", min_value=10, value=500)
    with col2:
        annual_rate = st.number_input("Expected Annual Return (%)", min_value=0.1, value=12.0)
    with col3:
        tenure_years = st.number_input("Investment Tenure (Years)", min_value=1, value=10)

    # Simplified Future Value of Annuity calculation
    if monthly_investment and annual_rate and tenure_years:
        monthly_rate = (annual_rate / 100) / 12
        total_months = tenure_years * 12
        
        if monthly_rate == 0:
            fv = monthly_investment * total_months # Simple sum if rate is 0
        else:
            fv = monthly_investment * (((1 + monthly_rate)**total_months - 1) / monthly_rate) * (1 + monthly_rate)
        
        total_invested = monthly_investment * total_months
        total_profit = fv - total_invested
        
        st.metric(label="Estimated Future Value", value=f"${fv:,.2f}")
        
        col_inv, col_prof = st.columns(2)
        with col_inv:
            st.metric(label="Total Invested Amount", value=f"${total_invested:,.2f}")
        with col_prof:
            st.metric(label="Total Interest/Profit", value=f"${total_profit:,.2f}")
    else:
        st.info("Enter investment details.")

def render_cagr():
    st.markdown("Calculate the Compound Annual Growth Rate (CAGR) of an investment.")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        start_value = st.number_input("Starting Value ($)", min_value=1.0, value=10000.0)
    with col2:
        end_value = st.number_input("Ending Value ($)", min_value=1.0, value=25000.0)
    with col3:
        years = st.number_input("Investment Period (Years)", min_value=1.0, value=5.0)

    if start_value > 0 and end_value > 0 and years > 0:
        try:
            cagr = ((end_value / start_value)**(1 / years)) - 1
            st.metric(label="CAGR (Compound Annual Growth Rate)", value=f"{cagr * 100:,.2f}%")
        except Exception:
            st.error("Error in calculation. Check your inputs.")
    else:
        st.info("Enter starting value, ending value, and investment years.")

def render_position_size():
    st.markdown("Determine the number of shares to buy to manage risk per trade.")
    
    col1, col2 = st.columns(2)
    with col1:
        account_size = st.number_input("Total Trading Account Size ($)", min_value=100.0, value=20000.0)
        entry_price = st.number_input("Entry Price ($)", min_value=0.01, value=150.0)
    with col2:
        risk_per_trade_pct = st.slider("Risk per Trade (%)", min_value=0.5, max_value=5.0, value=1.0, step=0.1)
        stop_loss_price = st.number_input("Stop Loss Price ($)", min_value=0.01, value=145.0)

    if account_size > 0 and entry_price > 0 and stop_loss_price > 0:
        if stop_loss_price >= entry_price:
            st.error("Stop Loss price must be lower than the Entry Price for a long position.")
            return

        risk_amount = account_size * (risk_per_trade_pct / 100)
        stop_loss_distance = entry_price - stop_loss_price
        
        position_size = risk_amount / stop_loss_distance
        
        st.metric(label="Max Risk Amount", value=f"${risk_amount:,.2f}")
        st.metric(label="Position Size (Shares)", value=f"{int(position_size):,}")
    else:
        st.info("Enter all required inputs.")

def render_intrinsic_value():
    st.markdown("Estimate the fundamental value of a stock using a simplified Benjamin Graham formula.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        eps = st.number_input("Earnings Per Share (EPS)", min_value=0.01, value=5.0)
    with col2:
        growth_rate = st.number_input("Expected Growth Rate (%)", min_value=0.0, value=10.0)
    with col3:
        y_rate = st.number_input("Current AAA Corporate Bond Yield (%)", min_value=0.1, value=4.4) # Placeholder for the 4.4 multiplier

    if eps > 0 and y_rate > 0:
        # Graham Formula: IV = (EPS * (8.5 + 2 * Growth Rate) * 4.4) / Y Rate
        # Note: 8.5 is for non-growth stock, 2*G is for growth factor, 4.4 is the historical avg bond yield
        
        try:
            # Formula is adjusted to use the AAA Corporate Bond Yield (Y Rate) as the denominator yield
            # Formula used: IV = EPS * (8.5 + 2 * g) * (4.4 / Y)
            intrinsic_value = eps * (8.5 + 2 * growth_rate) * (4.4 / y_rate)
            
            st.metric(label="Estimated Intrinsic Value per Share", value=f"${intrinsic_value:,.2f}")
            st.caption(f"Based on the simplified Graham formula: IV = EPS * (8.5 + 2g) * (4.4 / {y_rate}%)")
        except ZeroDivisionError:
            st.error("AAA Corporate Bond Yield cannot be zero.")
    else:
        st.info("Enter valid EPS and Yield.")

def render_dividend_yield():
    st.markdown("Calculate the annual return from dividends based on the current price.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        annual_dividend = st.number_input("Total Annual Dividend Per Share ($)", min_value=0.01, value=2.0)
    with col2:
        stock_price = st.number_input("Current Stock Price ($)", min_value=0.01, value=50.0)
    
    if annual_dividend > 0 and stock_price > 0:
        dividend_yield = (annual_dividend / stock_price) * 100
        st.metric(label="Dividend Yield", value=f"{dividend_yield:,.2f}%")
    else:
        st.info("Enter dividend and stock price.")

def render_capm():
    st.markdown("Estimate the required rate of return for an asset using the Capital Asset Pricing Model (CAPM).")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        risk_free_rate = st.number_input("Risk-Free Rate (%) - (Rf)", min_value=0.0, value=3.0)
    with col2:
        beta = st.number_input("Stock Beta (β)", min_value=0.0, value=1.2, step=0.1)
    with col3:
        market_return = st.number_input("Expected Market Return (%) - (Rm)", min_value=0.1, value=8.0)

    if market_return < risk_free_rate:
        st.warning("Expected Market Return is usually greater than the Risk-Free Rate.")
    
    # E(Ri) = Rf + Beta * (E(Rm) - Rf)
    expected_return = risk_free_rate + beta * (market_return - risk_free_rate)
    
    st.metric(label="Expected Rate of Return (E(Ri))", value=f"{expected_return:,.2f}%")
    st.caption("E(Ri) = Rf + β * (Rm - Rf)")


def render_sl_target():
    st.markdown("Set strategic Stop-Loss (SL) and Target prices based on a percentage of your entry price.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        entry_price = st.number_input("Entry Price ($)", min_value=0.01, value=200.0, key="sl_entry")
    with col2:
        sl_pct = st.number_input("Stop Loss (%)", min_value=0.1, value=5.0, key="sl_pct")
    with col3:
        target_pct = st.number_input("Target Price (%)", min_value=0.1, value=10.0, key="target_pct")

    if entry_price > 0:
        stop_loss_price = entry_price * (1 - (sl_pct / 100))
        target_price = entry_price * (1 + (target_pct / 100))
        
        col_sl, col_target = st.columns(2)
        with col_sl:
            st.metric(label=f"Stop-Loss Price ({sl_pct}%)", value=f"${stop_loss_price:,.2f}")
        with col_target:
            st.metric(label=f"Target Price ({target_pct}%)", value=f"${target_price:,.2f}")
    else:
        st.info("Enter a valid entry price.")

def render_future_value():
    st.markdown("Calculate how much your lump-sum investment will be worth in the future.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        present_value = st.number_input("Present Value / Initial Investment ($)", min_value=1.0, value=5000.0)
    with col2:
        annual_rate = st.number_input("Annual Interest Rate (%)", min_value=0.1, value=7.0, key="fv_rate")
    with col3:
        years = st.number_input("Number of Years", min_value=1, value=15, key="fv_years")

    # FV = PV * (1 + Rate)^Years
    if present_value and annual_rate and years:
        rate = annual_rate / 100
        future_value = present_value * (1 + rate)**years
        
        st.metric(label="Future Value of Investment", value=f"${future_value:,.2f}")
    else:
        st.info("Enter all investment details.")

def render_break_even():
    st.markdown("Determine the selling price required to cover all transaction costs.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        buy_price = st.number_input("Buying Price per Share ($)", min_value=0.01, value=100.0, key="be_buy")
        quantity = st.number_input("Number of Shares", min_value=1, value=50, key="be_qty")
    with col2:
        brokerage_pct = st.number_input("Total Brokerage/Tax on Purchase (%)", min_value=0.0, value=0.1, key="be_brokerage")
        
    if buy_price and quantity:
        total_buy_cost = buy_price * quantity
        total_brokerage = total_buy_cost * (brokerage_pct / 100)
        total_investment = total_buy_cost + total_brokerage
        
        break_even_price = total_investment / quantity
        profit_required = break_even_price - buy_price
        profit_pct = (profit_required / buy_price) * 100

        st.metric(label="Break-Even Selling Price", value=f"${break_even_price:,.2f}")
        
        col_cost, col_profit = st.columns(2)
        with col_cost:
            st.metric(label="Total Investment Cost", value=f"${total_investment:,.2f}")
        with col_profit:
            st.metric(label="Required Gain to Break Even", value=f"{profit_pct:,.2f}%")
    else:
        st.info("Enter purchase details.")

def render_tax_brokerage():
    st.markdown("Calculate the net profit after deducting taxes and brokerage fees.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gross_profit = st.number_input("Gross Profit/Loss ($)", value=500.0)
    with col2:
        brokerage = st.number_input("Total Brokerage Paid ($)", min_value=0.0, value=10.0)
    with col3:
        tax_pct = st.slider("Capital Gains Tax Rate (%)", min_value=0.0, max_value=30.0, value=15.0, step=0.5)

    if gross_profit is not None and brokerage is not None:
        if gross_profit > 0:
            tax_amount = gross_profit * (tax_pct / 100)
            net_profit = gross_profit - brokerage - tax_amount
            st.metric(label="Tax Amount Deducted", value=f"${tax_amount:,.2f}")
            st.metric(label="Net Profit After Fees & Tax", value=f"${net_profit:,.2f}")
        elif gross_profit < 0:
            # If loss, usually no tax, but brokerage still applies
            net_loss = gross_profit - brokerage
            st.metric(label="Net Loss (Total)", value=f"${net_loss:,.2f}")
            st.info("Taxes are usually not applied to losses.")
        else:
            st.metric(label="Net Result", value=f"${-brokerage:,.2f}")
            st.info("Zero gross profit leads to a net loss equal to brokerage fees.")

    else:
        st.info("Enter profit and fee details.")

# Map selection to function
CALCULATOR_MAP = {
    "Profit / Loss Calculator": render_profit_loss,
    "Average Buy Price Calculator": render_average_buy_price,
    "SIP Calculator": render_sip,
    "CAGR Calculator": render_cagr,
    "Position Size Calculator": render_position_size,
    "Intrinsic Value Calculator (Simple DCF or Graham Formula)": render_intrinsic_value,
    "Dividend Yield Calculator": render_dividend_yield,
    "CAPM Expected Return Calculator": render_capm,
    "Stop-Loss / Target Calculator": render_sl_target,
    "Investment Growth (Future Value)": render_future_value,
    "Break-Even Calculator": render_break_even,
    "Tax & Brokerage Calculator": render_tax_brokerage
}

# --- Main Page Execution ---

st.title(f"🧮 {WEBSITE_NAME} Financial Calculators")
st.markdown("---")

# Dropdown Selection
selected_calculator = st.selectbox(
    "Select a Calculator Type:", 
    options=CALCULATOR_OPTIONS,
    index=0
)

st.header(selected_calculator)
st.markdown("---")

# Conditional Rendering
if selected_calculator in CALCULATOR_MAP:
    CALCULATOR_MAP[selected_calculator]()
else:
    st.error("Calculator not found. Please select from the dropdown.")

st.markdown("---")
#st.markdown("Disclaimer: These tools are for estimation and educational purposes only. Consult a financial professional before making investment decisions.")