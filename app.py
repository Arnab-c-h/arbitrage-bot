import streamlit as st
import pandas as pd
from datetime import datetime
import gc
import sys
import os

# Add current path to sys.path so engine imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from engine.runner import AgentRunner, RunConfig, SurvivalCriteria

st.set_page_config(
    page_title="Zenom Arbitrage Tester",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Zenom Arbitrage Model Tester")
st.markdown("""
Welcome to the Zenom Loop simulator. This panel allows you to run millions of simulated 
pairs-trading (statistical arbitrage) strategies across multiple timeframes. 
**Adjust the parameters in the sidebar** and click run to discover surviving strategies.
""")

# --- Sidebar Inputs ---
st.sidebar.header("Backtest Variables")
st.sidebar.markdown("Configure the constraints and data window.")

iterations = st.sidebar.number_input("Random Iterations", min_value=10, max_value=10000, value=100, step=50, help="Number of random parameter combinations to test.")
capital = st.sidebar.number_input("Initial Capital (INR)", min_value=100_000, max_value=500_000_000, value=2_500_000, step=100_000)

col1, col2 = st.sidebar.columns(2)
start_date_input = col1.date_input("Start Date", value=datetime(2023, 1, 1).date())
end_date_input = col2.date_input("End Date", value=datetime(2024, 12, 31).date())

st.sidebar.markdown("---")
st.sidebar.header("Survival Criteria")
min_sharpe = st.sidebar.slider("Minimum Sharpe Ratio", 0.0, 5.0, 1.5, 0.1, help="Risk-adjusted return threshold required to survive.")
min_trades = st.sidebar.number_input("Minimum Trades", min_value=1, max_value=100, value=10, help="Statistical significance threshold.")

st.sidebar.markdown("---")
st.sidebar.header("Execution Assumptions")
st.sidebar.markdown("**Deductions Per Trade**")
slippage_bps = st.sidebar.number_input("Slippage (Bps)", min_value=0.0, max_value=50.0, value=5.0, step=0.5, help="Slippage in basis points (1 bps = 0.01%). Example: 5.0 bps = 0.05% deduction per leg executed.")
slippage_pct = slippage_bps / 10000.0

# Explanation of metrics and deductions for bankers
with st.expander("ℹ️ Understanding Metrics & Deductions (Read before running)"):
    st.markdown(f"""
    **How PnL is Calculated:**
    All Net PnL figures are **strictly after deductions**. The following fees/slippage are subtracted from the gross profit on *every single execution*:
    
    1. **Slippage**: {slippage_bps} bps ({slippage_pct*100:.3f}%) on both Entry and Exit. 
       - *Note: For highly liquid pairs like NIFTY/BANKNIFTY, 5 bps is standard retail. High-frequency colocation might achieve 1 bps.*
    2. **Brokerage & Regulatory Fees (Zerodha Futures Model)**: 
       - Exchange Transaction Charge: 0.0019%
       - STT (Securities Transaction Tax): 0.0125% on sell side only
       - SEBI Charges: 10 per crore
       - Stamp Duty: 0.002% on buy side only
       - Brokerage: ₹20 per executed order flat
       - GST: 18% applied to (Brokerage + Transaction Charge + SEBI)
    
    Strategies that cannot overcome these real-world frictions are immediately killed and discarded.
    """)

if st.sidebar.button("🚀 Run Backtest Engine", use_container_width=True, type="primary"):
    start_dt = datetime.combine(start_date_input, datetime.min.time())
    end_dt = datetime.combine(end_date_input, datetime.min.time())
    
    if start_dt >= end_dt:
        st.error("Start Date must be before End Date.")
        st.stop()
        
    st.info(f"Booting up Zenom Loop... pre-loading market data for {iterations} iterations.")
    
    # Progress UI
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Configure survival and run
    survival = SurvivalCriteria(
        min_net_pnl=0.0,  # Must be strictly profitable after fees
        min_sharpe=min_sharpe,
        min_trades=min_trades,
    )

    config = RunConfig(
        n_iterations=iterations,
        start_date=start_dt,
        end_date=end_dt,
        initial_capital=capital,
        slippage_pct=slippage_pct,
        seed=42,
        survival=survival,
    )
    
    try:
        runner = AgentRunner(config)
        
        # We need to hack the stdout to capture print progress or just let it run.
        # For simplicity in Streamlit, we will just run it. (It might take a few seconds/minutes)
        with st.spinner("Crunching pairs across timeframes... (Check terminal for detailed logs if running locally)"):
            survivors = runner.run()
        
        stats = runner.stats
        
        # Display Results
        st.success("✅ Backtest completed successfully!")
        
        # Top-level metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Iterations", f"{stats['total_iterations']:,}")
        col2.metric("Survivors", f"{stats['survived']:,}", f"{(stats['survived']/stats['total_iterations'])*100:.1f}%")
        col3.metric("Killed / Failed", f"{stats['killed']:,}")
        col4.metric("Errors / Skipped", f"{stats['errors'] + stats['skipped_no_data'] + stats['skipped_no_trades']:,}")
        
        st.markdown("---")
        
        if len(survivors) > 0:
            st.subheader(f"🏆 Top Surviving Strategies (Best Sharpe)")
            
            # Format survivors for a nice Pandas dataframe
            table_data = []
            for s in sorted(survivors, key=lambda x: x["metrics"]["sharpe_ratio"], reverse=True):
                cfg = s['config']
                m = s['metrics']
                table_data.append({
                    "Pair": f"{cfg['symbol_a']} / {cfg['symbol_b']}",
                    "Timeframe": cfg['timeframe'],
                    "Lookback": cfg['lookback'],
                    "Entry Z": cfg['entry_z'],
                    "Exit Z": cfg['exit_z'],
                    "Stop Z": cfg['stop_z'],
                    "Net PnL (₹)": round(m['net_pnl'], 2),
                    "Sharpe Ratio": round(m['sharpe_ratio'], 2),
                    "Win Rate": f"{m['win_rate']*100:.1f}%",
                    "Max DD %": f"{(m['max_drawdown']/capital)*100 if capital else 0:.2f}%",
                    "Trades": m['total_trades'],
                    "Total Fees/Slippage (₹)": round(m['total_fees'], 2)
                })
            
            df = pd.DataFrame(table_data)
            
            # Show interactive dataframe
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Net PnL (₹)": st.column_config.NumberColumn(format="₹ %.2f"),
                    "Total Fees/Slippage (₹)": st.column_config.NumberColumn(format="₹ %.2f", help="Total real-world deductions substracted from gross PnL"),
                }
            )
            
        else:
            st.warning("No strategies survived the strict criteria. Try relaxing the Sharpe Ratio or Slippage threshold.")
            
    except Exception as e:
        st.error(f"An error occurred during execution: {e}")
