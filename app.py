import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from strategy_parser import parse_strategy
from backtester import run_backtest, run_comparison, sweep_ma_windows
st.set_page_config(page_title="Strategy Copilot", layout="centered")

st.markdown("""
<style>
    .stApp {
        background-color: #1E1E1E;
        color: #E8E6E1;
    }
    h1 {
        color: #FFFFFF;
        font-weight: 700;
    }
    p, .stMarkdown, .stCaption {
        color: #B8B5AD !important;
    }
    .stTextInput > div > div > input {
        background-color: #2A2A2A;
        color: #E8E6E1;
        border: 1px solid #3D3D3D;
        border-radius: 8px;
    }
    .stButton > button {
        background-color: #CC785C;
        color: #ffffff;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
    }
    .stButton > button:hover {
        background-color: #B56A50;
    }
    [data-testid="stMetricValue"] {
        color: #E8E6E1;
    }
    [data-testid="stMetricLabel"] {
        color: #8A8780;
    }
</style>
""", unsafe_allow_html=True)

st.title("Strategy Copilot")
st.write("Describe a moving-average crossover or RSI strategy in plain English, and get a backtest.")

strategy_choice = st.radio(
    "Strategy type",
    ["Moving Average Crossover", "RSI Threshold", "Compare Both"],
    horizontal=True,
)

# ---------------------------------------------------------------------------
# COMPARE BOTH MODE
# ---------------------------------------------------------------------------
if strategy_choice == "Compare Both":
    col1, col2, col3 = st.columns(3)
    with col1:
        ticker = st.text_input("Ticker", value="AAPL")
    with col2:
        start_date = st.text_input("Start date (YYYY-MM-DD)", value="2022-01-01")
    with col3:
        initial_capital = st.number_input("Initial capital", value=10000.0, step=1000.0)

    st.caption("MA Crossover settings")
    ma_col1, ma_col2 = st.columns(2)
    with ma_col1:
        fast_window = st.number_input("Fast window", value=10, min_value=1)
    with ma_col2:
        slow_window = st.number_input("Slow window", value=50, min_value=1)

    st.caption("RSI settings")
    rsi_col1, rsi_col2, rsi_col3 = st.columns(3)
    with rsi_col1:
        rsi_period = st.number_input("RSI period", value=14, min_value=1)
    with rsi_col2:
        oversold = st.number_input("Oversold threshold", value=30, min_value=0, max_value=100)
    with rsi_col3:
        overbought = st.number_input("Overbought threshold", value=70, min_value=0, max_value=100)

    if st.button("Run Comparison"):
        try:
            if fast_window == slow_window:
                st.error("Fast and slow windows must be different.")
                st.stop()
            if oversold >= overbought:
                st.error("Oversold threshold must be less than overbought threshold.")
                st.stop()

            with st.spinner("Running both strategies..."):
                comparison = run_comparison(
                    ticker=ticker,
                    start_date=start_date,
                    initial_capital=initial_capital,
                    ma_config={"fast_window": fast_window, "slow_window": slow_window},
                    rsi_config={
                        "rsi_period": rsi_period,
                        "oversold_threshold": oversold,
                        "overbought_threshold": overbought,
                    },
                )

            ma_stats = comparison['ma_result']['stats']
            rsi_stats = comparison['rsi_result']['stats']
            dates = pd.to_datetime(comparison['ma_result']['dates'])

            buy_hold_final = comparison['buy_and_hold_curve'][-1]
            buy_hold_return_pct = round((buy_hold_final / initial_capital - 1) * 100, 2)

            st.markdown("### Results")

            ma_color = "#3B9B5C" if ma_stats['total_return_pct'] >= 0 else "#C0392B"
            rsi_color = "#3B9B5C" if rsi_stats['total_return_pct'] >= 0 else "#C0392B"
            bh_color = "#3B9B5C" if buy_hold_return_pct >= 0 else "#C0392B"

            results_col1, results_col2, results_col3 = st.columns(3)
            with results_col1:
                st.markdown(f"**MA Crossover**<br><span style='font-size:2rem;color:{ma_color}'>{ma_stats['total_return_pct']}%</span><br>${ma_stats['final_equity']:,.2f}", unsafe_allow_html=True)
            with results_col2:
                st.markdown(f"**RSI Threshold**<br><span style='font-size:2rem;color:{rsi_color}'>{rsi_stats['total_return_pct']}%</span><br>${rsi_stats['final_equity']:,.2f}", unsafe_allow_html=True)
            with results_col3:
                st.markdown(f"**Buy & Hold**<br><span style='font-size:2rem;color:{bh_color}'>{buy_hold_return_pct}%</span><br>${buy_hold_final:,.2f}", unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(10, 4))
            fig.patch.set_facecolor('#1E1E1E')
            ax.set_facecolor('#2A2A2A')
            ax.plot(dates, comparison['ma_result']['equity_curve'], color='#3B9B5C', linewidth=1.5, label='MA Crossover')
            ax.plot(dates, comparison['rsi_result']['equity_curve'], color='#5B8DEF', linewidth=1.5, label='RSI Threshold')
            ax.plot(dates, comparison['buy_and_hold_curve'], color='#8A8780', linewidth=1.2, linestyle='--', label='Buy & Hold')
            ax.tick_params(colors='#B8B5AD')
            ax.set_title(f"Strategy Comparison - {ticker}", color='#E8E6E1')
            ax.set_xlabel("Date", color='#B8B5AD')
            ax.set_ylabel("Portfolio Value ($)", color='#B8B5AD')
            ax.legend(facecolor='#2A2A2A', edgecolor='#3D3D3D', labelcolor='#E8E6E1')
            for spine in ax.spines.values():
                spine.set_color('#3D3D3D')
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            fig.autofmt_xdate()
            st.pyplot(fig)

        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

    st.markdown("### Find Best MA Window Combination")
    with st.expander("🔍 Run parameter sweep"):
        st.caption("Tests a range of fast/slow window pairs and ranks them by return.")
        sweep_col1, sweep_col2 = st.columns(2)
        with sweep_col1:
            fast_range = st.text_input("Fast windows (comma-separated)", value="5,10,15,20")
        with sweep_col2:
            slow_range = st.text_input("Slow windows (comma-separated)", value="30,50,75,100")

        if st.button("Run Parameter Sweep"):
            try:
                fast_list = [int(x.strip()) for x in fast_range.split(",")]
                slow_list = [int(x.strip()) for x in slow_range.split(",")]

                with st.spinner("Testing window combinations..."):
                    sweep_results = sweep_ma_windows(
                        ticker=ticker,
                        start_date=start_date,
                        initial_capital=initial_capital,
                        fast_windows=fast_list,
                        slow_windows=slow_list,
                    )

                st.write(f"Top {min(10, len(sweep_results))} combinations by return:")
                st.dataframe(pd.DataFrame(sweep_results).head(10), use_container_width=True)

            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Something went wrong: {e}")

# ---------------------------------------------------------------------------
# SINGLE STRATEGY MODE (sentence input)
# ---------------------------------------------------------------------------
else:
    if strategy_choice == "Moving Average Crossover":
        example = "10/50 day moving average crossover on AAPL since 2022"
        hint = "Try: '10/50 day moving average crossover on AAPL since 2022' or '20 and 100 day MA on TSLA from 2020-01-01 with initial capital $25,000'"
    else:
        example = "RSI strategy on AAPL since 2022 with oversold 30 and overbought 70"
        hint = "Try: 'RSI strategy on AAPL since 2022 with oversold 30 and overbought 70' or '14-day RSI on TSLA from 2020-01-01, buy below 30 sell above 70'"

    st.caption(hint)
    text = st.text_input("Strategy description", value=example)

    if st.button("Run Backtest"):
        try:
            config = parse_strategy(text)
            strategy_type = config.get('strategy_type', 'ma_crossover')

            if strategy_choice == "RSI Threshold" and strategy_type != 'rsi':
                st.error("This doesn't look like an RSI strategy description. " + hint)
                st.stop()
            if strategy_choice == "Moving Average Crossover" and strategy_type == 'rsi':
                st.error("This looks like an RSI description, but Moving Average Crossover is selected.")
                st.stop()

            if strategy_type == 'rsi':
                st.info(
                    f"**{config['ticker']}** · RSI({config['rsi_period']}) strategy · "
                    f"Buy below {config['oversold_threshold']}, sell above {config['overbought_threshold']} · "
                    f"Since {config['start_date']} · ${config['initial_capital']:,.0f} starting capital"
                )
            else:
                st.info(
                    f"**{config['ticker']}** · {config['fast_window']}/{config['slow_window']}-day MA crossover · "
                    f"Since {config['start_date']} · ${config['initial_capital']:,.0f} starting capital"
                )

            with st.spinner("Running backtest..."):
                result = run_backtest(config)

            stats = result['stats']
            return_color = "#3B9B5C" if stats['total_return_pct'] >= 0 else "#C0392B"
            drawdown_color = "#C0392B"

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"**Total Return**<br><span style='font-size:2rem;color:{return_color}'>{stats['total_return_pct']}%</span>", unsafe_allow_html=True)
            with col2:
                st.markdown(f"**Max Drawdown**<br><span style='font-size:2rem;color:{drawdown_color}'>{stats['max_drawdown_pct']}%</span>", unsafe_allow_html=True)
            with col3:
                st.markdown(f"**Final Equity**<br><span style='font-size:2rem;color:#E8E6E1'>${stats['final_equity']:,.2f}</span>", unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(10, 4))
            fig.patch.set_facecolor('#1E1E1E')
            ax.set_facecolor('#2A2A2A')

            dates = pd.to_datetime(result['dates'])
            strategy_color = '#3B9B5C' if stats['total_return_pct'] >= 0 else '#C0392B'

            ax.plot(dates, result['equity_curve'], color=strategy_color, linewidth=1.5, label='Strategy')
            ax.plot(dates, result['buy_and_hold_curve'], color='#8A8780', linewidth=1.2, linestyle='--', label='Buy & Hold')

            ax.tick_params(colors='#B8B5AD')
            ax.set_title(f"Equity Curve - {config['ticker']}", color='#E8E6E1')
            ax.set_xlabel("Date", color='#B8B5AD')
            ax.set_ylabel("Portfolio Value ($)", color='#B8B5AD')
            ax.legend(facecolor='#2A2A2A', edgecolor='#3D3D3D', labelcolor='#E8E6E1')
            for spine in ax.spines.values():
                spine.set_color('#3D3D3D')
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            fig.autofmt_xdate()
            st.pyplot(fig)

            buy_hold_final = result['buy_and_hold_curve'][-1]
            buy_hold_return_pct = round((buy_hold_final / config.get('initial_capital', 10000.0) - 1) * 100, 2)
            outperformance = round(stats['total_return_pct'] - buy_hold_return_pct, 2)
            comparison_color = "#3B9B5C" if outperformance > 0 else "#C0392B"

            st.markdown(
                f"<p style='font-size:1.1rem;color:{comparison_color}'>"
                f"Buy & Hold return: {buy_hold_return_pct}% · "
                f"Strategy {'outperformed' if outperformance > 0 else 'underperformed'} by {abs(outperformance)} percentage points"
                f"</p>",
                unsafe_allow_html=True
            )

        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")