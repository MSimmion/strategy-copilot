# Strategy Copilot

A natural-language backtesting tool built with Codex and GPT-5.6. Describe a 
trading strategy in plain English — no code required — and get a full 
backtest with equity curve, performance stats, and a buy-and-hold comparison.

## Features

- **Natural language strategy parsing** — supports moving average crossover 
  and RSI threshold strategies, with typo-tolerant, order-independent parsing
- **Real historical data** via yfinance, including international tickers 
  (e.g. 0700.HK, 7203.T)
- **Buy-and-hold benchmark** — every backtest is automatically compared 
  against a simple buy-and-hold baseline
- **Side-by-side strategy comparison** — run MA crossover and RSI on the 
  same ticker/date range at once
- **Parameter sweep** — test a range of fast/slow moving average windows 
  and rank them by return

## How I used Codex

I used Codex throughout as an implementation partner while driving the 
architecture and testing strategy myself.

**Where Codex accelerated the work:**
- Wrote the initial data pipeline, moving-average signal logic, and 
  portfolio simulation functions
- Implemented the RSI strategy (`compute_rsi`, `generate_rsi_signals`) 
  including correct crossing-detection logic that holds a position between 
  threshold crossings rather than reacting to each day's RSI value in isolation
- Rewrote the natural-language parser multiple times based on stress-test 
  findings — adding order-independent field extraction, fuzzy typo 
  correction (via `difflib`), and support for international exchange-suffix 
  tickers
- Built `run_comparison` and `sweep_ma_windows`, including the optimization 
  of fetching price data once and sharing it across multiple strategy runs
- Wrote unit tests alongside every feature, including mocked tests for 
  Yahoo Finance retry logic and comparison orchestration

**Where I drove key decisions:**
- Designed the strategy-agnostic architecture — separating data fetching, 
  signal generation, and portfolio simulation so new strategies could be 
  added without touching the core backtest engine
- Ran systematic stress-testing across dozens of natural-language phrasings 
  (reordered sentences, typos, plural forms, ambiguous phrasing) and fed 
  concrete failing examples back to Codex to fix
- Caught and specified fixes for real bugs Codex's first pass missed — 
  including an inverted RSI threshold case (oversold > overbought) that 
  silently produced a nonsensical backtest instead of erroring, and a 
  ticker-parsing bug that truncated international tickers like "0700.HK" 
  down to just "HK"
- Decided on the UI/UX structure (strategy toggle, structured inputs for 
  comparison mode vs. free-text for single strategies) to prevent ambiguity 
  between what a user selects and what they type

**Example of the iteration loop:** an early version of the parser only 
matched narrow sentence structures like "10/50 day moving average crossover 
on AAPL since 2022." Through deliberate stress-testing, I found it failed 
on reordered phrasing ("moving average crossover on AAPL using 10 and 50 
days"), plural forms, and common typos. I sent these specific failing 
examples to Codex, which rewrote the parser with fuzzy keyword matching and 
order-independent extraction — verified against a stress-test suite before 
integrating.

## Setup

```bash
git clone https://github.com/MSimmion/strategy-copilot.git
cd strategy-copilot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack

Python, Streamlit, yfinance, pandas, matplotlib

## Known limitations

- Very long historical date ranges may occasionally hit Yahoo Finance rate 
  limits (mitigated with an automatic retry)
- Currently supports two strategy types (MA crossover, RSI); architecture 
  is designed to make adding more straightforward