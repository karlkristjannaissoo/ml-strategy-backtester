# ML Strategy Backtester

A desktop tool that backtests classic trading strategies on historical
stock data, with and without an XGBoost filter.

![Screenshot](screenshot.png)

## What it does

- Downloads daily prices for any ticker from Yahoo Finance (2020–2024)
- Tests four strategies: buy and hold, MA crossover, momentum and RSI
- Trains an XGBoost model on a rolling 500-day window to predict
  whether the price goes up the next day
- Compares Sharpe ratio, max drawdown and equity curves

Signals are applied on the following day to avoid look-ahead bias.

## How to run

```
pip install -r requirements.txt
python main.py
```

## Limitations

- Transaction costs and slippage are not included
- Past results do not predict future returns

Built as a university course project.
