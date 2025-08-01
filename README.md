# Stock Price Predictor

A machine learning model that predicts stock prices based on historical data using linear regression and technical indicators.

## Features

- Fetches real-time stock data using Yahoo Finance API
- Creates technical indicators (SMA, volatility, price changes)
- Uses Linear Regression for price prediction
- Provides comprehensive model evaluation with visualizations
- Predicts future stock prices
- Saves trained models for reuse

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from stock_predictor import StockPricePredictor

# Initialize predictor for Apple stock
predictor = StockPricePredictor('AAPL')

# Fetch data, train, and evaluate
predictor.fetch_data('2y')
predictor.prepare_data()
predictor.train_model()
results = predictor.evaluate_model()

# Make future predictions
future_prices = predictor.predict_next_price(5)
```

### Running the Complete Example

```bash
python stock_predictor.py
```

## Model Features

The model uses the following features for prediction:
- **Price Data**: Open, High, Low, Volume
- **Technical Indicators**: 5, 10, 20-day Simple Moving Averages
- **Market Dynamics**: Price changes, Volume changes, Volatility
- **Price Patterns**: High-Low spread, Previous day values

## Output Files

- `{SYMBOL}_stock_prediction_results.png` - Visualization of results
- `{SYMBOL}_stock_predictor_model.pkl` - Saved model file

## Model Performance

The model provides:
- **R² Score**: Measure of prediction accuracy
- **Mean Squared Error (MSE)**: Average squared prediction error
- **Mean Absolute Error (MAE)**: Average absolute prediction error

## Supported Stock Symbols

Any valid stock symbol from Yahoo Finance, including:
- US Stocks: AAPL, GOOGL, MSFT, TSLA, etc.
- International: Add appropriate suffix (e.g., RELIANCE.NS for NSE)

## Customization

You can modify the model by:
- Changing the stock symbol
- Adjusting the time period for data fetching
- Adding new technical indicators
- Using different regression algorithms

