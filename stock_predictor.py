#!/usr/bin/env python3
"""
Stock Price Predictor
A machine learning model that predicts stock prices using historical data and linear regression.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

class StockPricePredictor:
    """A class to predict stock prices using machine learning."""
    
    def __init__(self, symbol='AAPL'):
        """Initialize the Stock Price Predictor."""
        self.symbol = symbol
        self.data = None
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        
    def fetch_data(self, period='2y'):
        """Fetch historical stock data using yfinance."""
        print(f"📈 Fetching data for {self.symbol}...")
        
        try:
            stock = yf.Ticker(self.symbol)
            self.data = stock.history(period=period)
            
            if self.data.empty:
                raise ValueError(f"No data found for symbol {self.symbol}")
                
            print(f"✅ Successfully fetched {len(self.data)} days of data")
            print(f"📅 Date range: {self.data.index[0].strftime('%Y-%m-%d')} to {self.data.index[-1].strftime('%Y-%m-%d')}")
            return True
            
        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            return False
    
    def create_features(self):
        """Create features for the prediction model."""
        if self.data is None:
            raise ValueError("No data available. Please fetch data first.")
        
        print("🔧 Creating features...")
        df = self.data.copy()
        
        # Technical indicators
        df['SMA_5'] = df['Close'].rolling(window=5).mean()
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        
        # Price changes
        df['Price_Change'] = df['Close'].pct_change()
        df['Volume_Change'] = df['Volume'].pct_change()
        
        # Volatility (rolling standard deviation)
        df['Volatility'] = df['Close'].rolling(window=10).std()
        
        # High-Low spread
        df['HL_Spread'] = (df['High'] - df['Low']) / df['Close']
        
        # Previous day values
        df['Prev_Close'] = df['Close'].shift(1)
        df['Prev_Volume'] = df['Volume'].shift(1)
        
        # Target variable (next day's closing price)
        df['Next_Close'] = df['Close'].shift(-1)
        
        # Drop rows with NaN values
        df = df.dropna()
        
        # Select features
        feature_columns = [
            'Open', 'High', 'Low', 'Volume', 
            'SMA_5', 'SMA_10', 'SMA_20',
            'Price_Change', 'Volume_Change', 'Volatility',
            'HL_Spread', 'Prev_Close', 'Prev_Volume'
        ]
        
        X = df[feature_columns]
        y = df['Next_Close']
        
        print(f"✅ Created {len(feature_columns)} features with {len(X)} samples")
        return X, y
    
    def prepare_data(self, test_size=0.2):
        """Prepare data for training and testing."""
        print("📊 Preparing data...")
        X, y = self.create_features()
        
        # Split the data (time series, so no shuffle)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"📈 Training set: {len(self.X_train)} samples")
        print(f"📉 Testing set: {len(self.X_test)} samples")
    
    def train_model(self):
        """Train the linear regression model."""
        if self.X_train_scaled is None:
            raise ValueError("Data not prepared. Please run prepare_data() first.")
        
        print("🤖 Training the model...")
        self.model.fit(self.X_train_scaled, self.y_train)
        print("✅ Model training completed!")
    
    def evaluate_model(self):
        """Evaluate the model performance."""
        print("📊 Evaluating model performance...")
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train_scaled)
        y_test_pred = self.model.predict(self.X_test_scaled)
        
        # Calculate metrics
        train_mse = mean_squared_error(self.y_train, y_train_pred)
        test_mse = mean_squared_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        
        print("\n" + "="*50)
        print("📈 MODEL PERFORMANCE METRICS")
        print("="*50)
        print(f"Training MSE: {train_mse:.4f}")
        print(f"Testing MSE:  {test_mse:.4f}")
        print(f"Training R²:  {train_r2:.4f}")
        print(f"Testing R²:   {test_r2:.4f}")
        print(f"Training MAE: {train_mae:.4f}")
        print(f"Testing MAE:  {test_mae:.4f}")
        print("="*50)
        
        return {
            'train_mse': train_mse, 'test_mse': test_mse,
            'train_r2': train_r2, 'test_r2': test_r2,
            'train_mae': train_mae, 'test_mae': test_mae,
            'y_test_pred': y_test_pred
        }
    
    def plot_results(self, results):
        """Plot the prediction results."""
        print("📊 Creating visualizations...")
        
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{self.symbol} Stock Price Prediction Results', fontsize=16, fontweight='bold')
        
        # Plot 1: Actual vs Predicted
        axes[0, 0].scatter(self.y_test, results['y_test_pred'], alpha=0.6, color='blue')
        axes[0, 0].plot([self.y_test.min(), self.y_test.max()], 
                       [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Price ($)')
        axes[0, 0].set_ylabel('Predicted Price ($)')
        axes[0, 0].set_title('Actual vs Predicted Prices')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add R² score to the plot
        r2 = r2_score(self.y_test, results['y_test_pred'])
        axes[0, 0].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[0, 0].transAxes,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Plot 2: Time series comparison
        test_dates = self.X_test.index
        axes[0, 1].plot(test_dates, self.y_test.values, label='Actual', linewidth=2, color='green')
        axes[0, 1].plot(test_dates, results['y_test_pred'], label='Predicted', linewidth=2, color='red')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Stock Price ($)')
        axes[0, 1].set_title('Price Prediction Over Time')
        axes[0, 1].legend()
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Residuals
        residuals = self.y_test - results['y_test_pred']
        axes[1, 0].scatter(results['y_test_pred'], residuals, alpha=0.6, color='purple')
        axes[1, 0].axhline(y=0, color='r', linestyle='--')
        axes[1, 0].set_xlabel('Predicted Price ($)')
        axes[1, 0].set_ylabel('Residuals ($)')
        axes[1, 0].set_title('Residual Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Feature importance
        feature_names = self.X_train.columns
        importance = abs(self.model.coef_)
        sorted_idx = np.argsort(importance)[-10:]  # Top 10 features
        
        axes[1, 1].barh(range(len(sorted_idx)), importance[sorted_idx], color='orange')
        axes[1, 1].set_yticks(range(len(sorted_idx)))
        axes[1, 1].set_yticklabels([feature_names[i] for i in sorted_idx])
        axes[1, 1].set_xlabel('Feature Importance (|Coefficient|)')
        axes[1, 1].set_title('Top 10 Most Important Features')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the plot
        filename = f'{self.symbol}_stock_prediction_results.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📊 Visualization saved as: {filename}")
        plt.show()
    
    def predict_future_prices(self, days_ahead=5):
        """Predict stock prices for the next few days."""
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        print(f"\n🔮 FUTURE PRICE PREDICTIONS ({days_ahead} days)")
        print("="*50)
        
        # Get the latest data point
        latest_features = self.X_test.iloc[-1:].copy()
        
        predictions = []
        current_price = self.data['Close'].iloc[-1]
        
        for day in range(days_ahead):
            # Scale the features
            latest_scaled = self.scaler.transform(latest_features)
            
            # Make prediction
            pred_price = self.model.predict(latest_scaled)[0]
            predictions.append(pred_price)
            
            change = ((pred_price - current_price) / current_price) * 100
            print(f"Day +{day+1}: ${pred_price:.2f} ({change:+.2f}%)")
            
            current_price = pred_price
        
        print("="*50)
        return predictions

def main():
    """Main function to run the stock price predictor."""
    print("🚀 STOCK PRICE PREDICTOR")
    print("="*50)
    
    # You can change the stock symbol here
    symbol = input("Enter stock symbol (default: AAPL): ").upper() or 'AAPL'
    
    # Initialize predictor
    predictor = StockPricePredictor(symbol)
    
    # Fetch data
    if predictor.fetch_data('2y'):
        print(f"\n📊 Data Overview:")
        print(f"Shape: {predictor.data.shape}")
        print(f"Latest price: ${predictor.data['Close'].iloc[-1]:.2f}")
        
        # Prepare data
        predictor.prepare_data()
        
        # Train model
        predictor.train_model()
        
        # Evaluate model
        results = predictor.evaluate_model()
        
        # Plot results
        predictor.plot_results(results)
        
        # Make future predictions
        predictor.predict_future_prices(5)
        
        print("\n✅ Analysis complete! Check the generated plot file.")
        
    else:
        print("❌ Failed to fetch data. Please check the stock symbol and try again.")

if __name__ == "__main__":
    main()
