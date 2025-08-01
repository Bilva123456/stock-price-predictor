from stock_predictor import StockPricePredictor

predictor = StockPricePredictor('AAPL')
predictor.fetch_data('2y')
predictor.prepare_data()
predictor.train_model()
results = predictor.evaluate_model()
predictor.predict_future_prices(5)
