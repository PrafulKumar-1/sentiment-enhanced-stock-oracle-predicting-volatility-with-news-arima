import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import yfinance as yf
# Download necessary NLTK data (only needs to be done once)
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

# 1. Data Acquisition (Synthetic Stock Data & News)
def generate_synthetic_data(start_date, end_date, initial_price=100, volatility=0.01):
    dates = pd.date_range(start_date, end_date)
    prices = [initial_price]
    for i in range(1, len(dates)):
        change = np.random.normal(0, volatility)
        prices.append(prices[-1] * (1 + change))
    return pd.DataFrame({'Date': dates, 'Close': prices}).set_index('Date')

def generate_synthetic_news(dates):
    news = []
    for date in dates:
        sentiment_score = np.random.uniform(-1, 1)  # Simulate sentiment score
        news.append({'Date': date, 'Headline': 'Generic news headline', 'Sentiment': sentiment_score})
    return pd.DataFrame(news).set_index('Date')

start_date = '2023-01-01'
end_date = '2023-12-31'
stock_data = generate_synthetic_data(start_date, end_date)
news_data = generate_synthetic_news(stock_data.index)

# 2. Sentiment Analysis
analyzer = SentimentIntensityAnalyzer()

def analyze_sentiment(news_df):
    # Use pre-generated sentiment scores from synthetic data.
    return news_df['Sentiment']

news_data['SentimentScore'] = analyze_sentiment(news_data)
daily_sentiment = news_data.groupby(news_data.index)['SentimentScore'].mean()

# 3. Data Preprocessing
stock_data['Volatility'] = stock_data['Close'].pct_change().rolling(window=5).std() * np.sqrt(252) # Annualized volatility
stock_data = stock_data.dropna()

# Merge stock data and sentiment data
combined_data = stock_data.join(daily_sentiment, how='left').fillna(0) # fill NaN with 0 for days without news

# Scale the data
scaler = MinMaxScaler()
combined_data[['Volatility', 'SentimentScore']] = scaler.fit_transform(combined_data[['Volatility', 'SentimentScore']])

# 4. ARIMA Modeling
# Check stationarity (Augmented Dickey-Fuller test)
def check_stationarity(series):
    result = adfuller(series)
    return result[1] < 0.05 # p-value < 0.05 indicates stationarity

# Differencing to make the time series stationary
def difference(data, interval=1):
    diff = list()
    for i in range(interval, len(data)):
        value = data['Volatility'][i] - data['Volatility'][i - interval]
        diff.append(value)
    return pd.Series(diff, index=data.index[interval:])

# Restore differenced values
def inverse_difference(last_value, value):
    return value + last_value

# Prepare data for ARIMA
train_data = combined_data[:-30]
test_data = combined_data[-30:]

# Differencing the training data
train_diff = difference(train_data)

# Fit ARIMA model
model = ARIMA(train_diff, order=(5, 0, 5)) # Example order.  Fine-tune this.
model_fit = model.fit()

# 5. Forecasting
predictions = []
history = [x for x in train_diff]
last_ob = train_data['Volatility'].iloc[-1]

for t in range(len(test_data)):
    output = model_fit.forecast(steps=1)[0]
    yhat = inverse_difference(last_ob, output)
    predictions.append(yhat)
    last_ob = test_data['Volatility'].iloc[t]
    history.append(output)

# 6. Evaluation
from sklearn.metrics import mean_squared_error
rmse = np.sqrt(mean_squared_error(test_data['Volatility'], predictions))
print(f'RMSE: {rmse}')

# 7. Visualization (Optional)
# import matplotlib.pyplot as plt
# plt.plot(test_data['Volatility'], label='Actual')
# plt.plot(predictions, label='Predicted')
# plt.legend()
# plt.show()

print("Volatility predictions completed.")