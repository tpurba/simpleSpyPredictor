from sklearn.linear_model import LogisticRegression
import numpy as np
# importing yfinance to fetch stock data
import yfinance as yf 

data = yf.download("SPY", start="2020-01-01", end="2026-02-22")
print(data.tail())

data.columns = data.columns.get_level_values(0)

data['Tomorrow'] = data['Close'].shift(-1)
data['Target'] = (data['Tomorrow'] > data['Close']).astype(int)

features = ['Close', 'Volume']
data = data.dropna(subset=['Tomorrow'])
X = data[features]
y = data['Target']
model = LogisticRegression()
model.fit(X[:-1], y[:-1])  # ignore last row (no tomorrow data)
prediction = model.predict_proba(X.tail(1))
proba = model.predict_proba(X.tail(1))[0]

down_prob = proba[0]
up_prob = proba[1]

print(f"Chance it goes UP: {up_prob:.2%}")
print(f"Chance it goes DOWN: {down_prob:.2%}")







# # Training data
# X = np.array([
#     [100, 2000],
#     [105, 1800],
#     [110, 3000],
#     [120, 3500]
# ])

# y = np.array([0, 0, 1, 1])

# # Create model
# model = LogisticRegression()

# # Train it
# model.fit(X, y)

# # Test prediction
# prediction = model.predict([[120, 2500]])
# print("Prediction:", prediction)