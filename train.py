import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler


# Load dataset (CSV with 'Close' price column)
data = pd.read_csv('data.csv')
prices = data['Close'].values.reshape(-1, 1)


scaler = MinMaxScaler()
scaled_prices = scaler.fit_transform(prices)


X, y = [], []
window_size = 60


for i in range(window_size, len(scaled_prices)):
X.append(scaled_prices[i-window_size:i, 0])
y.append(scaled_prices[i, 0])


X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))


model = Sequential([
LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
LSTM(50),
Dense(1)
])


model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X, y, epochs=10, batch_size=32)


model.save('crypto_lstm_model.h5')
print('Model training complete and saved.')