# lstm_multi_step.py
# Last 30 days -> next 30 days LSTM multi-step forecasting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

# -- CONFIG --
INPUT_LEN = 30
FORECAST_HORIZON = 30
EPOCHS = 40
BATCH_SIZE = 32

TRAIN_PATH = "output.csv"
TEST_PATH  = "Data Historis USD_IDR_2025.csv"

# -- HELPERS --
def load_and_clean(path):
    df = pd.read_csv(path)
    df['Tanggal'] = pd.to_datetime(df['Tanggal'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['Tanggal']).copy()
    df = df.sort_values('Tanggal').reset_index(drop=True)
    # parse "9.200,0" -> 9200.0
    def parse_price(x):
        if pd.isna(x): return np.nan
        s = str(x).strip().replace('.', '').replace(',', '.')
        try: return float(s)
        except: return np.nan
    df['Close'] = df['Terakhir'].apply(parse_price)
    # parse "0,16%" -> 0.16 (percent points)
    def parse_pct(x):
        if pd.isna(x): return np.nan
        s = str(x).strip().replace('%','').replace(',', '.')
        try: return float(s)
        except: return np.nan
    df['Perubahan_pct'] = df['Perubahan%'].apply(parse_pct)
    df = df.dropna(subset=['Close']).reset_index(drop=True)
    return df

def make_sequences(series, input_len=INPUT_LEN, horizon=FORECAST_HORIZON):
    X, y = [], []
    for i in range(len(series) - input_len - horizon + 1):
        X.append(series[i:i+input_len])
        y.append(series[i+input_len:i+input_len+horizon])
    return np.array(X), np.array(y)

# -- MAIN --
print("Loading datasets...")
df_train = load_and_clean(TRAIN_PATH)
df_test  = load_and_clean(TEST_PATH)
print("Train rows:", len(df_train), "Test rows:", len(df_test))
print("Train dates:", df_train['Tanggal'].min().date(), "->", df_train['Tanggal'].max().date())
print("Test dates:", df_test['Tanggal'].min().date(), "->", df_test['Tanggal'].max().date())

# scale on train only
scaler = MinMaxScaler(feature_range=(0,1))
scaler.fit(df_train[['Close']])

train_scaled = scaler.transform(df_train[['Close']]).flatten()
test_scaled  = scaler.transform(df_test[['Close']]).flatten()

X_train, y_train = make_sequences(train_scaled)
X_test,  y_test  = make_sequences(test_scaled)

X_train = X_train.reshape((-1, INPUT_LEN, 1)).astype(np.float32)
X_test  = X_test.reshape((-1, INPUT_LEN, 1)).astype(np.float32)
y_train = y_train.astype(np.float32)
y_test  = y_test.astype(np.float32)

print("Shapes => X_train:", X_train.shape, "y_train:", y_train.shape)
print("Shapes => X_test:", X_test.shape,  "y_test:",  y_test.shape)

# Build LSTM multi-step model
tf.keras.backend.clear_session()
model = tf.keras.Sequential([
    tf.keras.layers.Input((INPUT_LEN, 1)),
    tf.keras.layers.LSTM(128, return_sequences=False),
    tf.keras.layers.Dense(FORECAST_HORIZON)
])
model.compile(optimizer='adam', loss='mse', metrics=[tf.keras.metrics.MeanAbsoluteError()])
model.summary()

# Train
history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.05, verbose=2)

# Evaluate
eval_res = model.evaluate(X_test, y_test, verbose=2)
print("Test eval (mse, mae):", eval_res)

# Predict some examples and invert scaling
pred_scaled = model.predict(X_test[:5])
def inv_scale_sequence(seq_scaled):
    seq = np.array(seq_scaled).reshape(-1,1)
    inv = scaler.inverse_transform(seq).flatten().reshape(seq_scaled.shape)
    return inv

pred_prices = inv_scale_sequence(pred_scaled)
actual_prices = inv_scale_sequence(y_test[:5])

# MAE on full test in IDR units
pred_all_scaled = model.predict(X_test)
pred_all_prices = inv_scale_sequence(pred_all_scaled)
actual_all_prices = inv_scale_sequence(y_test)
mae_price = mean_absolute_error(actual_all_prices.flatten(), pred_all_prices.flatten())
print(f"Test MAE (price units): {mae_price:.4f} (IDR)")

# show a few examples
for i in range(min(5, len(pred_prices))):
    print(f"\nSample {i}:")
    last_input_price = scaler.inverse_transform(X_test[i][-1].reshape(1,1)).item()
    print(" last observed close (end of input window):", last_input_price)
    print(" predicted next 5 (IDR):", np.round(pred_prices[i][:5],2))
    print(" actual    next 5 (IDR):", np.round(actual_prices[i][:5],2))


# Optional: save the model
model.save("lstm_multi30x30.h5")
print("Model saved to lstm_multi30x30.h5")


# # --- choose one sample window to visualize ---
# sample_id = 0  # try 0–4 for different forecasts

# plt.figure(figsize=(12,5))

# # last INPUT_LEN prices used by the model
# past = scaler.inverse_transform(X_test[sample_id].reshape(-1,1)).flatten()

# # future prediction vs real values
# pred_future = pred_all_prices[sample_id]
# real_future = actual_all_prices[sample_id]

# # plot
# plt.plot(range(INPUT_LEN), past, label="Historical Input")
# plt.plot(range(INPUT_LEN, INPUT_LEN+FORECAST_HORIZON), real_future, label="Actual Future", linewidth=2)
# plt.plot(range(INPUT_LEN, INPUT_LEN+FORECAST_HORIZON), pred_future, label="Predicted Future", linestyle="dashed")

# plt.title(f"LSTM Forecast Example – Next {FORECAST_HORIZON} Days")
# plt.xlabel("Timesteps (Days)")
# plt.ylabel("IDR Closing Price")
# plt.legend()
# plt.grid(True)
# plt.show()

