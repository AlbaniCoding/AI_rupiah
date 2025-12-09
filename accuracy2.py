import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Qt5Agg") #<---- Hanya kalo make linux, harus "pip install pyqt5" klo belum ada
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

print("Tahun: 2025")
month_sample = int(input("Bulan (1-12): "))
day_sample = int(input("Tanggal: "))

def into_days(month, day):
    m = month - 1
    result = day - 1
    while m != 0:
        if m == 1:
            result += 28
        elif m % 2 == 0:
            result += 31
        else:
            result += 30
        m -= 1
    return result

MODEL_PATH = "AIrupiah.h5"
TRAIN_PATH = "output.csv"
TEST_PATH  = "Data Historis USD_IDR_2025.csv"

INPUT_LEN = 30
FORECAST_HORIZON = 30

def load_and_clean(path):
    df = pd.read_csv(path)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Tanggal"])

    def parse_price(x):
        s = str(x).replace(".", "").replace(",", ".")
        try: return float(s)
        except: return np.nan

    df["Close"] = df["Terakhir"].apply(parse_price)
    return df.dropna(subset=["Close"]).reset_index(drop=True)

df_train = load_and_clean(TRAIN_PATH)
df_test  = load_and_clean(TEST_PATH)

#reformat dan masukin data
scaler = MinMaxScaler((0,1))
scaler.fit(df_train[["Close"]])

train_scaled = scaler.transform(df_train[["Close"]]).flatten()
test_scaled  = scaler.transform(df_test [["Close"]]).flatten()

def make_sequences(series):
    X, y = [], []
    for i in range(len(series)-INPUT_LEN-FORECAST_HORIZON+1):
        X.append(series[i:i+INPUT_LEN])
        y.append(series[i+INPUT_LEN:i+INPUT_LEN+FORECAST_HORIZON])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(train_scaled)
X_test,  y_test  = make_sequences(test_scaled)

X_test = X_test.reshape(-1,INPUT_LEN,1).astype(np.float32)

#Buat ngeload
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={
        "mse": tf.keras.losses.MeanSquaredError(),
        "mae": tf.keras.metrics.MeanAbsoluteError()
    }
)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
print("\nModel Loaded Successfully!\n")

pred_scaled = model.predict(X_test)

#fix dari gpt
def inv_scale(x):
    return scaler.inverse_transform(x.reshape(-1,1)).flatten()

pred_IDR  = np.array([inv_scale(p) for p in pred_scaled])
actual_IDR = np.array([inv_scale(a) for a in y_test])

#plot prediksi 2025
sample = into_days(month_sample, day_sample)

past_prices = inv_scale(X_test[sample].flatten())
pred_future = pred_IDR[sample]
real_future = actual_IDR[sample]

plt.figure(figsize=(12,5))
# plt.plot(range(INPUT_LEN), past_prices, label="Past 30 Days")
plt.plot(range(INPUT_LEN,INPUT_LEN+FORECAST_HORIZON), real_future, label="Actual", lw=2)
plt.plot(range(INPUT_LEN,INPUT_LEN+FORECAST_HORIZON), pred_future, label="Predicted", linestyle="dashed")

plt.title("LSTM Forecast — Next 30 Days")
plt.xlabel("Days"); plt.ylabel("IDR Price")
plt.grid(); plt.legend()
plt.show()

#perbandingan full
plt.figure(figsize=(14,5))
plt.plot(actual_IDR.flatten(), label="Actual")
plt.plot(pred_IDR.flatten(), label="Predicted", alpha=0.7)
plt.title("Full Test Set — Actual vs Predicted")
plt.ylabel("IDR"); plt.grid(); plt.legend()
plt.show()

#akurasi MAPE
true_values= actual_IDR.flatten()
predicted_values = pred_IDR.flatten()

def regression_accuracy(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    accuracy = 100 - mape
    return accuracy, mape


accuracy, mape = regression_accuracy(true_values, predicted_values)

print(f"MAPE: {mape:.2f}%")
print(f"Estimated Accuracy: {accuracy:.2f}%")
