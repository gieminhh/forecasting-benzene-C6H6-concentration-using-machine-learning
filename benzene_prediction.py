import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" # tắt ONEDNN để tránh lỗi

import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# =============================================================================
# Cố định seed để kết quả ổn định hơn
# =============================================================================
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


print("=" * 60)
print("DỰ ĐOÁN NỒNG ĐỘ KHÍ BENZENE VỚI 3 MÔ HÌNH")
print("=" * 60)


# =============================================================================
# Bước 1: Đọc và tiền xử lý dữ liệu
# =============================================================================
print("\n[1] Đọc và tiền xử lý dữ liệu theo hướng time-series...")

df = pd.read_csv("AirQuality.csv", sep=";", decimal=",")

# Xóa các cột rỗng thường xuất hiện ở cuối file
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# Xóa các hàng hoàn toàn trống
df = df.dropna(how="all")

# Chuẩn hóa tên cột
df.columns = df.columns.str.strip()

# Tạo cột Datetime từ Date và Time
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H.%M.%S",
    errors="coerce"
)

# Loại bỏ dòng lỗi thời gian, sắp xếp theo thời gian
df = df.dropna(subset=["Datetime"])
df = df.sort_values("Datetime").reset_index(drop=True)

# Thay giá trị lỗi -200 bằng NaN
df = df.replace(-200, np.nan)

# Xóa các dòng thiếu biến mục tiêu
df = df.dropna(subset=["C6H6(GT)"]).reset_index(drop=True)

features = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)", # gây rò rỉ dữ liệu nếu dùng để dự đoán NMHC(GT), nhưng vẫn giữ vì có thể giúp dự đoán C6H6(GT)
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH"
]

target = "C6H6(GT)"

# Chia train/test theo thứ tự thời gian, không shuffle
split_idx = int(len(df) * 0.8)

train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

# Xử lý missing value: chỉ dùng thống kê từ tập train
train_mean = train_df[features].mean()

train_df[features] = train_df[features].fillna(train_mean)
test_df[features] = test_df[features].fillna(train_mean)

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print(f"Tổng số mẫu sau xử lý: {len(df)}")
print(f"Số mẫu train: {len(X_train)}")
print(f"Số mẫu test: {len(X_test)}")
print(f"Các đặc trưng sử dụng: {features}")
print(f"Biến mục tiêu: {target}")


# =============================================================================
# Chuẩn hóa dữ liệu
# =============================================================================

# Chuẩn hóa X cho cả Linear Regression, Random Forest và LSTM
# Chỉ fit scaler trên tập train để tránh data leakage
x_scaler = StandardScaler()

X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled = x_scaler.transform(X_test)

# Chuẩn hóa y cho riêng LSTM
# Chỉ fit y_scaler trên y_train
y_scaler = MinMaxScaler()

y_train_scaled = y_scaler.fit_transform(
    y_train.values.reshape(-1, 1)
).flatten()


# =============================================================================
# Hàm đánh giá mô hình
# =============================================================================
def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- Đánh giá {model_name} ---")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"R²  : {r2:.4f}")

    return mse, rmse, mae, r2


# =============================================================================
# Bước 2: Linear Regression
# =============================================================================
print("\n[2] Xây dựng mô hình Linear Regression...")

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)
lr_metrics = evaluate_model(y_test, y_pred_lr, "Linear Regression")


# =============================================================================
# Bước 3: Random Forest Regressor
# =============================================================================
print("\n[3] Xây dựng mô hình Random Forest Regressor...")

rf_model = RandomForestRegressor(
    n_estimators=100, # số cây trong forest
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

y_pred_rf = rf_model.predict(X_test_scaled)
rf_metrics = evaluate_model(y_test, y_pred_rf, "Random Forest")


# =============================================================================
# Bước 4: LSTM
# =============================================================================
print("\n[4] Xây dựng mô hình LSTM...")

def create_lstm_windows(X_data, y_data, time_steps=24):
    """
    Tạo dữ liệu dạng cửa sổ cho LSTM.
    Dùng time_steps thời điểm liên tiếp để dự đoán giá trị ở thời điểm kế tiếp.

    Ví dụ:
    X[t], X[t+1], ..., X[t+23] -> y[t+24]
    """
    X_windows = []
    y_windows = []

    for i in range(len(X_data) - time_steps):
        X_windows.append(X_data[i:i + time_steps, :]) # lấy 24h ở quá khứ
        y_windows.append(y_data[i + time_steps]) # đoán 1h ở tương lai

    return np.array(X_windows), np.array(y_windows)


time_steps = 24

X_train_lstm, y_train_lstm = create_lstm_windows(
    X_train_scaled,
    y_train_scaled,
    time_steps=time_steps
)

X_test_lstm, y_test_lstm = create_lstm_windows(
    X_test_scaled,
    y_test.values,
    time_steps=time_steps
)

print(f"Kích thước X_train_lstm: {X_train_lstm.shape}")
print(f"Kích thước X_test_lstm : {X_test_lstm.shape}")

lstm_model = Sequential([
    LSTM(
        64,
        return_sequences=True, # trả về toàn bộ sequence
        input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])
    ),
    Dropout(0.2),

    LSTM(32, return_sequences=False),
    Dropout(0.2),

    Dense(16, activation="relu"),
    Dense(1)
])

lstm_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mean_squared_error"
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

history = lstm_model.fit(
    X_train_lstm,
    y_train_lstm,
    batch_size=32,
    epochs=100,
    validation_split=0.1,
    shuffle=False,
    callbacks=[early_stop],
    verbose=1
)

# Dự đoán LSTM ở dạng đã scale
y_pred_lstm_scaled = lstm_model.predict(X_test_lstm)

# Đưa kết quả dự đoán về thang đo ban đầu
y_pred_lstm = y_scaler.inverse_transform(
    y_pred_lstm_scaled
).flatten()

lstm_metrics = evaluate_model(y_test_lstm, y_pred_lstm, "LSTM")


# =============================================================================
# Bước 5: Trực quan hóa kết quả dự đoán
# =============================================================================
print("\n[5] Vẽ đồ thị so sánh giá trị thực tế và dự đoán...")

plt.figure(figsize=(15, 10))

# Linear Regression
plt.subplot(3, 1, 1)
plt.plot(y_test.values[:100], label="Giá trị thực")
plt.plot(y_pred_lr[:100], label="Dự đoán Linear Regression", linestyle="--")
plt.title("Linear Regression - So sánh giá trị thực và dự đoán")
plt.xlabel("Mẫu dữ liệu")
plt.ylabel("C6H6(GT)")
plt.legend()

# Random Forest
plt.subplot(3, 1, 2)
plt.plot(y_test.values[:100], label="Giá trị thực")
plt.plot(y_pred_rf[:100], label="Dự đoán Random Forest", linestyle="--")
plt.title("Random Forest - So sánh giá trị thực và dự đoán")
plt.xlabel("Mẫu dữ liệu")
plt.ylabel("C6H6(GT)")
plt.legend()

# LSTM
plt.subplot(3, 1, 3)
plt.plot(y_test_lstm[:100], label="Giá trị thực")
plt.plot(y_pred_lstm[:100], label="Dự đoán LSTM", linestyle="--")
plt.title("LSTM - So sánh giá trị thực và dự đoán")
plt.xlabel("Mẫu dữ liệu")
plt.ylabel("C6H6(GT)")
plt.legend()

plt.tight_layout()
plt.savefig("comparison_plots.png", dpi=300)
print("Đã lưu đồ thị comparison_plots.png")


# =============================================================================
# Bước 6: Trực quan hóa các chỉ số đánh giá
# =============================================================================
print("\n[6] Vẽ đồ thị so sánh các chỉ số đánh giá...")

models = ["Linear Regression", "Random Forest", "LSTM"]

mse_scores = [lr_metrics[0], rf_metrics[0], lstm_metrics[0]]
rmse_scores = [lr_metrics[1], rf_metrics[1], lstm_metrics[1]]
mae_scores = [lr_metrics[2], rf_metrics[2], lstm_metrics[2]]
r2_scores = [lr_metrics[3], rf_metrics[3], lstm_metrics[3]]

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

ax1.bar(models, mse_scores)
ax1.set_title("MSE - Thấp hơn là tốt hơn")
ax1.set_ylabel("MSE")

ax2.bar(models, rmse_scores)
ax2.set_title("RMSE - Thấp hơn là tốt hơn")
ax2.set_ylabel("RMSE")

ax3.bar(models, mae_scores)
ax3.set_title("MAE - Thấp hơn là tốt hơn")
ax3.set_ylabel("MAE")

ax4.bar(models, r2_scores)
ax4.set_title("R² Score - Cao hơn là tốt hơn")
ax4.set_ylabel("R²")

plt.tight_layout()
plt.savefig("metrics_comparison.png", dpi=300)
print("Đã lưu đồ thị metrics_comparison.png")


# =============================================================================
# Bước 7: Kết luận mô hình tốt nhất
# =============================================================================
print("\n" + "=" * 60)
print("KẾT LUẬN")
print("=" * 60)

all_r2 = [lr_metrics[3], rf_metrics[3], lstm_metrics[3]]
best_r2_idx = np.argmax(all_r2)

print(f"Mô hình có hiệu suất tốt nhất theo R² Score: {models[best_r2_idx]}")
print(f"R² Score tốt nhất: {all_r2[best_r2_idx]:.4f}")