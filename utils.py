# utils.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler


# --------------------------------------------------
# 1. Load raw dataset
# --------------------------------------------------
def load_raw_tesla(path: str) -> pd.DataFrame:
    """
    Đọc file CSV Tesla và chuẩn hóa cơ bản:
    - Đọc CSV
    - Chuyển cột Date sang datetime
    - Sort theo Date tăng dần
    - Reset index
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    df = pd.read_csv(path)

    if "Date" not in df.columns:
        raise ValueError("File không có cột 'Date'")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    df = df.reset_index(drop=True)

    return df


# --------------------------------------------------
# 2. Plot price line chart
# --------------------------------------------------
def plot_price(df: pd.DataFrame, column: str = "Adj Close") -> None:
    if column not in df.columns:
        raise ValueError(f"DataFrame không có cột '{column}'")

    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df[column], label=column)
    plt.title(f"{column} price over time")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 3. Plot Moving Averages (MA10, MA20, MA50)
# --------------------------------------------------
def plot_moving_averages(df: pd.DataFrame, column: str = "Adj Close") -> None:
    if column not in df.columns:
        raise ValueError(f"DataFrame không có cột '{column}'")

    ma_df = df.copy()
    ma_df["MA10"] = ma_df[column].rolling(window=10).mean()
    ma_df["MA20"] = ma_df[column].rolling(window=20).mean()
    ma_df["MA50"] = ma_df[column].rolling(window=50).mean()

    plt.figure(figsize=(12, 6))
    plt.plot(ma_df["Date"], ma_df[column], label=column, alpha=0.7)
    plt.plot(ma_df["Date"], ma_df["MA10"], label="MA10")
    plt.plot(ma_df["Date"], ma_df["MA20"], label="MA20")
    plt.plot(ma_df["Date"], ma_df["MA50"], label="MA50")
    plt.title(f"{column} with Moving Averages (10, 20, 50)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 4. Plot Daily Returns
# --------------------------------------------------
def plot_daily_returns(df: pd.DataFrame, column: str = "Adj Close") -> None:
    if column not in df.columns:
        raise ValueError(f"DataFrame không có cột '{column}'")

    dr_df = df.copy()
    dr_df["Daily Return"] = dr_df[column].pct_change()

    # Line plot
    plt.figure(figsize=(12, 4))
    plt.plot(dr_df["Date"], dr_df["Daily Return"], label="Daily Return")
    plt.title(f"Daily Return of {column}")
    plt.xlabel("Date")
    plt.ylabel("Daily Return")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Histogram
    plt.figure(figsize=(8, 4))
    plt.hist(dr_df["Daily Return"].dropna(), bins=50, alpha=0.7)
    plt.title(f"Distribution of Daily Returns ({column})")
    plt.xlabel("Daily Return")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 5. Multivariate scaling (fit scaler)
# --------------------------------------------------
def prepare_multivariate_series(
    df: pd.DataFrame,
    feature_cols,
    target_col: str = "Adj Close",
):
    """
    Chuẩn hóa đa feature bằng MinMaxScaler.
    Trả về:
    - scaled_data: np.ndarray shape (N, n_features)
    - scaler: MinMaxScaler fitted
    - target_idx: index của target_col trong feature_cols
    """
    for col in feature_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame không có cột '{col}'")

    data = df[feature_cols].values  # (N, n_features)

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    target_idx = feature_cols.index(target_col)

    return scaled_data, scaler, target_idx


# --------------------------------------------------
# 6. Multivariate scaling (using existing scaler)
# --------------------------------------------------
def scale_with_existing_scaler(df: pd.DataFrame, feature_cols, scaler: MinMaxScaler):
    """
    Dùng scaler đã fit ở giai đoạn train để scale lại dữ liệu mới.
    """
    data = df[feature_cols].values
    scaled_data = scaler.transform(data)
    return scaled_data


# --------------------------------------------------
# 7. Create multivariate sequences
# --------------------------------------------------
def create_multivariate_sequences(
    data: np.ndarray,
    target_idx: int,
    window_size: int = 60,
):
    """
    - data: (N, n_features)
    - target_idx: index của Adj Close trong feature_cols
    Tạo:
    - X[i] = data[i-window_size:i, :]
    - y[i] = data[i, target_idx]
    """
    if data.ndim != 2:
        raise ValueError("data phải có shape (N, n_features)")

    X, y = [], []
    n_samples = data.shape[0]

    if n_samples <= window_size:
        raise ValueError("Dữ liệu quá ngắn so với window_size")

    for i in range(window_size, n_samples):
        X.append(data[i - window_size : i, :])
        y.append(data[i, target_idx])

    X = np.array(X)  # (samples, window_size, n_features)
    y = np.array(y)  # (samples,)

    return X, y


# --------------------------------------------------
# 8. Train/Test split
# --------------------------------------------------
def train_test_split_sequences(X, y, train_ratio: float = 0.8):
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio phải nằm trong (0,1)")

    n_samples = len(X)
    train_size = int(n_samples * train_ratio)

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:]
    y_test = y[train_size:]

    return X_train, y_train, X_test, y_test


# --------------------------------------------------
# 9. Inverse transform cho multivariate (chỉ 1 target)
# --------------------------------------------------
def inverse_multivariate_predictions(
    y_scaled: np.ndarray,
    scaler: MinMaxScaler,
    feature_cols,
    target_idx: int,
):
    """
    - y_scaled: (N,) hoặc (N,1) là giá Adj Close đã scale
    - scaler: MinMaxScaler fit trên toàn bộ feature
    Trả về:
    - y_real: (N,) giá Adj Close thực tế
    """
    if y_scaled.ndim == 1:
        y_scaled = y_scaled.reshape(-1, 1)
    elif y_scaled.ndim == 2 and y_scaled.shape[1] != 1:
        y_scaled = y_scaled[:, [0]]

    n = y_scaled.shape[0]
    n_features = len(feature_cols)

    # Tạo ma trận fake để inverse
    fake_full = np.zeros((n, n_features))
    fake_full[:, target_idx] = y_scaled[:, 0]

    real_full = scaler.inverse_transform(fake_full)
    y_real = real_full[:, target_idx]

    return y_real


# --------------------------------------------------
# 10. Plot train vs test vs predictions
# --------------------------------------------------
def plot_train_test_predictions(
    df: pd.DataFrame,
    train_size: int,
    y_train_real: np.ndarray,
    y_train_pred: np.ndarray,
    y_test_real: np.ndarray,
    y_test_pred: np.ndarray,
    column: str = "Adj Close",
):
    """
    Vẽ:
    - Train thực
    - Test thực
    - Test dự đoán
    (index đơn giản: 0..len(train)+len(test)-1)
    """
    plt.figure(figsize=(14, 6))

    total_points = len(y_train_real) + len(y_test_real)
    train_index = np.arange(len(y_train_real))
    test_index = np.arange(len(y_train_real), total_points)

    plt.plot(train_index, y_train_real, label="Train Real")
    plt.plot(test_index, y_test_real, label="Test Real")
    plt.plot(test_index, y_test_pred, label="Test Pred", linestyle="--")

    plt.title("Train/Test Real vs Predicted Prices")
    plt.xlabel("Time (index after window)")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
