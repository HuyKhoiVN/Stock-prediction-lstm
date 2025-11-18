# predict.py

import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch

from models.lstm_model import LSTMModel
from utils import (
    load_raw_tesla,
    scale_with_existing_scaler,
    inverse_multivariate_predictions,
)


def run_inference():
    print("📥 Loading dataset...")
    df = load_raw_tesla("data/tesla.csv")

    # --------------------------------------------------
    # 1. Load scaler + feature config
    # --------------------------------------------------
    print("🔧 Loading scaler & config...")
    with open("saved/scaler.pkl", "rb") as f:
        obj = pickle.load(f)

    scaler = obj["scaler"]
    feature_cols = obj["feature_cols"]
    target_idx = obj["target_idx"]

    # --------------------------------------------------
    # 2. Scale dataset with existing scaler
    # --------------------------------------------------
    print("🔧 Scaling dataset (multivariate)...")
    scaled_data = scale_with_existing_scaler(df, feature_cols, scaler)

    window_size = 60

    # Lấy 60 ngày gần nhất (tất cả feature)
    last_window = scaled_data[-window_size:, :]  # (60, n_features)

    # Tạo input cho model: (1, 60, n_features)
    X_input = last_window.reshape(1, window_size, len(feature_cols))
    X_input = torch.tensor(X_input, dtype=torch.float32)

    # --------------------------------------------------
    # 3. Load model
    # --------------------------------------------------
    print("🤖 Loading trained LSTM model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("⚙️ Using device:", device)

    model = LSTMModel(
        input_size=len(feature_cols),
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ).to(device)

    model.load_state_dict(torch.load("saved/model.pth", map_location=device))
    model.eval()

    # --------------------------------------------------
    # 4. Predict
    # --------------------------------------------------
    print("🔮 Predicting next price...")

    X_input = X_input.to(device)

    with torch.no_grad():
        pred_scaled = model(X_input)  # (1,1)

    pred_scaled = pred_scaled.cpu().numpy()

    # --------------------------------------------------
    # 5. Inverse transform prediction
    # --------------------------------------------------
    pred_price = inverse_multivariate_predictions(
        pred_scaled,
        scaler,
        feature_cols,
        target_idx,
    )[0]

    last_price = df["Adj Close"].iloc[-1]

    print("\n================= PREDICTION RESULT (MULTI) =================")
    print(f"📌 Last Actual Price : {last_price:.2f} USD")
    print(f"🎯 Predicted Next Price: {pred_price:.2f} USD")
    print("=============================================================\n")

    # --------------------------------------------------
    # 6. Visualization (60 days + prediction)
    # --------------------------------------------------
    print("📊 Plotting 60-day window + prediction...")

    # Lấy series Adj Close đã scale trong 60 ngày cuối
    last_window_target_scaled = last_window[:, target_idx].reshape(-1, 1)
    last_window_target_real = inverse_multivariate_predictions(
        last_window_target_scaled, scaler, feature_cols, target_idx
    )

    days = np.arange(window_size)
    next_day = np.array([window_size])

    plt.figure(figsize=(12, 6))
    plt.plot(days, last_window_target_real, label="Last 60 days (Adj Close)", linewidth=2)
    plt.scatter(next_day, [pred_price], color="red", s=100, label="Predicted next day")
    plt.plot([window_size - 1, window_size],
             [last_window_target_real[-1], pred_price],
             linestyle="--",
             color="orange")

    plt.title("Tesla Stock Price Prediction (Multivariate LSTM)")
    plt.xlabel("Time steps (last 60 days → next day)")
    plt.ylabel("Price")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return pred_price


if __name__ == "__main__":
    run_inference()
