# train.py

import os
import time
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle

from utils import (
    load_raw_tesla,
    plot_price,
    plot_moving_averages,
    plot_daily_returns,
    prepare_multivariate_series,
    create_multivariate_sequences,
    train_test_split_sequences,
    inverse_multivariate_predictions,
)
from models.lstm_model import LSTMModel


# --------------------------------------------------
# Logger setup
# --------------------------------------------------
def setup_logger():
    os.makedirs("logs", exist_ok=True)

    logging.basicConfig(
        filename="logs/training.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logging.info("===== START TRAINING SESSION =====")


# --------------------------------------------------
# Main training function
# --------------------------------------------------
def train_model():

    setup_logger()

    # --------------------------------------------------
    # 1. Load & EDA
    # --------------------------------------------------
    print("📥 Loading dataset...")
    df = load_raw_tesla("data/tesla.csv")

    print("📊 Plotting data...")
    plot_price(df)
    plot_moving_averages(df)
    plot_daily_returns(df)

    # --------------------------------------------------
    # 2. Multivariate preprocessing
    # --------------------------------------------------
    print("🔧 Preprocessing (multivariate)...")

    feature_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    target_col = "Adj Close"

    scaled_data, scaler, target_idx = prepare_multivariate_series(
        df, feature_cols=feature_cols, target_col=target_col
    )

    X, y = create_multivariate_sequences(
        data=scaled_data,
        target_idx=target_idx,
        window_size=60,
    )

    X_train, y_train, X_test, y_test = train_test_split_sequences(X, y, train_ratio=0.8)

    print("Train size:", X_train.shape, y_train.shape)
    print("Test size :", X_test.shape, y_test.shape)

    # --------------------------------------------------
    # 3. Tensor & Dataloader
    # --------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("⚙️ Using device:", device)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    batch_size = 16
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=False,  # time-series -> không shuffle
    )

    # --------------------------------------------------
    # 4. Model + Optimizer + Scheduler
    # --------------------------------------------------
    model = LSTMModel(
        input_size=len(feature_cols),
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    EPOCHS = 50
    print(f"🚀 Training LSTM (multivariate) for {EPOCHS} epochs...")
    logging.info(f"Training for {EPOCHS} epochs (multivariate)")

    # --------------------------------------------------
    # 5. Training loop with logging
    # --------------------------------------------------
    for epoch in range(EPOCHS):
        epoch_start_time = time.time()

        model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_loss)
        new_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start_time

        log_msg = (
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {avg_loss:.6f} | "
            f"LR: {new_lr:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )
        print(log_msg)
        logging.info(log_msg)

        if new_lr != old_lr:
            lr_msg = f"LR reduced: {old_lr:.6f} → {new_lr:.6f}"
            print("   🔽", lr_msg)
            logging.info(lr_msg)

    logging.info("===== END TRAINING SESSION =====")

    # --------------------------------------------------
    # 6. Evaluation (train/test metrics)
    # --------------------------------------------------
    print("📈 Evaluating model...")

    model.eval()
    with torch.no_grad():
        train_pred = model(X_train_t.to(device))
        test_pred = model(X_test_t.to(device))

    train_pred = train_pred.cpu().numpy()
    test_pred = test_pred.cpu().numpy()
    y_train_np = y_train_t.cpu().numpy()
    y_test_np = y_test_t.cpu().numpy()

    # Inverse transform (multivariate)
    train_pred_real = inverse_multivariate_predictions(
        train_pred, scaler, feature_cols, target_idx
    )
    test_pred_real = inverse_multivariate_predictions(
        test_pred, scaler, feature_cols, target_idx
    )
    y_train_real = inverse_multivariate_predictions(
        y_train_np, scaler, feature_cols, target_idx
    )
    y_test_real = inverse_multivariate_predictions(
        y_test_np, scaler, feature_cols, target_idx
    )

    train_rmse = np.sqrt(mean_squared_error(y_train_real, train_pred_real))
    test_rmse = np.sqrt(mean_squared_error(y_test_real, test_pred_real))

    train_mae = mean_absolute_error(y_train_real, train_pred_real)
    test_mae = mean_absolute_error(y_test_real, test_pred_real)

    train_r2 = r2_score(y_train_real, train_pred_real)
    test_r2 = r2_score(y_test_real, test_pred_real)

    print("\n====== MODEL PERFORMANCE (MULTIVARIATE) ======")
    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Test  RMSE: {test_rmse:.4f}\n")
    print(f"Train MAE:  {train_mae:.4f}")
    print(f"Test  MAE:  {test_mae:.4f}\n")
    print(f"Train R²:   {train_r2:.4f}")
    print(f"Test  R²:   {test_r2:.4f}")
    print("==============================================\n")

    # --------------------------------------------------
    # 7. Plot predictions
    # --------------------------------------------------
    from utils import plot_train_test_predictions

    print("📊 Plotting predictions...")
    plot_train_test_predictions(
        df=df,
        train_size=len(y_train_real),
        y_train_real=y_train_real,
        y_train_pred=train_pred_real,
        y_test_real=y_test_real,
        y_test_pred=test_pred_real,
    )

    # --------------------------------------------------
    # 8. Save model + scaler + feature info
    # --------------------------------------------------
    print("💾 Saving model and scaler...")

    os.makedirs("saved", exist_ok=True)

    torch.save(model.state_dict(), "saved/model.pth")

    with open("saved/scaler.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "feature_cols": feature_cols, "target_idx": target_idx}, f)

    print("✅ Training completed! Model saved to saved/model.pth")


if __name__ == "__main__":
    train_model()
