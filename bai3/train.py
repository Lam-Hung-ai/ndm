import pandas as pd
import torch
from TimeSeriesTransformer import TimeSeriesTransformer
from TSDataloader import TimeSeriesDataset
from sklearn.preprocessing import StandardScaler
import torch.nn as nn
from torch.utils.data import DataLoader

def train_seq2seq(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion,
    optimizer,
    epochs: int,
    device: torch.device
):
    model.to(device)
    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        total_train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            # prepare decoder input: zero at first position, then ground-truth
            decoder_input = torch.zeros((x_batch.size(0), y_batch.size(1)), device=device)
            decoder_input[:, 1:] = y_batch[:, :-1]
            pred = model(x_batch, decoder_input)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device)
                y_val = y_val.to(device)
                decoder_input = torch.zeros((x_val.size(0), y_val.size(1)), device=device)
                decoder_input[:, 1:] = y_val[:, :-1]
                pred_val = model(x_val, decoder_input)
                total_val_loss += criterion(pred_val, y_val).item()
        avg_val_loss = total_val_loss / len(val_loader)

        print(f"Epoch {epoch:2d} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

if __name__ == "__main__":
    df = pd.read_csv(
        'clean.csv',
        index_col='dt',
        parse_dates=True
    )

    # 2. Định nghĩa feature & target
    feature_cols = [
        'Global_active_power','Global_reactive_power','Voltage','Global_intensity',
        'Sub_metering_1','Sub_metering_2','Sub_metering_3',
        'sin_hour','cos_hour','sin_dow','cos_dow','is_holiday',
        'lag1','lag24','lag168','roll_mean_3h'
    ]
    target_col = 'Global_active_power'

    # 3. Lấy X, y dưới dạng numpy array
    X = df[feature_cols].values.astype('float32')   # shape (N, num_features)
    y = df[[target_col]].values.astype('float32')   # shape (N, 1)

    # 4. Khởi tạo và fit scaler trên toàn bộ X, y
    scaler_X = StandardScaler().fit(X)
    scaler_y = StandardScaler().fit(y)

    # 5. Scale rồi mới chia
    train_size = int(len(df) * 0.8)

    X_train = scaler_X.transform(X[:train_size])
    X_val   = scaler_X.transform(X[train_size:])

    y_train = scaler_y.transform(y[:train_size]).squeeze()   # squeeze() để thành shape (train_size,)
    y_val   = scaler_y.transform(y[train_size:]).squeeze()   # shape (N - train_size,)

    # 6. Tái dựng DataFrame đã scale (giữ index & columns)
    train_idx = df.index[:train_size]
    val_idx   = df.index[train_size:]

    train_scaled_df = pd.DataFrame(
        X_train,
        index=train_idx,
        columns=feature_cols
    )
    train_scaled_df[target_col] = y_train

    val_scaled_df = pd.DataFrame(
        X_val,
        index=val_idx,
        columns=feature_cols
    )
    val_scaled_df[target_col] = y_val

    batch_size_train = 27671
    batch_size_val = 6918
    seq_length = 14
    pred_len=1
    target_col = "Global_active_power"
    train_ds = TimeSeriesDataset(train_scaled_df, seq_length, pred_len, target_col)
    val_ds   = TimeSeriesDataset(val_scaled_df,   seq_length, pred_len, target_col)

    train_loader = DataLoader(train_ds, batch_size=batch_size_train, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size_val, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size_train = 27671
    batch_size_val = 6918
    seq_length = 14
    pred_len=1
    target_col = "Global_active_power"
    train_ds = TimeSeriesDataset(train_scaled_df, seq_length, pred_len, target_col)
    val_ds   = TimeSeriesDataset(val_scaled_df,   seq_length, pred_len, target_col)

    train_loader = DataLoader(train_ds, batch_size=batch_size_train, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size_val, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TimeSeriesTransformer(
    input_size = len(feature_cols),  # =16
    d_model=128,
    nhead=8,
    num_encoder_layers=3,
    num_decoder_layers=2,
    dim_feedforward=512,
    # dropout=0.1,
    max_len=32,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-2
    )
    train_seq2seq(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        epochs=350,
        device=device
    )

    torch.save(model, "TSTransformer.pth")