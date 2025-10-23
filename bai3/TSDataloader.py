from torch.utils.data import Dataset
import torch
import pandas as pd

class TimeSeriesDataset(Dataset):
    """
    Input: multivariate window of length seq_len.
    Target: univariate series of length pred_len for column target_col.
    """
    def __init__(self, df: pd.DataFrame, seq_len: int, pred_len: int, target_col: str):
        self.features = df.values.astype('float32')
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.target_idx = df.columns.get_loc(target_col)

    def __len__(self):
        return len(self.features) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.features[idx : idx + self.seq_len]
        y = self.features[
            idx + self.seq_len : idx + self.seq_len + self.pred_len,
            self.target_idx
        ]
        return torch.from_numpy(x), torch.from_numpy(y.astype('float32'))