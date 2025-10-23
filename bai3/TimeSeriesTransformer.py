import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)
        self.register_buffer('pe', pe)
        self.pe = pe

    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return x


def generate_square_subsequent_mask(sz):
    mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
    return mask


class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 5000,
    ):
        super().__init__()
        self.src_fc = nn.Linear(input_size, d_model)
        self.tgt_fc = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.pos_decoder = PositionalEncoding(d_model, max_len)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
        )

        self.output_fc = nn.Linear(d_model, 1)

    def forward(self, src, tgt):
        batch_size, seq_len, _ = src.size()
        pred_len = tgt.size(1)

        src_emb = self.src_fc(src)
        src_emb = src_emb.permute(1, 0, 2)
        src_emb = self.pos_encoder(src_emb)

        tgt_vals = tgt.unsqueeze(-1)
        tgt_emb = self.tgt_fc(tgt_vals)
        tgt_emb = tgt_emb.permute(1, 0, 2)
        tgt_emb = self.pos_decoder(tgt_emb)

        tgt_mask = generate_square_subsequent_mask(pred_len).to(src.device)

        memory = self.transformer.encoder(src_emb)
        output = self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask
        )

        output = output.permute(1, 0, 2)
        output = self.output_fc(output)
        return output.squeeze(-1)