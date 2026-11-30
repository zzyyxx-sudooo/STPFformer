"""
STPFformer model architecture (inference/reproduction only).
Paper: STPFformer-Based Millet Quality Assessment Model Affected by
       Quality Indicator Change in Different Storage Environments
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Cfg:
    """Model hyperparameters (fixed across the paper's experiments)."""
    SEQ_LEN = 30
    PRED_LEN = 7
    NUM_VARS = 3
    PATCH_LEN = 3
    STRIDE = 1
    D_MODEL = 256
    NUM_HEADS = 8
    CA_HEADS = 4
    ENCODER_LAYERS = 2
    DROPOUT = 0.15


class PatchEmbed(nn.Module):
    def __init__(self, patch_len, stride, d_model, n_vars, dropout=0.1):
        super().__init__()
        self.pl = patch_len
        self.st = stride
        self.np = (Cfg.SEQ_LEN - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len * n_vars, d_model)
        self.pe = nn.Parameter(torch.randn(1, self.np, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, L, M = x.shape
        n, pl, st = self.np, self.pl, self.st
        patches = []
        for i in range(n):
            patches.append(x[:, i * st:i * st + pl, :].reshape(B, 1, -1))
        x = torch.cat(patches, dim=1)
        return self.drop(self.proj(x) + self.pe[:, :n, :])


class CondEncoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.sm_emb = nn.Embedding(3, 64)
        self.proj = nn.Sequential(
            nn.Linear(64 + 2, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, c):
        sm = self.sm_emb(c[:, 0].long())
        x = torch.cat([sm, c[:, 1:]], -1)
        return self.proj(x).unsqueeze(1)


class VarCrossAttnCond(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.var_tokens = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.cond_enc = CondEncoder(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cond):
        B = x.shape[0]
        c = self.cond_enc(cond)
        q = self.var_tokens.expand(B, -1, -1) + c
        o, _ = self.attn(q, x, x)
        return self.norm(q + self.drop(o))


class SSF(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, temporal, spatial):
        d = temporal.shape[-1] ** 0.5
        attn = F.softmax(temporal @ temporal.transpose(-1, -2) / d, dim=-1)
        return self.norm(temporal + attn @ spatial)


class STPFformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch_embed = PatchEmbed(c.PATCH_LEN, c.STRIDE, c.D_MODEL, c.NUM_VARS, c.DROPOUT)
        self.temporal_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(c.D_MODEL, c.NUM_HEADS, dropout=c.DROPOUT, batch_first=True),
            c.ENCODER_LAYERS)
        self.var_extract = nn.Linear(c.D_MODEL, 3 * c.D_MODEL)
        self.spatial_enc = VarCrossAttnCond(c.D_MODEL, c.CA_HEADS, c.DROPOUT)
        self.ssf = SSF(c.D_MODEL)
        self.pred = nn.Sequential(
            nn.Linear(c.D_MODEL, c.D_MODEL // 2), nn.GELU(),
            nn.Dropout(c.DROPOUT), nn.Linear(c.D_MODEL // 2, c.PRED_LEN))

    def forward(self, x, cond):
        p = self.temporal_enc(self.patch_embed(x))
        t = self.var_extract(p[:, -1, :]).view(-1, 3, p.shape[-1])
        s = self.spatial_enc(p, cond)
        f = self.ssf(t, s)
        preds = []
        for i in range(3):
            preds.append(self.pred(f[:, i, :]))
        return torch.stack(preds, dim=-1)
