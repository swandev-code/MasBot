"""
Phase 4: Deep Learning — Bidirectional LSTM with Attention
Walk-forward validation across 5 folds.
Output: lstm_predictions.parquet + model weights per fold.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif

from src.config import (
    LABELED_DATASET_PKL, LSTM_PRED_PKL, MODEL_DIR,
    LSTM_SEQ_LEN, LSTM_BATCH_SIZE, LSTM_EPOCHS, LSTM_PATIENCE,
    LSTM_LR, LSTM_WEIGHT_DECAY, LSTM_HIDDEN_DIM, LSTM_NUM_LAYERS,
    LSTM_DROPOUT, LSTM_FOCAL_GAMMA, LSTM_MAX_TRAIN_SEQ,
    WF_SPLITS, CORR_THRESHOLD, SEED
)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─── Display Helpers ──────────────────────────────────────────────────────────

def _bar(value: float, width: int = 20, fill: str = "█", empty: str = "░") -> str:
    filled = int(round(value * width))
    return fill * filled + empty * (width - filled)

def _fmt_sec(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s   = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"

def _print_fold_header(fold_idx: int, n_folds: int,
                       train_start: str, train_end: str, val_end: str,
                       n_train: int, n_val: int, n_feat: int):
    w = 62
    print()
    print("┌" + "─" * w + "┐")
    print(f"│  📂 FOLD {fold_idx+1}/{n_folds}".ljust(w+1) + "│")
    print(f"│  Train: {train_start} → {train_end}".ljust(w+1) + "│")
    print(f"│  Val  : {train_end} → {val_end}".ljust(w+1) + "│")
    print(f"│  Sequences — train: {n_train:,}  val: {n_val:,}  features: {n_feat}".ljust(w+1) + "│")
    print("└" + "─" * w + "┘")

def _print_epoch_bar(epoch: int, total_ep: int,
                     t_loss: float, v_loss: float,
                     v_acc: float, patience: int, max_pat: int,
                     elapsed_ep: float):
    pct     = (epoch) / total_ep
    bar     = _bar(pct, width=18)
    pat_bar = _bar(patience / max_pat, width=8, fill="▓", empty="░")
    print(
        f"  Ep {epoch:3d}/{total_ep}  [{bar}] "
        f"  loss T:{t_loss:.4f} V:{v_loss:.4f}"
        f"  acc:{v_acc:.3f}"
        f"  pat:[{pat_bar}]{patience}/{max_pat}"
        f"  {_fmt_sec(elapsed_ep)}/ep"
    )

def _print_fold_summary(fold_idx: int, best_val_loss: float,
                        val_acc: float, stopped_ep: int,
                        elapsed: float, model_path: str):
    print()
    print(f"  ✅ Fold {fold_idx+1} done in {_fmt_sec(elapsed)}")
    print(f"     Best val loss : {best_val_loss:.6f}")
    print(f"     Val accuracy  : {val_acc:.4f}")
    print(f"     Stopped at ep : {stopped_ep}")
    print(f"     Model saved   : {model_path}")
    print()

def _print_overall_summary(fold_accs: list, oof_acc: float, elapsed_total: float):
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║            PHASE 4 — TRAINING COMPLETE  🏁                  ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    for i, acc in enumerate(fold_accs):
        bar = _bar(acc, width=24)
        print(f"║  Fold {i+1}  [{bar}]  {acc:.4f}  ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    oof_bar = _bar(oof_acc, width=24)
    print(f"║  OOF    [{oof_bar}]  {oof_acc:.4f}  ║")
    print(f"║  Total time : {_fmt_sec(elapsed_total):<47}║")
    print("╚══════════════════════════════════════════════════════════════╝")


# ─── Feature Selector ─────────────────────────────────────────────────────────

EXCLUDE_COLS = [
    "close", "high", "low",  # raw prices (leak risk)
    "tb_label", "fh_5_label", "fh_15_label", "fh_60_label",
    "fh_5_return", "fh_15_return", "fh_60_return",
    "dc_trend_label", "dc_binary_label",
    "meta_label_tb", "meta_label_fh5",
]

def select_features(df: pd.DataFrame, target_col: str = "tb_label",
                    corr_thresh: float = CORR_THRESHOLD) -> list:
    """
    1. Remove excluded columns.
    2. Remove near-constant columns.
    3. Remove highly correlated columns.
    4. Return feature column list.
    """
    feat_cols = [c for c in df.columns
                 if c not in EXCLUDE_COLS and c != target_col
                 and df[c].dtype in [np.float32, np.float64, np.int8, np.int32]]

    # Remove near-constant
    std_mask = df[feat_cols].std() > 1e-6
    feat_cols = [c for c in feat_cols if std_mask.get(c, False)]

    # Correlation filter
    corr = df[feat_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > corr_thresh)]
    feat_cols = [c for c in feat_cols if c not in to_drop]

    return feat_cols


# ─── Dataset ──────────────────────────────────────────────────────────────────

class TimeSeriesDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int):
        """
        X: (n_samples, n_features)
        y: (n_samples,)  labels in {-1, 0, +1}
        """
        self.X       = torch.tensor(X, dtype=torch.float32)
        y_mapped     = y + 1   # map: -1→0, 0→1, +1→2
        self.y       = torch.tensor(y_mapped, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        x_seq = self.X[idx: idx + self.seq_len]       # (seq_len, n_feats)
        label = self.y[idx + self.seq_len]             # scalar
        return x_seq, label


# ─── Model ────────────────────────────────────────────────────────────────────

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        # lstm_out: (batch, seq, hidden)
        scores  = self.attn(lstm_out).squeeze(-1)        # (batch, seq)
        weights = F.softmax(scores, dim=1).unsqueeze(-1) # (batch, seq, 1)
        context = (lstm_out * weights).sum(dim=1)        # (batch, hidden)
        return context


class BiLSTMModel(nn.Module):
    """
    Bidirectional LSTM + Self-Attention for XAUUSD price direction.
    Output: 3-class softmax → [SELL, HOLD, BUY]
    """
    def __init__(self, input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.3,
                 n_classes: int = 3):
        super().__init__()
        self.batch_norm_in = nn.BatchNorm1d(input_dim)

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim   = hidden_dim * 2   # bidirectional
        self.attention = SelfAttention(lstm_out_dim)
        self.dropout   = nn.Dropout(dropout)

        self.fc = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        batch, seq, n_feat = x.shape
        x_bn    = self.batch_norm_in(x.reshape(-1, n_feat)).reshape(batch, seq, n_feat)
        lstm_out, _ = self.lstm(x_bn)          # (batch, seq, hidden*2)
        context = self.attention(lstm_out)      # (batch, hidden*2)
        context = self.dropout(context)
        logits  = self.fc(context)             # (batch, 3)
        return logits


# ─── Focal Loss ───────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """FL(p_t) = -α_t (1 - p_t)^γ log(p_t)"""
    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt      = torch.exp(-ce_loss)
        focal   = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


# ─── Trainer ──────────────────────────────────────────────────────────────────

def _eval_epoch(model, loader, criterion, device):
    """Run one validation pass. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            logits = model(X_b)
            loss   = criterion(logits, y_b)
            total_loss += loss.item()
            preds  = logits.argmax(dim=1)
            correct += (preds == y_b).sum().item()
            total   += y_b.size(0)
    return total_loss / len(loader), correct / max(total, 1)


def train_fold(X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray,   y_val: np.ndarray,
               fold_idx: int, device: torch.device) -> tuple:
    """
    Train one fold.
    Returns (model, val_predictions, val_probs, val_accuracy, best_val_loss, stopped_ep).
    """
    input_dim = X_train.shape[1]

    # ── Stratified subsampling (CPU speedup) ──
    if LSTM_MAX_TRAIN_SEQ and len(X_train) > LSTM_MAX_TRAIN_SEQ:
        rng    = np.random.default_rng(SEED + fold_idx)
        # Stratified: preserve class ratio
        idx_all = np.arange(len(X_train))
        classes, counts = np.unique(y_train, return_counts=True)
        sampled_idx = []
        for cls, cnt in zip(classes, counts):
            cls_idx = idx_all[y_train == cls]
            n_take  = int(LSTM_MAX_TRAIN_SEQ * cnt / len(y_train))
            n_take  = max(1, min(n_take, len(cls_idx)))
            sampled_idx.append(rng.choice(cls_idx, size=n_take, replace=False))
        sampled_idx = np.sort(np.concatenate(sampled_idx))  # keep temporal order
        X_train = X_train[sampled_idx]
        y_train = y_train[sampled_idx]
        print(f"  ℹ️  Subsampled: {len(sampled_idx):,} / {len(idx_all):,} sequences (stratified)")
    classes, counts = np.unique(y_train, return_counts=True)
    total      = len(y_train)
    weight_arr = np.zeros(3, dtype=np.float32)
    class_map  = {-1: 0, 0: 1, 1: 2}
    for cls, cnt in zip(classes, counts):
        weight_arr[class_map[cls]] = total / (3 * cnt)
    weight_tensor = torch.tensor(weight_arr, dtype=torch.float32).to(device)

    train_ds = TimeSeriesDataset(X_train, y_train, LSTM_SEQ_LEN)
    val_ds   = TimeSeriesDataset(X_val,   y_val,   LSTM_SEQ_LEN)

    if len(train_ds) < LSTM_BATCH_SIZE:
        print(f"   ⚠️  Fold {fold_idx+1}: insufficient training data ({len(train_ds)} sequences)")
        return None, None, None, 0.0, float("inf"), 0

    train_loader = DataLoader(train_ds, batch_size=LSTM_BATCH_SIZE,
                              shuffle=True, pin_memory=False, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=LSTM_BATCH_SIZE,
                              shuffle=False, pin_memory=False, num_workers=0)

    model = BiLSTMModel(
        input_dim=input_dim,
        hidden_dim=LSTM_HIDDEN_DIM,
        num_layers=LSTM_NUM_LAYERS,
        dropout=LSTM_DROPOUT,
    ).to(device)

    criterion = FocalLoss(gamma=LSTM_FOCAL_GAMMA, weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LSTM_LR,
                                   weight_decay=LSTM_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=LSTM_EPOCHS, eta_min=1e-5
    )

    best_val_loss = float("inf")
    best_val_acc  = 0.0
    patience      = 0
    best_state    = None
    stopped_ep    = LSTM_EPOCHS
    fold_start    = time.time()
    ep_times      = []

    # ── tqdm epoch bar ──
    ep_bar = tqdm(
        range(1, LSTM_EPOCHS + 1),
        desc=f"  Fold {fold_idx+1} training",
        unit="ep",
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    for epoch in ep_bar:
        ep_t0 = time.time()

        # ── Train ──
        model.train()
        train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(X_b)
            loss   = criterion(logits, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # ── Validate ──
        val_loss, val_acc = _eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        ep_times.append(time.time() - ep_t0)
        avg_ep_time = np.mean(ep_times[-5:])  # rolling last-5 average

        # Update progress bar suffix
        ep_bar.set_postfix(
            t_loss=f"{train_loss:.4f}",
            v_loss=f"{val_loss:.4f}",
            acc=f"{val_acc:.3f}",
            pat=f"{patience}/{LSTM_PATIENCE}",
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc  = val_acc
            patience      = 0
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if patience >= LSTM_PATIENCE:
            stopped_ep = epoch
            ep_bar.set_description(f"  Fold {fold_idx+1} ⏹ early-stop ep{epoch}")
            ep_bar.close()
            break

    if best_state:
        model.load_state_dict(best_state)

    model_path = MODEL_DIR / f"lstm_fold_{fold_idx}.pt"
    torch.save(best_state, model_path)

    fold_elapsed = time.time() - fold_start
    _print_fold_summary(fold_idx, best_val_loss, best_val_acc,
                        stopped_ep, fold_elapsed, str(model_path))

    # ── Inference on validation ──
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            logits = model(X_b.to(device))
            probs  = F.softmax(logits, dim=1).cpu().numpy()
            preds  = probs.argmax(axis=1) - 1   # {0,1,2}→{-1,0,1}
            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.extend((y_b.numpy() - 1).tolist())

    val_probs = np.vstack(all_probs)
    val_preds = np.concatenate(all_preds)

    return model, val_preds, val_probs, best_val_acc, best_val_loss, stopped_ep


# ─── Main ─────────────────────────────────────────────────────────────────────

def run():
    phase_start = time.time()

    print("\n" + "=" * 62)
    print("  PHASE 4: BiLSTM + ATTENTION TRAINING")
    print("=" * 62)

    # ── Device detection ──
    if torch.cuda.is_available():
        device     = torch.device("cuda")
        gpu_name   = torch.cuda.get_device_name(0)
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n  🎮 GPU detected: {gpu_name}  ({gpu_mem_gb:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        n_cpu  = os.cpu_count()
        print(f"\n  🖥️  Running on CPU ({n_cpu} cores) — training will be slower")
    print(f"  Batch size   : {LSTM_BATCH_SIZE}")
    print(f"  Sequence len : {LSTM_SEQ_LEN}")
    print(f"  Max epochs   : {LSTM_EPOCHS}  (patience={LSTM_PATIENCE})")
    print(f"  Hidden dim   : {LSTM_HIDDEN_DIM}  ×  {LSTM_NUM_LAYERS} BiLSTM layers")
    print(f"  Folds        : {len(WF_SPLITS)}  (walk-forward)")
    cap_str = f"{LSTM_MAX_TRAIN_SEQ:,}" if LSTM_MAX_TRAIN_SEQ else "FULL (no cap)"
    print(f"  Train cap    : {cap_str} sequences/fold  (stratified)")

    # ── Load data ──
    print("\n[LOAD] Loading labeled dataset...")
    df = pd.read_parquet(LABELED_DATASET_PKL)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.ffill(inplace=True)
    df.fillna(0, inplace=True)
    print(f"   Shape: {df.shape}")

    # ── Feature selection ──
    print("\n[FEAT] Selecting features...")
    target_col = "tb_label"
    feat_cols  = select_features(df, target_col=target_col)
    print(f"   ✅ {len(feat_cols)} features selected (corr_thresh={CORR_THRESHOLD})")
    with open(MODEL_DIR / "feature_cols.pkl", "wb") as f:
        pickle.dump(feat_cols, f)

    X_all = df[feat_cols].values.astype(np.float32)
    y_all = df[target_col].values.astype(np.int8)

    # Label distribution
    uniq, cnts = np.unique(y_all, return_counts=True)
    total_bars  = len(y_all)
    print(f"\n[DIST] Label distribution ({total_bars:,} bars):")
    label_names = {-1: "SELL", 0: "HOLD", 1: "BUY"}
    for u, c in zip(uniq, cnts):
        lname = label_names.get(int(u), str(u))
        bar   = _bar(c / total_bars, width=20)
        print(f"   {lname:4s}  [{bar}]  {c:>9,}  ({c/total_bars*100:.1f}%)")

    # ── Walk-forward training ──
    all_oof_preds = np.full(len(df), np.nan, dtype=np.float32)
    all_oof_probs = np.full((len(df), 3), np.nan, dtype=np.float32)
    fold_accs     = []

    print(f"\n[TRAIN] Walk-forward training — {len(WF_SPLITS)} folds")

    for fold_idx, (train_start, train_end, val_end) in enumerate(WF_SPLITS):
        _print_fold_header(
            fold_idx=fold_idx,
            n_folds=len(WF_SPLITS),
            train_start=train_start,
            train_end=train_end,
            val_end=val_end,
            n_train=0,   # updated below
            n_val=0,
            n_feat=len(feat_cols),
        )

        train_mask = (df.index >= train_start) & (df.index < train_end)
        val_mask   = (df.index >= train_end)   & (df.index < val_end)

        if train_mask.sum() == 0 or val_mask.sum() == 0:
            print("   ⚠️  Skipping fold — no data in range.")
            fold_accs.append(0.0)
            continue

        n_train_bars = train_mask.sum()
        n_val_bars   = val_mask.sum()
        print(f"  Bars — train: {n_train_bars:,}   val: {n_val_bars:,}")

        # Fit scaler on training data only
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_all[train_mask])
        X_val   = scaler.transform(X_all[val_mask])
        y_train = y_all[train_mask]
        y_val   = y_all[val_mask]

        with open(MODEL_DIR / f"scaler_fold_{fold_idx}.pkl", "wb") as f:
            pickle.dump(scaler, f)

        _, val_preds, val_probs, val_acc, best_loss, stopped_ep = train_fold(
            X_train, y_train, X_val, y_val, fold_idx, device
        )
        fold_accs.append(val_acc if val_preds is not None else 0.0)

        if val_preds is not None:
            val_indices = np.where(val_mask)[0]
            pred_len    = len(val_preds)
            start_i     = val_indices[LSTM_SEQ_LEN] if len(val_indices) > LSTM_SEQ_LEN else val_indices[0]
            end_i       = start_i + pred_len

            if end_i <= len(all_oof_preds):
                all_oof_preds[start_i:end_i] = val_preds
                all_oof_probs[start_i:end_i] = val_probs

    # ── Save predictions ──
    print("[SAVE] Saving LSTM predictions...")
    pred_df = pd.DataFrame(
        all_oof_probs,
        index=df.index,
        columns=["lstm_prob_sell", "lstm_prob_hold", "lstm_prob_buy"]
    )
    pred_df["lstm_pred"]       = np.where(np.isnan(all_oof_preds), 0, all_oof_preds.astype(int))
    pred_df["lstm_confidence"] = np.nanmax(all_oof_probs, axis=1)
    pred_df.to_parquet(LSTM_PRED_PKL, index=True)

    # ── OOF summary ──
    valid_mask = ~np.isnan(all_oof_preds)
    oof_acc    = float(np.mean(y_all[valid_mask] == all_oof_preds[valid_mask])) if valid_mask.sum() > 0 else 0.0

    total_elapsed = time.time() - phase_start
    _print_overall_summary(fold_accs, oof_acc, total_elapsed)

    print(f"\n   Saved → {LSTM_PRED_PKL}")
    return pred_df


if __name__ == "__main__":
    run()
