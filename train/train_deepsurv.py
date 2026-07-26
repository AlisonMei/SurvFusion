"""
train/train_deepsurv.py
========================
Trains the DeepSurv neural network on the fixed 12-feature + clinical panel
and saves the model weights + fitted preprocessor to models/deepsurv.pt.

Usage:
    python train/train_deepsurv.py --data path/to/Matched_TCGA_..._clean.xlsx \
        [--epochs 1000]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sksurv.metrics import concordance_index_censored
from torch.utils.data import DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parent.parent))

from preprocessing import (
    build_column_transformer,
    check_missingness,
    combine_numeric_categorical,
    engineer_features,
    impute_numeric,
    load_raw_data,
)
from predict import DeepSurv, cox_ph_loss

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def c_index_from_risk(events, durations, risk_scores) -> float:
    return float(concordance_index_censored(
        np.asarray(events, dtype=bool),
        np.asarray(durations, dtype=float),
        np.asarray(risk_scores, dtype=float),
    )[0])


class SurvivalDataset(Dataset):
    def __init__(self, X, events, durations):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.events = torch.tensor(events, dtype=torch.float32)
        self.durations = torch.tensor(durations, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.events[idx], self.durations[idx]


def sort_batch_descending(batch):
    X_batch, events, durations = zip(*batch)
    X_batch = torch.stack(X_batch)
    events = torch.stack(events)
    durations = torch.stack(durations)
    idx_sort = torch.argsort(durations, descending=True)
    return X_batch[idx_sort], events[idx_sort], durations[idx_sort]


def main(data_path: Path, epochs: int) -> None:
    warnings.filterwarnings("ignore")
    MODELS_DIR.mkdir(exist_ok=True)

    df = load_raw_data(data_path)
    X, y, df_model = engineer_features(df)
    check_missingness(X)

    X_num, imputer = impute_numeric(X)
    X_combined = combine_numeric_categorical(X_num, X)

    all_events = df_model["DFS_STATUS"].astype(int).to_numpy()
    all_durations = df_model["DFS_MONTHS"].astype(float).to_numpy()
    all_indices = np.arange(len(X_combined))

    train_idx, test_idx = train_test_split(
        all_indices, test_size=0.2, random_state=42, stratify=all_events,
    )

    X_train, X_test = X_combined.iloc[train_idx], X_combined.iloc[test_idx]
    train_events, test_events = all_events[train_idx], all_events[test_idx]
    train_durations, test_durations = all_durations[train_idx], all_durations[test_idx]

    preprocessor = build_column_transformer(scale=True)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(X_train_processed, dtype=np.float32)
    X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

    print(f"Train shape: {X_train_processed.shape}, Test shape: {X_test_processed.shape}")

    train_dataset = SurvivalDataset(X_train_processed, train_events.astype(float), train_durations.astype(float))
    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        collate_fn=sort_batch_descending, num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train_processed.shape[1]
    model = DeepSurv(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    print("Device:", device)
    print("DeepSurv input dimension:", input_dim)

    lambda_l1 = 1e-4
    final_c_index = float("nan")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_X, batch_events, _ in train_loader:
            batch_X = batch_X.to(device)
            batch_events = batch_events.to(device)

            optimizer.zero_grad()
            log_h = model(batch_X).squeeze()
            loss = cox_ph_loss(log_h, batch_events)

            l1_penalty = torch.norm(model.network[0].weight, p=1)
            loss = loss + (lambda_l1 * l1_penalty)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            test_tensor = torch.tensor(X_test_processed, dtype=torch.float32, device=device)
            risk_scores = model(test_tensor).reshape(-1).cpu().numpy()

        final_c_index = c_index_from_risk(test_events.astype(bool), test_durations.astype(float), risk_scores)
        avg_loss = total_loss / max(len(train_loader), 1)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:03d} | Train Loss: {avg_loss:.4f} | Test C-index: {final_c_index:.4f}")

    print("\nFinal DeepSurv test C-index:", round(final_c_index, 4))

    # Training-set risk score distribution, used later to convert a new
    # patient's raw score into a percentile (see preprocessing.percentile_of_score).
    model.eval()
    with torch.no_grad():
        train_tensor = torch.tensor(X_train_processed, dtype=torch.float32, device=device)
        train_risk_scores = model(train_tensor).reshape(-1).cpu().numpy()

    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "preprocessor": preprocessor,
        "c_index": final_c_index,
        "train_risk_scores": train_risk_scores,
    }, MODELS_DIR / "deepsurv.pt")

    # Shared imputer used by predict.py for every model (overwrites the
    # identical file already written by train_rsf.py / train_gbs.py).
    import joblib
    joblib.dump({"imputer": imputer}, MODELS_DIR / "preprocessing.pkl")

    print(f"Saved: {MODELS_DIR / 'deepsurv.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("Matched_TCGA_Clinical_Expression_Methylation_clean.xlsx"),
        help="Path to the matched clinical/expression/methylation Excel file.",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    main(args.data, args.epochs)
