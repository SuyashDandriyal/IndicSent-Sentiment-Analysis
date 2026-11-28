#!/usr/bin/env python3
"""
retrain_textonly.py — Fix uniform Neutral predictions by training text-only.

ROOT CAUSE: Previous training used colour-coded placeholder images
(Red=Neg, Green=Neu, Blue=Pos). The model learned image colour, not text.
At inference with a grey/zero image, it defaults to ~38% Neutral for everything.

FIX: Zero out ALL pixel_values during training so the model is forced to
learn sentiment from text. Vision encoder stays frozen throughout.
We warm-start from the existing checkpoint and fine-tune for 3 epochs.
"""

import os, sys, json, random
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoModel, AutoTokenizer, CLIPVisionModel,
                          get_cosine_schedule_with_warmup)
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

# ── Config ────────────────────────────────────────────────────────────────────
CFG = {
    "text_model":    "google/muril-base-cased",
    "vision_model":  "openai/clip-vit-base-patch32",
    "hidden_dim": 512, "num_heads": 8, "dropout": 0.3,
    "max_len": 128,          # longer context → richer text signal
    "train_subset": 6000,    # stratified subset for speed; set None = full 29k
    "val_subset":   1000,
    "batch_size": 16,        # smaller batch → more gradient steps → better learning
    "epochs": 4,
    "lr_text":   3e-5,       # higher LR for text encoder (it needs to learn)
    "lr_fusion": 5e-5,       # heads & fusion layers
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "checkpoint_in":  "checkpoints/experiment_final/indicsent_m_best.pt",
    "checkpoint_out": "checkpoints/experiment_final/indicsent_m_best.pt",
    "checkpoint_bak": "checkpoints/experiment_final/indicsent_m_colourcoded_backup.pt",
    "seed": 42,
}

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

set_seed(CFG["seed"])
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"[✓] Device: {device}", flush=True)

# ── Dataset (text-only: pixel_values always zeros) ────────────────────────────
class TextOnlyDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_len, subset=None):
        df = pd.read_csv(csv_path)
        df = df[df["sentiment"].isin([0,1,2])].dropna(subset=["ocr_text"])
        df["ocr_text"] = df["ocr_text"].astype(str).str.strip()
        df = df[df["ocr_text"].str.len() > 2].reset_index(drop=True)

        if subset and len(df) > subset:
            # Stratified sampling to preserve class balance
            dfs = []
            per_class = subset // 3
            for lbl in [0, 1, 2]:
                sub = df[df["sentiment"] == lbl]
                n = min(len(sub), per_class)
                dfs.append(sub.sample(n, random_state=42))
            df = pd.concat(dfs).sample(frac=1, random_state=42).reset_index(drop=True)
            print(f"  Stratified subset: {len(df)} rows | "
                  f"Neg={len(df[df.sentiment==0])} Neu={len(df[df.sentiment==1])} Pos={len(df[df.sentiment==2])}", flush=True)

        self.texts    = df["ocr_text"].tolist()
        self.labels_s = df["sentiment"].tolist()
        # offensive may have -1 for unknown; treat as 0
        self.labels_o = df["offensive"].apply(lambda x: max(int(x), 0)).tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(
            self.texts[i],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "pixel_values":   torch.zeros(3, 224, 224),   # ← KEY: zero image
            "sentiment":      torch.tensor(self.labels_s[i], dtype=torch.long),
            "offensive":      torch.tensor(self.labels_o[i], dtype=torch.long),
        }

# ── Model (same architecture as app.py) ──────────────────────────────────────
class IndicSentM(nn.Module):
    def __init__(self, text_model, vision_model, hidden_dim=512, num_heads=8,
                 n_sent=3, n_off=2, dropout=0.3):
        super().__init__()
        self.text_enc   = AutoModel.from_pretrained(text_model)
        self.vision_enc = CLIPVisionModel.from_pretrained(vision_model)
        t_hid = self.text_enc.config.hidden_size
        v_hid = self.vision_enc.config.hidden_size
        for p in self.vision_enc.parameters(): p.requires_grad_(False)  # frozen
        self.text_proj        = nn.Linear(t_hid, hidden_dim)
        self.vision_proj      = nn.Linear(v_hid, hidden_dim)
        self.vision_glob_proj = nn.Linear(v_hid, hidden_dim)
        self.cross_attn       = nn.MultiheadAttention(hidden_dim, num_heads,
                                                      dropout=dropout, batch_first=True)
        self.gate_diff = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_t    = nn.Linear(hidden_dim, hidden_dim)
        self.gate_v    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_act  = nn.Sigmoid()
        self.fnorm     = nn.LayerNorm(hidden_dim)
        self.norm_t    = nn.LayerNorm(hidden_dim)
        self.sent_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim//2, n_sent))
        self.off_head  = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim//2, n_off))

    def forward(self, input_ids, attention_mask, pixel_values):
        t_out  = self.text_enc(input_ids=input_ids, attention_mask=attention_mask)
        t_seq  = self.norm_t(self.text_proj(t_out.last_hidden_state))
        v_out  = self.vision_enc(pixel_values=pixel_values)
        v_seq  = self.vision_proj(v_out.last_hidden_state[:, 1:, :])
        v_glob = self.vision_glob_proj(v_out.pooler_output).unsqueeze(1)
        pad    = (attention_mask == 0).unsqueeze(-1).float()
        t_cls  = (t_seq * (1-pad)).sum(1) / (1-pad).sum(1).clamp(min=1)
        diff   = t_cls - v_glob.squeeze(1)
        gate   = self.gate_act(self.gate_diff(diff))
        fused  = gate * self.gate_t(t_cls) + (1-gate) * self.gate_v(v_glob.squeeze(1))
        return self.sent_head(self.fnorm(fused)), self.off_head(self.fnorm(fused))

# ── Load & warm-start from existing checkpoint ────────────────────────────────
print("\n[1/4] Loading checkpoint for warm-start...", flush=True)
ck_in  = PROJECT_ROOT / CFG["checkpoint_in"]
ck_bak = PROJECT_ROOT / CFG["checkpoint_bak"]

ck = torch.load(str(ck_in), map_location="cpu")
cfg_saved = ck.get("config", {})

model = IndicSentM(
    cfg_saved.get("text_model", CFG["text_model"]),
    cfg_saved.get("vision_model", CFG["vision_model"]),
    cfg_saved.get("hidden_dim", CFG["hidden_dim"]),
    cfg_saved.get("num_heads", CFG["num_heads"]),
    dropout=cfg_saved.get("dropout", CFG["dropout"]),
)
model.load_state_dict(ck["model_state_dict"])
print(f"  Loaded epoch {ck.get('epoch','?')} checkpoint.", flush=True)

# Backup the colour-coded checkpoint before overwriting
import shutil
shutil.copy(str(ck_in), str(ck_bak))
print(f"  Backed up old checkpoint → {ck_bak.name}", flush=True)

model = model.to(device)
tokenizer = AutoTokenizer.from_pretrained(cfg_saved.get("text_model", CFG["text_model"]))

# ── Data ──────────────────────────────────────────────────────────────────────
print("\n[2/4] Loading datasets...", flush=True)
data_dir = PROJECT_ROOT / "data/processed"
train_ds = TextOnlyDataset(data_dir/"train.csv", tokenizer, CFG["max_len"], CFG["train_subset"])
val_ds   = TextOnlyDataset(data_dir/"val.csv",   tokenizer, CFG["max_len"], CFG["val_subset"])
print(f"  Train: {len(train_ds):,} | Val: {len(val_ds):,}", flush=True)

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, num_workers=0, pin_memory=False)

# ── Class weights (handle imbalance) ──────────────────────────────────────────
labels_arr = np.array(train_ds.labels_s)
cw = compute_class_weight("balanced", classes=np.array([0,1,2]), y=labels_arr)
cw_tensor = torch.tensor(cw, dtype=torch.float32).to(device)
print(f"  Class weights: Neg={cw[0]:.3f} Neu={cw[1]:.3f} Pos={cw[2]:.3f}", flush=True)

loss_fn_s = nn.CrossEntropyLoss(weight=cw_tensor)
loss_fn_o = nn.CrossEntropyLoss()

# ── Optimizer: different LR for text encoder vs fusion layers ─────────────────
text_params   = list(model.text_enc.parameters())
fusion_params = ([p for n,p in model.named_parameters()
                  if "text_enc" not in n and "vision_enc" not in n])

optimizer = torch.optim.AdamW([
    {"params": text_params,   "lr": CFG["lr_text"],   "weight_decay": CFG["weight_decay"]},
    {"params": fusion_params, "lr": CFG["lr_fusion"],  "weight_decay": CFG["weight_decay"]},
])

total_steps  = len(train_loader) * CFG["epochs"]
warmup_steps = int(total_steps * CFG["warmup_ratio"])
scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

# ── Training loop ─────────────────────────────────────────────────────────────
print(f"\n[3/4] Training for {CFG['epochs']} epochs "
      f"({len(train_loader)} steps/epoch, batch={CFG['batch_size']})...", flush=True)

best_val_f1 = 0.0
best_state  = None

for epoch in range(1, CFG["epochs"] + 1):
    # — Train —
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(train_loader, 1):
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        pv   = batch["pixel_values"].to(device)       # all zeros
        ls   = batch["sentiment"].to(device)
        lo   = batch["offensive"].to(device)

        s_logits, o_logits = model(ids, mask, pv)
        loss = loss_fn_s(s_logits, ls) + 0.3 * loss_fn_o(o_logits, lo)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CFG["max_grad_norm"])
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

        if step % 50 == 0 or step == len(train_loader):
            avg = total_loss / step
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch} | Step {step:3d}/{len(train_loader)} | "
                  f"loss={avg:.4f} | lr={lr_now:.2e}", flush=True)

    # — Validate —
    model.eval()
    all_preds, all_true = [], []
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            pv   = batch["pixel_values"].to(device)
            ls   = batch["sentiment"].to(device)
            s_logits, _ = model(ids, mask, pv)
            val_loss += loss_fn_s(s_logits, ls).item()
            all_preds.extend(s_logits.argmax(-1).cpu().tolist())
            all_true.extend(ls.cpu().tolist())

    f1 = f1_score(all_true, all_preds, average="macro", zero_division=0)
    acc = sum(p==t for p,t in zip(all_preds, all_true)) / len(all_true)
    dist = {0: all_preds.count(0), 1: all_preds.count(1), 2: all_preds.count(2)}
    print(f"\n  ═══ Epoch {epoch} validation ═══", flush=True)
    print(f"  Val loss={val_loss/len(val_loader):.4f} | Macro-F1={f1:.4f} | Acc={acc:.4f}", flush=True)
    print(f"  Pred distribution → Neg={dist[0]} Neu={dist[1]} Pos={dist[2]}", flush=True)

    if f1 > best_val_f1:
        best_val_f1 = f1
        best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  ★ New best! F1={f1:.4f}", flush=True)
    print(flush=True)

# ── Save best checkpoint ───────────────────────────────────────────────────────
print("[4/4] Saving best checkpoint...", flush=True)
save_cfg = {**cfg_saved, **{
    "text_model":    cfg_saved.get("text_model", CFG["text_model"]),
    "vision_model":  cfg_saved.get("vision_model", CFG["vision_model"]),
    "hidden_dim":    CFG["hidden_dim"],
    "num_heads":     CFG["num_heads"],
    "dropout":       CFG["dropout"],
    "retrained_textonly": True,
    "best_val_macro_f1":  best_val_f1,
}}
torch.save({
    "model_state_dict": best_state,
    "config":           save_cfg,
    "epoch":            "retrain_textonly",
    "val_selection_score": best_val_f1,
}, str(PROJECT_ROOT / CFG["checkpoint_out"]))
print(f"  Saved → {CFG['checkpoint_out']}", flush=True)
print(f"  Best Val Macro-F1 = {best_val_f1:.4f}", flush=True)

# ── Quick sanity check ────────────────────────────────────────────────────────
print("\n[Sanity] Loading saved checkpoint and running quick test...", flush=True)
ck2 = torch.load(str(PROJECT_ROOT / CFG["checkpoint_out"]), map_location="cpu")
model2 = IndicSentM(
    ck2["config"]["text_model"], ck2["config"]["vision_model"],
    ck2["config"]["hidden_dim"],  ck2["config"]["num_heads"],
    dropout=ck2["config"]["dropout"],
)
model2.load_state_dict(ck2["model_state_dict"])
model2.eval()

test_cases = [
    ("Yaar yeh movie ekdum mast thi! Shahid Kapoor ne kamaal kar diya", "→ expect Positive"),
    ("Bhai petrol ke daam phir badh gaye, bahut bura lag raha hai",     "→ expect Negative"),
    ("Aaj office mein meeting thi, theek-thaak rahi",                   "→ expect Neutral"),
    ("This is absolutely wonderful, I love it so much!",                "→ expect Positive"),
    ("This is terrible, worst thing ever, I hate it",                   "→ expect Negative"),
]
labels = ["Negative", "Neutral", "Positive"]
tok2 = AutoTokenizer.from_pretrained(ck2["config"]["text_model"])
with torch.no_grad():
    for text, hint in test_cases:
        enc = tok2(text, return_tensors="pt", max_length=128,
                   padding="max_length", truncation=True)
        pv  = torch.zeros(1, 3, 224, 224)
        sl, _ = model2(enc["input_ids"], enc["attention_mask"], pv)
        probs = sl.softmax(-1)[0]
        pred  = labels[probs.argmax().item()]
        print(f"  [{pred:8s}] Neg={probs[0]:.2f} Neu={probs[1]:.2f} Pos={probs[2]:.2f} | {text[:60]}", flush=True)

print("\n✅  Retraining complete! Restart app.py to use the new checkpoint.", flush=True)
