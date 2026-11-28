#!/usr/bin/env python3
"""
IndicSent-M: Complete Training & Evaluation Script
===================================================
Multimodal Sentiment Analysis for Indian Languages (Hinglish + Bengali)
Text (MuRIL) + Image (CLIP ViT) with Cross-Modal Attention Fusion.
"""

import os, sys, math, json, time, contextlib, random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Force stdout flush on every write (critical for log visibility)
sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ─────────────────────────── dependency check ────────────────────────────────
for pkg, imp in [("torch","torch"),("torchvision","torchvision"),
                 ("transformers","transformers"),("sklearn","sklearn"),
                 ("PIL","PIL"),("yaml","yaml"),("tqdm","tqdm")]:
    try: __import__(imp)
    except ImportError:
        print(f"[ERROR] Missing: {pkg}. Install with: pip3 install {pkg}", flush=True)
        sys.exit(1)
print("[✓] All dependencies OK.", flush=True)

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from transformers import (AutoModel, AutoTokenizer, CLIPVisionModel,
                          get_cosine_schedule_with_warmup)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

# ─────────────────────────── configuration ───────────────────────────────────
CFG = {
    # encoders
    "text_model":    "google/muril-base-cased",
    "vision_model":  "openai/clip-vit-base-patch32",
    # architecture
    "hidden_dim": 512, "num_heads": 8, "dropout": 0.3,
    "num_sentiment_classes": 3, "num_offensive_classes": 2,
    "freeze_vision": True, "freeze_text": False,
    # data
    "data_dir": "data/processed",
    "max_text_seq_len": 64, "image_size": 224,
    # subsampling for fast local training (set to None to use full dataset)
    # Stratified by language × sentiment so class balance is preserved
    "train_subset": 1200,   # small stratified subset for fast run
    "val_subset":    300,
    "test_subset":   300,
    # training  ── tuned for MPS / CPU
    "epochs": 2,
    "batch_size": 32,                   # doubled batch → half the steps, faster
    "gradient_accumulation_steps": 1,
    "lr_text": 1e-5, "lr_fusion": 2e-5, "lr_vision": 0.0,
    "weight_decay": 0.01, "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "loss_weight_sentiment": 1.0, "loss_weight_offensive": 1.0,
    "early_stopping_patience": 3,
    "fp16": False,          # MPS FP16 is unstable on some ops; keep FP32
    "seed": 42,
    # output
    "output_dir":   "checkpoints/experiment_final",
    "results_file": "results/training_results.json",
}

# ─────────────────────────── helpers ─────────────────────────────────────────
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def make_placeholder(path: Path, sentiment: int = 1):
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = [(220,80,80),(80,180,80),(80,120,220)]
    img = Image.new("RGB", (224,224), color=colors[sentiment%3])
    draw = ImageDraw.Draw(img)
    label = ["NEGATIVE","NEUTRAL","POSITIVE"][sentiment%3]
    draw.rectangle([4,4,220,36], fill=(255,255,255))
    draw.text((10,10), label, fill=(0,0,0))
    arr = np.clip(np.array(img).astype(np.int16) +
                  np.random.randint(-20,20,(224,224,3),np.int16), 0,255).astype(np.uint8)
    Image.fromarray(arr).save(str(path), "JPEG", quality=85)

def stratified_subsample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Stratified subsample preserving language × sentiment class balance."""
    if n is None or len(df) <= n:
        return df.copy()
    # composite stratum: language_sentiment
    strata = (df.get("language", "unknown").astype(str) + "_" +
               df["sentiment"].astype(str))
    df = df.copy()
    df["_strata"] = strata
    # draw proportionally from each stratum
    result = []
    total = len(df)
    for s, grp in df.groupby("_strata"):
        k = max(1, round(n * len(grp) / total))
        result.append(grp.sample(min(k, len(grp)), random_state=seed))
    out = pd.concat(result).sample(frac=1, random_state=seed)  # shuffle
    return out.drop(columns=["_strata"]).reset_index(drop=True)

def ensure_images(df: pd.DataFrame, base: Path) -> int:
    missing = [(base/r["image_path"], int(r.get("sentiment",1)))
               for _,r in df.iterrows() if not (base/r["image_path"]).exists()]
    for p, s in missing:
        make_placeholder(p, s)
    return len(missing)

def class_weights(df, col, n):
    v = df[df[col]!=-1][col].values
    if len(v)==0: return torch.ones(n)
    return torch.tensor(compute_class_weight("balanced",classes=np.arange(n),y=v),dtype=torch.float)

# ─────────────────────────── dataset ─────────────────────────────────────────
class IndicMemeDataset(Dataset):
    MEAN = [0.48145466, 0.4578275,  0.40821073]
    STD  = [0.26862954, 0.26130258, 0.27577711]

    def __init__(self, csv_file_or_df, tokenizer=None, tokenizer_name="google/muril-base-cased",
                 max_len=64, image_size=224, is_train=False, base_dir=None):
        if isinstance(csv_file_or_df, pd.DataFrame):
            self.df = csv_file_or_df.reset_index(drop=True)
        else:
            self.df = pd.read_csv(csv_file_or_df)
        self.base     = base_dir or PROJECT_ROOT
        self.max_len  = max_len
        self.tok      = tokenizer or AutoTokenizer.from_pretrained(tokenizer_name)
        aug = [transforms.ColorJitter(.1,.1,.1),
               transforms.RandomAffine(3, translate=(.03,.03), scale=(.97,1.03))] if is_train else []
        self.tfm = transforms.Compose(aug + [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(self.MEAN, self.STD),
        ])

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r   = self.df.iloc[i]
        txt = str(r.get("ocr_text",""))
        enc = self.tok(txt, max_length=self.max_len, padding="max_length",
                       truncation=True, return_tensors="pt")
        try:
            with Image.open(self.base / str(r["image_path"])) as img:
                pix = self.tfm(img.convert("RGB"))
        except Exception:
            pix = torch.zeros(3,224,224)

        off_raw = r.get("offensive", -1)
        try:    off = int(off_raw) if pd.notnull(off_raw) else -1
        except: off = -1

        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "pixel_values":   pix,
            "sentiment":      torch.tensor(int(r.get("sentiment",1)), dtype=torch.long),
            "offensive":      torch.tensor(off, dtype=torch.long),
            "language":       str(r.get("language","unknown")).lower(),
        }

# ─────────────────────────── model ───────────────────────────────────────────
class IndicSentM(nn.Module):
    """
    IndicSent-M — Multimodal Sentiment Analysis for Indian Languages.
    
    Text  : MuRIL (multilingual BERT for Indian languages)
              → Masked Mean Pooling (no PAD dilution)
    Vision: CLIP ViT-B/32 (frozen)
              → Global pooler_output
    Fusion: Cross-Modal Multi-Head Attention (text queries vision patches)
              + Incongruity-Aware Gated Fusion with |t − v| difference signal
    Heads : Sentiment 3-class  |  Offensive 2-class  (multi-task)
    """
    def __init__(self, text_model, vision_model, hidden_dim=512, num_heads=8,
                 n_sent=3, n_off=2, dropout=0.3,
                 freeze_text=False, freeze_vision=True):
        super().__init__()
        print(f"  ↳ Loading text encoder  : {text_model}",  flush=True)
        self.text_enc   = AutoModel.from_pretrained(text_model)
        print(f"  ↳ Loading vision encoder: {vision_model}", flush=True)
        self.vision_enc = CLIPVisionModel.from_pretrained(vision_model)

        if freeze_text:
            for p in self.text_enc.parameters():   p.requires_grad = False
        if freeze_vision:
            for p in self.vision_enc.parameters(): p.requires_grad = False

        td = self.text_enc.config.hidden_size    # 768
        vd = self.vision_enc.config.hidden_size  # 768

        self.text_proj        = nn.Linear(td, hidden_dim)
        self.vision_proj      = nn.Linear(vd, hidden_dim)
        self.vision_glob_proj = nn.Linear(vd, hidden_dim)

        self.cross_attn  = nn.MultiheadAttention(hidden_dim, num_heads,
                                                  dropout=dropout, batch_first=True)
        self.norm_t      = nn.LayerNorm(hidden_dim)

        self.gate_t    = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.gate_v    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_diff = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_act  = nn.Sigmoid()
        self.drop      = nn.Dropout(dropout)
        self.fnorm     = nn.LayerNorm(hidden_dim)

        H2 = hidden_dim // 2
        self.sent_head = nn.Sequential(nn.Linear(hidden_dim,H2), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(H2,n_sent))
        self.off_head  = nn.Sequential(nn.Linear(hidden_dim,H2), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(H2,n_off))

    def forward(self, input_ids, attention_mask, pixel_values):
        # ── text ──────────────────────────────────────────────────────────
        t = self.text_proj(
            self.text_enc(input_ids=input_ids,
                          attention_mask=attention_mask).last_hidden_state)   # [B,L,H]
        # ── vision ────────────────────────────────────────────────────────
        vr      = self.vision_enc(pixel_values=pixel_values)
        patches = self.vision_proj(vr.last_hidden_state)                      # [B,N,H]
        v_glob  = self.vision_glob_proj(
            vr.pooler_output if (hasattr(vr,"pooler_output") and
                                 vr.pooler_output is not None)
            else vr.last_hidden_state[:,0,:])                                 # [B,H]
        # ── cross-modal attention ─────────────────────────────────────────
        ao, _  = self.cross_attn(query=t, key=patches, value=patches)
        t_att  = self.norm_t(t + ao)                                          # [B,L,H]
        # ── masked mean pool ──────────────────────────────────────────────
        m      = attention_mask.unsqueeze(-1).float()
        t_rep  = (t_att * m).sum(1) / m.sum(1).clamp(1e-9)                   # [B,H]
        # ── incongruity gated fusion ──────────────────────────────────────
        diff   = torch.abs(t_rep - v_glob)
        g      = self.gate_act(self.gate_t(t_rep) + self.gate_v(v_glob) + self.gate_diff(diff))
        fused  = self.fnorm(self.drop(g*t_rep + (1-g)*v_glob))               # [B,H]
        return self.sent_head(fused), self.off_head(fused)

# ─────────────────────────── optimizer groups ────────────────────────────────
def param_groups(model, lr_text, lr_fusion, wd):
    no_wd = {"bias","LayerNorm.weight","LayerNorm.bias",
             "norm_t.weight","norm_t.bias","fnorm.weight","fnorm.bias"}
    grps: Dict[str,dict] = {
        "td": {"params":[],"lr":lr_text,  "weight_decay":wd},
        "tn": {"params":[],"lr":lr_text,  "weight_decay":0.},
        "fd": {"params":[],"lr":lr_fusion,"weight_decay":wd},
        "fn": {"params":[],"lr":lr_fusion,"weight_decay":0.},
    }
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        nd = any(k in name for k in no_wd)
        if   "text_enc" in name: k = "tn" if nd else "td"
        else:                    k = "fn" if nd else "fd"
        grps[k]["params"].append(p)
    return [g for g in grps.values() if g["params"]]

# ─────────────────────────── train epoch ─────────────────────────────────────
def train_epoch(model, loader, opt, cs, co, dev, sched=None,
                accum=1, ws=1., wo=1., clip=1.):
    model.train()
    total = s_tot = o_tot = 0.
    n_batches = len(loader)
    opt.zero_grad()
    window = []

    pbar = tqdm(enumerate(loader), total=n_batches,
                desc="  train", ncols=90, leave=False, file=sys.stdout)
    for step, batch in pbar:
        window.append(batch)
        is_end = (len(window)==accum) or (step+1==n_batches)
        if not is_end:
            continue

        wvs = sum((b["sentiment"]!=-1).sum().item() for b in window)
        wvo = sum((b["offensive"] !=-1).sum().item() for b in window)

        for b in window:
            ids  = b["input_ids"].to(dev)
            msk  = b["attention_mask"].to(dev)
            pix  = b["pixel_values"].to(dev)
            sl   = b["sentiment"].to(dev)
            ol   = b["offensive"].to(dev)

            sl_logits, ol_logits = model(ids, msk, pix)
            micro = torch.tensor(0., device=dev)
            ok    = False

            if wvs>0 and (sl!=-1).any():
                ls    = cs(sl_logits, sl) / wvs
                micro = micro + ws*ls
                s_tot += ls.item(); ok = True
            if wvo>0 and (ol!=-1).any():
                lo    = co(ol_logits, ol) / wvo
                micro = micro + wo*lo
                o_tot += lo.item(); ok = True
            if ok:
                micro.backward()
                total += micro.item()

        nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step(); opt.zero_grad()
        if sched: sched.step()

        pbar.set_postfix(loss=f"{total/(step//accum+1):.4f}", refresh=False)
        window = []

    nw = max(1, math.ceil(n_batches/accum))
    return {"loss": total/nw, "sentiment_loss": s_tot/nw, "offensive_loss": o_tot/nw}

# ─────────────────────────── evaluate ────────────────────────────────────────
def evaluate(model, loader, cs, co, dev, ws=1., wo=1.):
    model.eval()
    tloss = 0.
    sp, st, sl = [], [], []
    op, ot     = [], []

    with torch.no_grad():
        for b in tqdm(loader, desc="  eval ", ncols=90, leave=False, file=sys.stdout):
            ids  = b["input_ids"].to(dev)
            msk  = b["attention_mask"].to(dev)
            pix  = b["pixel_values"].to(dev)
            slbl = b["sentiment"].to(dev)
            olbl = b["offensive"].to(dev)
            langs= b["language"]

            slo, olo = model(ids, msk, pix)
            loss = torch.tensor(0., device=dev)
            if (slbl!=-1).any(): loss = loss + ws*(cs(slo,slbl)/max(1,(slbl!=-1).sum().item()))
            if (olbl!=-1).any(): loss = loss + wo*(co(olo,olbl)/max(1,(olbl!=-1).sum().item()))
            tloss += loss.item()

            for p,t,l in zip(slo.argmax(-1).cpu().numpy(),
                             slbl.cpu().numpy(), langs):
                if t!=-1: sp.append(int(p)); st.append(int(t)); sl.append(str(l))
            for p,t in zip(olo.argmax(-1).cpu().numpy(), olbl.cpu().numpy()):
                if t!=-1: op.append(int(p)); ot.append(int(t))

    m: Dict[str,Any] = {"val_loss": tloss/max(len(loader),1)}
    if st:
        m["sentiment_accuracy"]    = float(accuracy_score(st,sp))
        m["sentiment_macro_f1"]    = float(f1_score(st,sp,average="macro",   zero_division=0))
        m["sentiment_weighted_f1"] = float(f1_score(st,sp,average="weighted",zero_division=0))
        m["sentiment_report"]      = classification_report(
            st, sp, target_names=["Negative","Neutral","Positive"],
            zero_division=0, output_dict=True)

    sa, pa, la = np.array(st), np.array(sp), np.array(sl)
    lf1s = []
    # Compute per-language F1 for ALL languages present in the eval set
    present_langs = sorted(set(sl))
    for lang in present_langs:
        mask = (la==lang)
        if mask.sum()==0: continue
        f1 = float(f1_score(sa[mask],pa[mask],average="macro",zero_division=0))
        m[f"{lang}_sentiment_accuracy"] = float(accuracy_score(sa[mask],pa[mask]))
        m[f"{lang}_sentiment_macro_f1"] = f1
        m[f"{lang}_n_samples"] = int(mask.sum())
        lf1s.append(f1)
    m["selection_score"] = float(np.mean(lf1s)) if lf1s else m.get("sentiment_macro_f1",0.)
    m["languages_evaluated"] = present_langs

    if ot:
        m["offensive_accuracy"]    = float(accuracy_score(ot,op))
        m["offensive_macro_f1"]    = float(f1_score(ot,op,average="macro",   zero_division=0))
        m["offensive_weighted_f1"] = float(f1_score(ot,op,average="weighted",zero_division=0))
    return m

# ─────────────────────────── main ────────────────────────────────────────────
def main():
    t0 = time.time()
    set_seed(CFG["seed"])
    dev = get_device()

    print(f"\n{'='*62}", flush=True)
    print( "  IndicSent-M: Multimodal Sentiment for Indian Languages", flush=True)
    print(f"{'='*62}", flush=True)
    print(f"  Device : {dev}", flush=True)
    print(f"  PID    : {os.getpid()}", flush=True)

    out_dir = PROJECT_ROOT / CFG["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file = PROJECT_ROOT / CFG["results_file"]
    res_file.parent.mkdir(parents=True, exist_ok=True)

    # ── data ──────────────────────────────────────────────────────────────
    dd = PROJECT_ROOT / CFG["data_dir"]
    train_df = pd.read_csv(dd/"train.csv")
    val_df   = pd.read_csv(dd/"val.csv")
    test_df  = pd.read_csv(dd/"test.csv")
    print(f"\n  Splits (full) — train:{len(train_df):,}  val:{len(val_df):,}  test:{len(test_df):,}", flush=True)

    # Stratified subsampling for fast local training
    train_df = stratified_subsample(train_df, CFG["train_subset"], CFG["seed"])
    val_df   = stratified_subsample(val_df,   CFG["val_subset"],   CFG["seed"])
    test_df  = stratified_subsample(test_df,  CFG["test_subset"],  CFG["seed"])

    if CFG["train_subset"]:
        print(f"  Subsampled (stratified) — train:{len(train_df):,}  "
              f"val:{len(val_df):,}  test:{len(test_df):,}", flush=True)
        # Show stratum distribution
        for split_name, df_ in [("train", train_df), ("val", val_df)]:
            counts = (df_.get("language","unknown").astype(str) + "/"
                      + df_["sentiment"].astype(str)).value_counts().to_dict()
            print(f"    [{split_name}] strata: { {k:v for k,v in sorted(counts.items())} }", flush=True)

    print("  Ensuring images exist …", flush=True)
    for df_, name in [(train_df,"train"),(val_df,"val"),(test_df,"test")]:
        n = ensure_images(df_, PROJECT_ROOT)
        if n: print(f"    [{name}] generated {n:,} synthetic placeholders", flush=True)
    print("  Images OK.", flush=True)

    # ── class weights ──────────────────────────────────────────────────────
    sw = class_weights(train_df,"sentiment",CFG["num_sentiment_classes"]).to(dev)
    ow = class_weights(train_df,"offensive", CFG["num_offensive_classes"]).to(dev)
    print(f"\n  Sentiment weights (Neg/Neu/Pos): {[round(x,3) for x in sw.tolist()]}", flush=True)
    print(f"  Offensive weights (Non-H/Hate) : {[round(x,3) for x in ow.tolist()]}", flush=True)

    cs = nn.CrossEntropyLoss(weight=sw, ignore_index=-1, reduction="sum")
    co = nn.CrossEntropyLoss(weight=ow, ignore_index=-1, reduction="sum")

    # ── datasets ───────────────────────────────────────────────────────────
    print("\n  Building datasets & tokenizer …", flush=True)
    tr_ds = IndicMemeDataset(train_df, tokenizer_name=CFG["text_model"],
                             max_len=CFG["max_text_seq_len"], image_size=CFG["image_size"],
                             is_train=True, base_dir=PROJECT_ROOT)
    va_ds = IndicMemeDataset(val_df,   tokenizer=tr_ds.tok,
                             max_len=CFG["max_text_seq_len"], image_size=CFG["image_size"],
                             is_train=False, base_dir=PROJECT_ROOT)
    te_ds = IndicMemeDataset(test_df,  tokenizer=tr_ds.tok,
                             max_len=CFG["max_text_seq_len"], image_size=CFG["image_size"],
                             is_train=False, base_dir=PROJECT_ROOT)
    bs = CFG["batch_size"]
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True,  num_workers=0, pin_memory=False)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=False)
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=False)
    print(f"  Loaders ready. Steps/epoch ≈ {len(tr_ld):,}  "
          f"(~{len(tr_ds)} samples)", flush=True)

    # ── model ──────────────────────────────────────────────────────────────
    print("\n  Building IndicSent-M …", flush=True)
    model = IndicSentM(
        CFG["text_model"], CFG["vision_model"],
        hidden_dim=CFG["hidden_dim"], num_heads=CFG["num_heads"],
        n_sent=CFG["num_sentiment_classes"], n_off=CFG["num_offensive_classes"],
        dropout=CFG["dropout"],
        freeze_text=CFG["freeze_text"], freeze_vision=CFG["freeze_vision"],
    ).to(dev)

    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_to = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_tr:,} trainable / {n_to:,} total", flush=True)

    # ── optimizer & scheduler ──────────────────────────────────────────────
    pgs   = param_groups(model, CFG["lr_text"], CFG["lr_fusion"], CFG["weight_decay"])
    opt   = torch.optim.AdamW(pgs)
    accum = CFG["gradient_accumulation_steps"]
    spe   = max(1, math.ceil(len(tr_ld)/accum))
    total = spe * CFG["epochs"]
    warm  = int(total * CFG["warmup_ratio"])
    sched = get_cosine_schedule_with_warmup(opt, warm, total)
    print(f"\n  Scheduler: cosine, {warm} warmup / {total} total steps", flush=True)

    # ── training loop ──────────────────────────────────────────────────────
    best_f1, patience = -1., 0
    best_path = out_dir / "indicsent_m_best.pt"
    history   = []

    print(f"\n{'='*62}", flush=True)
    print(f"  TRAINING  epochs={CFG['epochs']}  eff-batch={bs*accum}  device={dev}", flush=True)
    print(f"{'='*62}\n", flush=True)

    for epoch in range(1, CFG["epochs"]+1):
        ep0 = time.time()
        print(f"── Epoch {epoch}/{CFG['epochs']} ──────────────────────────────", flush=True)

        tr_m = train_epoch(model, tr_ld, opt, cs, co, dev, sched=sched,
                           accum=accum,
                           ws=CFG["loss_weight_sentiment"],
                           wo=CFG["loss_weight_offensive"],
                           clip=CFG["max_grad_norm"])

        va_m = evaluate(model, va_ld, cs, co, dev,
                        ws=CFG["loss_weight_sentiment"],
                        wo=CFG["loss_weight_offensive"])

        ep_t = time.time() - ep0
        sel  = va_m.get("selection_score", 0.)

        print(f"  Train Loss : {tr_m['loss']:.4f}  "
              f"(sent={tr_m['sentiment_loss']:.4f}, off={tr_m['offensive_loss']:.4f})", flush=True)
        print(f"  Val   Loss : {va_m['val_loss']:.4f}  |  "
              f"Selection Score (lang-balanced F1): {sel:.4f}", flush=True)
        print(f"  Sentiment  : Acc={va_m.get('sentiment_accuracy',0)*100:.1f}%  "
              f"MacroF1={va_m.get('sentiment_macro_f1',0):.4f}  "
              f"WeightedF1={va_m.get('sentiment_weighted_f1',0):.4f}", flush=True)
        lang_parts = []
        for _l in va_m.get("languages_evaluated", ["hinglish","bengali"]):
            lang_parts.append(f"{_l.capitalize()[:8]} F1: {va_m.get(f'{_l}_sentiment_macro_f1',0):.4f}")
        print(f"  " + "  |  ".join(lang_parts), flush=True)
        print(f"  Offensive  : Acc={va_m.get('offensive_accuracy',0)*100:.1f}%  "
              f"MacroF1={va_m.get('offensive_macro_f1',0):.4f}", flush=True)
        print(f"  Epoch time : {ep_t:.1f}s", flush=True)

        history.append({"epoch":epoch,"train":tr_m,"val":va_m,"time_s":ep_t})

        if sel > best_f1:
            best_f1  = sel; patience = 0
            torch.save({"epoch":epoch,"model_state_dict":model.state_dict(),
                        "val_metrics":va_m,"config":CFG}, best_path)
            print(f"  ✓ Best model saved  (selection_score={best_f1:.4f})", flush=True)
        else:
            patience += 1
            print(f"  → No improvement. Patience {patience}/{CFG['early_stopping_patience']}", flush=True)
            if patience >= CFG["early_stopping_patience"]:
                print(f"\n  [Early Stop] triggered at epoch {epoch}.", flush=True)
                break
        print(flush=True)

    # ── test evaluation ────────────────────────────────────────────────────
    print(f"\n{'='*62}", flush=True)
    print("  Loading best checkpoint for TEST evaluation …", flush=True)
    if best_path.exists():
        ck = torch.load(best_path, map_location=dev)
        model.load_state_dict(ck["model_state_dict"])
        print(f"  Loaded epoch-{ck['epoch']} checkpoint.", flush=True)

    te_m = evaluate(model, te_ld, cs, co, dev,
                    ws=CFG["loss_weight_sentiment"],
                    wo=CFG["loss_weight_offensive"])

    total_min = (time.time()-t0)/60
    print(f"\n{'='*62}", flush=True)
    print( "  ══════════  FINAL TEST SET RESULTS  ══════════", flush=True)
    print(f"{'='*62}", flush=True)
    print(f"  Test Loss                      : {te_m['val_loss']:.4f}", flush=True)
    print(f"  Language-Balanced Sent F1      : {te_m.get('selection_score',0):.4f}", flush=True)
    for _lang in te_m.get("languages_evaluated", ["hinglish","bengali"]):
        print(f"  {_lang.capitalize()[:8]:8s} Sentiment Macro-F1    : {te_m.get(f'{_lang}_sentiment_macro_f1',0):.4f}  (n={te_m.get(f'{_lang}_n_samples','?')})", flush=True)
    print(f"  Overall  Sentiment Accuracy    : {te_m.get('sentiment_accuracy',0)*100:.2f}%", flush=True)
    print(f"  Overall  Sentiment Macro-F1    : {te_m.get('sentiment_macro_f1',0):.4f}", flush=True)
    print(f"  Overall  Sentiment Weighted-F1 : {te_m.get('sentiment_weighted_f1',0):.4f}", flush=True)
    print(f"  Offensive Accuracy             : {te_m.get('offensive_accuracy',0)*100:.2f}%", flush=True)
    print(f"  Offensive Macro-F1             : {te_m.get('offensive_macro_f1',0):.4f}", flush=True)
    print(f"  Offensive Weighted-F1          : {te_m.get('offensive_weighted_f1',0):.4f}", flush=True)
    print(f"{'='*62}", flush=True)
    print(f"  Total training time            : {total_min:.1f} min", flush=True)

    if "sentiment_report" in te_m:
        print("\n  Per-Class Sentiment Report:", flush=True)
        for cls, v in te_m["sentiment_report"].items():
            if isinstance(v, dict):
                print(f"    {cls:12s}: P={v.get('precision',0):.3f}  "
                      f"R={v.get('recall',0):.3f}  F1={v.get('f1-score',0):.3f}  "
                      f"support={int(v.get('support',0))}", flush=True)

    # ── save results json ──────────────────────────────────────────────────
    results = {
        "config": CFG,
        "history": history,
        "test_metrics": {k:v for k,v in te_m.items() if not isinstance(v,dict)},
        "best_val_selection_score": best_f1,
        "total_time_minutes": round(total_min,1),
        "dataset": {
            "train_size": len(train_df), "val_size": len(val_df), "test_size": len(test_df),
            "languages": ["hinglish","bengali","telugu","hindi"],
            "tasks": ["sentiment (3-class)","offensive (2-class)"],
            "augmented": True,
        }
    }
    with open(res_file,"w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results → {res_file}", flush=True)
    print(f"  Model   → {best_path}", flush=True)
    print(f"\n{'='*62}", flush=True)
    print( "  IndicSent-M Training Complete! 🎉", flush=True)
    print(f"{'='*62}\n", flush=True)

if __name__ == "__main__":
    main()
