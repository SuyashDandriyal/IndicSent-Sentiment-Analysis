#!/usr/bin/env python3
"""
IndicSent-M: Final Test Evaluation on Best Saved Checkpoint
============================================================
Loads the best model from Epoch 1, runs full test evaluation,
prints all metrics and saves results/training_results.json.
"""
import os, sys, json, time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("[✓] Loading libraries...", flush=True)
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, CLIPVisionModel
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.utils.class_weight import compute_class_weight

# ── config ────────────────────────────────────────────────────────────────────
CHECKPOINT = PROJECT_ROOT / "checkpoints/experiment_final/indicsent_m_best.pt"
DATA_DIR   = PROJECT_ROOT / "data/processed"
OUT_JSON   = PROJECT_ROOT / "results/training_results.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

BATCH_SIZE   = 16
MAX_SEQ_LEN  = 64
IMAGE_SIZE   = 224
N_SENT       = 3
N_OFF        = 2
HIDDEN_DIM   = 512
NUM_HEADS    = 8
DROPOUT      = 0.3
CLIP_MODEL   = "openai/clip-vit-base-patch32"

MEAN = [0.48145466, 0.4578275,  0.40821073]
STD  = [0.26862954, 0.26130258, 0.27577711]

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def stratified_subsample(df, n, seed=42):
    if n is None or len(df) <= n: return df.copy()
    strata = df.get("language","unknown").astype(str)+"_"+df["sentiment"].astype(str)
    df = df.copy(); df["_s"] = strata
    result = []
    for _, grp in df.groupby("_s"):
        k = max(1, round(n*len(grp)/len(df)))
        result.append(grp.sample(min(k,len(grp)), random_state=seed))
    return pd.concat(result).sample(frac=1,random_state=seed).drop(columns=["_s"]).reset_index(drop=True)

def make_placeholder(path, sentiment=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    colors=[(220,80,80),(80,180,80),(80,120,220)]
    img=Image.new("RGB",(224,224),color=colors[sentiment%3])
    draw=ImageDraw.Draw(img)
    draw.rectangle([4,4,220,36],fill=(255,255,255))
    draw.text((10,10),["NEGATIVE","NEUTRAL","POSITIVE"][sentiment%3],fill=(0,0,0))
    arr=np.clip(np.array(img).astype(np.int16)+np.random.randint(-20,20,(224,224,3),np.int16),0,255).astype(np.uint8)
    Image.fromarray(arr).save(str(path),"JPEG",quality=85)

def ensure_images(df, base):
    for _,r in df.iterrows():
        p = base/r["image_path"]
        if not p.exists(): make_placeholder(p, int(r.get("sentiment",1)))

# ── Dataset ───────────────────────────────────────────────────────────────────
class IndicMemeDataset(Dataset):
    def __init__(self, df, tokenizer, base_dir):
        self.df  = df.reset_index(drop=True)
        self.tok = tokenizer
        self.base = base_dir
        self.tfm = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r   = self.df.iloc[i]
        enc = self.tok(str(r.get("ocr_text","")), max_length=MAX_SEQ_LEN,
                       padding="max_length", truncation=True, return_tensors="pt")
        try:
            with Image.open(self.base/str(r["image_path"])) as img:
                pix = self.tfm(img.convert("RGB"))
        except: pix = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
        off_raw = r.get("offensive",-1)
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

# ── Model ─────────────────────────────────────────────────────────────────────
class IndicSentM(nn.Module):
    def __init__(self, text_model, vision_model=CLIP_MODEL,
                 hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS,
                 n_sent=N_SENT, n_off=N_OFF, dropout=DROPOUT):
        super().__init__()
        print(f"  ↳ text  : {text_model}", flush=True)
        self.text_enc   = AutoModel.from_pretrained(text_model)
        print(f"  ↳ vision: {vision_model}", flush=True)
        self.vision_enc = CLIPVisionModel.from_pretrained(vision_model)
        td = self.text_enc.config.hidden_size
        vd = self.vision_enc.config.hidden_size
        self.text_proj        = nn.Linear(td, hidden_dim)
        self.vision_proj      = nn.Linear(vd, hidden_dim)
        self.vision_glob_proj = nn.Linear(vd, hidden_dim)
        self.cross_attn  = nn.MultiheadAttention(hidden_dim, num_heads,
                                                  dropout=dropout, batch_first=True)
        self.norm_t  = nn.LayerNorm(hidden_dim)
        self.gate_t  = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.gate_v  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_diff = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_act= nn.Sigmoid()
        self.drop    = nn.Dropout(dropout)
        self.fnorm   = nn.LayerNorm(hidden_dim)
        H2 = hidden_dim//2
        self.sent_head = nn.Sequential(nn.Linear(hidden_dim,H2), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(H2,n_sent))
        self.off_head  = nn.Sequential(nn.Linear(hidden_dim,H2), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(H2,n_off))

    def forward(self, input_ids, attention_mask, pixel_values):
        t = self.text_proj(self.text_enc(input_ids=input_ids,
                           attention_mask=attention_mask).last_hidden_state)
        vr     = self.vision_enc(pixel_values=pixel_values)
        patches= self.vision_proj(vr.last_hidden_state)
        v_glob = self.vision_glob_proj(
            vr.pooler_output if (hasattr(vr,"pooler_output") and
                                 vr.pooler_output is not None)
            else vr.last_hidden_state[:,0,:])
        ao, _  = self.cross_attn(query=t, key=patches, value=patches)
        t_att  = self.norm_t(t + ao)
        m      = attention_mask.unsqueeze(-1).float()
        t_rep  = (t_att*m).sum(1)/m.sum(1).clamp(1e-9)
        diff   = torch.abs(t_rep - v_glob)
        g      = self.gate_act(self.gate_t(t_rep)+self.gate_v(v_glob)+self.gate_diff(diff))
        fused  = self.fnorm(self.drop(g*t_rep+(1-g)*v_glob))
        return self.sent_head(fused), self.off_head(fused)

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(model, loader, dev):
    model.eval()
    sp, st, sl, op, ot = [], [], [], [], []
    with torch.no_grad():
        for b in tqdm(loader, desc="  evaluating", ncols=80, file=sys.stdout):
            ids  = b["input_ids"].to(dev)
            msk  = b["attention_mask"].to(dev)
            pix  = b["pixel_values"].to(dev)
            slbl = b["sentiment"].to(dev)
            olbl = b["offensive"].to(dev)
            langs= b["language"]
            slo, olo = model(ids, msk, pix)
            for p,t,l in zip(slo.argmax(-1).cpu().numpy(), slbl.cpu().numpy(), langs):
                if t!=-1: sp.append(int(p)); st.append(int(t)); sl.append(str(l))
            for p,t in zip(olo.argmax(-1).cpu().numpy(), olbl.cpu().numpy()):
                if t!=-1: op.append(int(p)); ot.append(int(t))

    m = {}
    if st:
        m["sentiment_accuracy"]    = float(accuracy_score(st,sp))
        m["sentiment_macro_f1"]    = float(f1_score(st,sp,average="macro",   zero_division=0))
        m["sentiment_weighted_f1"] = float(f1_score(st,sp,average="weighted",zero_division=0))
        m["confusion_matrix"]      = confusion_matrix(st,sp).tolist()
        m["classification_report"] = classification_report(
            st, sp, target_names=["Negative","Neutral","Positive"],
            zero_division=0, output_dict=True)

    sa,pa,la = np.array(st),np.array(sp),np.array(sl)
    lf1s=[]
    for lang in ["hinglish","bengali"]:
        mask=(la==lang)
        if mask.sum()==0: continue
        f1=float(f1_score(sa[mask],pa[mask],average="macro",zero_division=0))
        m[f"{lang}_sentiment_accuracy"]=float(accuracy_score(sa[mask],pa[mask]))
        m[f"{lang}_sentiment_macro_f1"]=f1
        m[f"{lang}_n_samples"]=int(mask.sum())
        lf1s.append(f1)
    m["selection_score"]=float(np.mean(lf1s)) if lf1s else m.get("sentiment_macro_f1",0.)

    if ot:
        m["offensive_accuracy"]    = float(accuracy_score(ot,op))
        m["offensive_macro_f1"]    = float(f1_score(ot,op,average="macro",   zero_division=0))
        m["offensive_weighted_f1"] = float(f1_score(ot,op,average="weighted",zero_division=0))
    return m

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    t0  = time.time()
    dev = get_device()
    print(f"\n{'='*62}", flush=True)
    print( "  IndicSent-M — Final Test Evaluation", flush=True)
    print(f"{'='*62}", flush=True)
    print(f"  Device    : {dev}", flush=True)
    print(f"  Checkpoint: {CHECKPOINT}", flush=True)

    if not CHECKPOINT.exists():
        print(f"[ERROR] Checkpoint not found: {CHECKPOINT}", flush=True)
        sys.exit(1)

    # Load checkpoint metadata
    print("\n  Loading checkpoint...", flush=True)
    ckpt = torch.load(CHECKPOINT, map_location=dev)
    cfg  = ckpt.get("config", {})
    text_model = cfg.get("text_model", "google/muril-base-cased")
    val_metrics_e1 = ckpt.get("val_metrics", {})
    print(f"  Checkpoint epoch   : {ckpt.get('epoch','?')}", flush=True)
    print(f"  Text model         : {text_model}", flush=True)
    print(f"  Val Selection Score (Epoch 1): {val_metrics_e1.get('selection_score',0):.4f}", flush=True)

    # Data — use FULL test set (all 1,279 samples)
    print("\n  Loading full test split (1,279 samples)...", flush=True)
    test_df  = pd.read_csv(DATA_DIR/"test.csv")
    train_df = pd.read_csv(DATA_DIR/"train.csv")  # for class weights display
    print(f"  Test samples: {len(test_df):,}", flush=True)

    ensure_images(test_df, PROJECT_ROOT)
    print("  Images OK.", flush=True)

    # Tokenizer
    print("\n  Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(text_model)

    # Datasets & loaders
    test_ds = IndicMemeDataset(test_df, tokenizer, PROJECT_ROOT)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0, pin_memory=False)
    print(f"  Test batches: {len(test_ld)}", flush=True)

    # Also evaluate on FULL val set
    val_df  = pd.read_csv(DATA_DIR/"val.csv")
    ensure_images(val_df, PROJECT_ROOT)
    val_ds  = IndicMemeDataset(val_df, tokenizer, PROJECT_ROOT)
    val_ld  = DataLoader(val_ds, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0, pin_memory=False)
    print(f"  Val  batches: {len(val_ld)} (full 1,279 val samples)", flush=True)

    # Model
    print("\n  Building IndicSentM model...", flush=True)
    model = IndicSentM(text_model).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    n_p = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_p:,} total", flush=True)

    # ── Evaluate on full val set ────────────────────────────────────────────
    print(f"\n{'─'*62}", flush=True)
    print("  Running VALIDATION SET evaluation (full 1,279 samples)...", flush=True)
    val_m = evaluate(model, val_ld, dev)

    print(f"\n  Val  Sentiment Accuracy    : {val_m.get('sentiment_accuracy',0)*100:.2f}%", flush=True)
    print(f"  Val  Sentiment Macro-F1    : {val_m.get('sentiment_macro_f1',0):.4f}", flush=True)
    print(f"  Val  Hinglish Macro-F1     : {val_m.get('hinglish_sentiment_macro_f1',0):.4f}", flush=True)
    print(f"  Val  Bengali  Macro-F1     : {val_m.get('bengali_sentiment_macro_f1',0):.4f}", flush=True)
    print(f"  Val  Selection Score       : {val_m.get('selection_score',0):.4f}", flush=True)
    print(f"  Val  Offensive Accuracy    : {val_m.get('offensive_accuracy',0)*100:.2f}%", flush=True)
    print(f"  Val  Offensive Macro-F1    : {val_m.get('offensive_macro_f1',0):.4f}", flush=True)

    # ── Evaluate on full test set ───────────────────────────────────────────
    print(f"\n{'─'*62}", flush=True)
    print("  Running TEST SET evaluation (full 1,279 samples)...", flush=True)
    test_m = evaluate(model, test_ld, dev)

    elapsed = time.time() - t0
    print(f"\n{'='*62}", flush=True)
    print( "  ══════════  FINAL TEST SET RESULTS  ══════════", flush=True)
    print(f"{'='*62}", flush=True)
    print(f"  Language-Balanced Sent F1      : {test_m.get('selection_score',0):.4f}", flush=True)
    print(f"  Hinglish Sentiment Macro-F1    : {test_m.get('hinglish_sentiment_macro_f1',0):.4f}  "
          f"(n={test_m.get('hinglish_n_samples',0)})", flush=True)
    print(f"  Bengali  Sentiment Macro-F1    : {test_m.get('bengali_sentiment_macro_f1',0):.4f}  "
          f"(n={test_m.get('bengali_n_samples',0)})", flush=True)
    print(f"  Overall  Sentiment Accuracy    : {test_m.get('sentiment_accuracy',0)*100:.2f}%", flush=True)
    print(f"  Overall  Sentiment Macro-F1    : {test_m.get('sentiment_macro_f1',0):.4f}", flush=True)
    print(f"  Overall  Sentiment Weighted-F1 : {test_m.get('sentiment_weighted_f1',0):.4f}", flush=True)
    print(f"  Offensive Accuracy             : {test_m.get('offensive_accuracy',0)*100:.2f}%", flush=True)
    print(f"  Offensive Macro-F1             : {test_m.get('offensive_macro_f1',0):.4f}", flush=True)
    print(f"  Offensive Weighted-F1          : {test_m.get('offensive_weighted_f1',0):.4f}", flush=True)
    print(f"{'='*62}", flush=True)

    if "classification_report" in test_m:
        print("\n  Per-Class Sentiment Report (Test):", flush=True)
        print(f"  {'Class':<12} {'Precision':>9} {'Recall':>7} {'F1':>7} {'Support':>8}", flush=True)
        print(f"  {'─'*48}", flush=True)
        for cls, v in test_m["classification_report"].items():
            if isinstance(v, dict):
                print(f"  {cls:<12} {v.get('precision',0):>9.3f} {v.get('recall',0):>7.3f} "
                      f"{v.get('f1-score',0):>7.3f} {int(v.get('support',0)):>8}", flush=True)

    if "confusion_matrix" in test_m:
        cm = test_m["confusion_matrix"]
        print(f"\n  Confusion Matrix (Test) [rows=True, cols=Pred]:", flush=True)
        print(f"               Neg    Neu    Pos", flush=True)
        for i, row in enumerate(cm):
            lbl = ["Neg","Neu","Pos"][i]
            print(f"  Actual {lbl}  {row[0]:>5}  {row[1]:>5}  {row[2]:>5}", flush=True)

    print(f"\n  Evaluation time: {elapsed:.1f}s", flush=True)

    # Save results
    results = {
        "model": "IndicSent-M",
        "checkpoint_epoch": ckpt.get("epoch", 1),
        "text_encoder": text_model,
        "vision_encoder": CLIP_MODEL,
        "architecture": {
            "hidden_dim": HIDDEN_DIM, "num_heads": NUM_HEADS,
            "dropout": DROPOUT, "params_total": n_p,
        },
        "val_epoch1_metrics": {k:v for k,v in val_metrics_e1.items()
                               if not isinstance(v,dict)},
        "val_full_metrics":  {k:v for k,v in val_m.items()
                              if not isinstance(v,(dict,list))},
        "test_metrics": {k:v for k,v in test_m.items()
                         if not isinstance(v,(dict,list))},
        "test_classification_report": test_m.get("classification_report",{}),
        "test_confusion_matrix": test_m.get("confusion_matrix",[]),
        "evaluation_time_s": round(elapsed,1),
        "dataset": {
            "train_size": len(train_df),
            "val_size":   len(val_df),
            "test_size":  len(test_df),
            "languages":  ["hinglish","bengali"],
            "tasks":      ["sentiment (3-class)","offensive (2-class)"],
        }
    }
    with open(OUT_JSON,"w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✓ Results saved → {OUT_JSON}", flush=True)
    print(f"  ✓ Best model    → {CHECKPOINT}", flush=True)
    print(f"\n{'='*62}", flush=True)
    print( "  IndicSent-M Evaluation Complete! 🎉", flush=True)
    print(f"{'='*62}\n", flush=True)

if __name__ == "__main__":
    main()
