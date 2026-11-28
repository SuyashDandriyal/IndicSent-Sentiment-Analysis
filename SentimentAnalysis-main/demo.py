#!/usr/bin/env python3
"""
IndicSent-M Demo
================
Runs the trained multimodal sentiment model on sample texts.
Supports: Hinglish, Bengali, Hindi, Telugu

Usage:
    python3 demo.py                    # run on built-in demo samples
    python3 demo.py --text "your text" # run on custom text
"""

import os, sys, argparse
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer, CLIPVisionModel

# ─────────────────────────── config ──────────────────────────────────────────
CHECKPOINT   = PROJECT_ROOT / "checkpoints/experiment_final/indicsent_m_best.pt"
TEXT_MODEL   = "google/muril-base-cased"
VISION_MODEL = "openai/clip-vit-base-patch32"
HIDDEN_DIM   = 512
NUM_HEADS    = 8
DROPOUT      = 0.3
MAX_LEN      = 64

SENTIMENT_LABELS  = {0: "Negative 😠", 1: "Neutral 😐", 2: "Positive 😊"}
OFFENSIVE_LABELS  = {0: "Non-Offensive ✅", 1: "Offensive/Hate ⚠️"}
SENTIMENT_COLORS  = {0: (220, 60, 60), 1: (60, 180, 60), 2: (60, 100, 220)}

# ─────────────────────────── model (copied from setup_and_train.py) ───────────
class IndicSentM(nn.Module):
    def __init__(self, text_model, vision_model, hidden_dim=512, num_heads=8,
                 n_sent=3, n_off=2, dropout=0.3, freeze_vision=True, freeze_text=False):
        super().__init__()
        self.text_enc   = AutoModel.from_pretrained(text_model)
        self.vision_enc = CLIPVisionModel.from_pretrained(vision_model)
        t_hid = self.text_enc.config.hidden_size
        v_hid = self.vision_enc.config.hidden_size

        if freeze_vision:
            for p in self.vision_enc.parameters(): p.requires_grad_(False)
        if freeze_text:
            for p in self.text_enc.parameters():   p.requires_grad_(False)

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
        self.sent_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(hidden_dim//2, n_sent))
        self.off_head  = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(hidden_dim//2, n_off))

    def forward(self, input_ids, attention_mask, pixel_values):
        t_out  = self.text_enc(input_ids=input_ids, attention_mask=attention_mask)
        t_seq  = self.norm_t(self.text_proj(t_out.last_hidden_state))
        v_out  = self.vision_enc(pixel_values=pixel_values)
        v_seq  = self.vision_proj(v_out.last_hidden_state[:, 1:, :])
        v_glob = self.vision_glob_proj(v_out.pooler_output).unsqueeze(1)

        mask_bool = (attention_mask == 0)
        ca_out, _ = self.cross_attn(t_seq, v_seq, v_seq, key_padding_mask=None)

        pad   = mask_bool.unsqueeze(-1).float()
        t_cls = (t_seq * (1 - pad)).sum(1) / (1 - pad).sum(1).clamp(min=1)
        diff  = t_cls - v_glob.squeeze(1)
        gate  = self.gate_act(self.gate_diff(diff))
        fused = gate * self.gate_t(t_cls) + (1 - gate) * self.gate_v(v_glob.squeeze(1))
        fused = self.fnorm(fused)

        return self.sent_head(fused), self.off_head(fused)


# ─────────────────────────── demo samples ────────────────────────────────────
DEMO_SAMPLES = [
    # Hinglish
    {"text": "Yaar yeh movie ekdum mast thi! Shahid Kapoor ne kamaal kar diya 🔥",
     "language": "Hinglish"},
    {"text": "Bhai petrol ke daam phir badh gaye, bahut bura lag raha hai",
     "language": "Hinglish"},
    {"text": "Aaj office mein meeting thi, theek-thaak rahi",
     "language": "Hinglish"},
    {"text": "Yeh sab bakwaas hai, bilkul ganda kaam kiya inhone. Nafrat hai mujhe!",
     "language": "Hinglish"},
    # Bengali
    {"text": "আজকে খুব মজার একটা দিন ছিল, সবাই মিলে অনেক হাসলাম",
     "language": "Bengali"},
    {"text": "এই সরকার কিছুই করছে না, জনগণ কষ্ট পাচ্ছে",
     "language": "Bengali"},
    # Hindi
    {"text": "IPL mein apni team jeet gayi, maja aa gaya! Bahut khushi hui 🏏",
     "language": "Hindi"},
    {"text": "Yeh system bilkul bekar hai, kuch nahi hota isse",
     "language": "Hindi"},
    # Telugu
    {"text": "Mana team galichiindi! Celebration time, chala happy ga unnanu!",
     "language": "Telugu"},
    {"text": "Traffic chala undi, late avutam. Chala frustrating ga undi",
     "language": "Telugu"},
]


# ─────────────────────────── helpers ─────────────────────────────────────────
def make_placeholder_image():
    """Generate a pure grey neutral image so vision branch contributes no colour bias."""
    img = Image.new("RGB", (224, 224), (128, 128, 128))  # neutral grey
    return img


TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),
])


def predict(model, tokenizer, device, text: str):
    """Run inference on a single text, return sentiment & offensive predictions."""
    enc = tokenizer(text, max_length=MAX_LEN, padding="max_length",
                    truncation=True, return_tensors="pt")
    img = make_placeholder_image()
    pv  = TRANSFORM(img).unsqueeze(0)

    input_ids     = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    pixel_values  = pv.to(device)

    with torch.no_grad():
        s_logits, o_logits = model(input_ids, attention_mask, pixel_values)

    s_probs = torch.softmax(s_logits, dim=-1)[0].cpu()
    o_probs = torch.softmax(o_logits, dim=-1)[0].cpu()
    s_pred  = s_probs.argmax().item()
    o_pred  = o_probs.argmax().item()

    return {
        "sentiment": SENTIMENT_LABELS[s_pred],
        "sentiment_confidence": f"{s_probs[s_pred]*100:.1f}%",
        "sentiment_probs": {SENTIMENT_LABELS[i]: f"{p*100:.1f}%" for i,p in enumerate(s_probs)},
        "offensive": OFFENSIVE_LABELS[o_pred],
        "offensive_confidence": f"{o_probs[o_pred]*100:.1f}%",
    }


# ─────────────────────────── main ────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="IndicSent-M Demo")
    parser.add_argument("--text",     type=str, default=None, help="Custom text to analyse")
    parser.add_argument("--language", type=str, default="Unknown", help="Language of custom text")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT))
    args = parser.parse_args()

    print("\n" + "="*62)
    print("  IndicSent-M — Multimodal Sentiment Analysis Demo")
    print("="*62)

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"  Device : {device}")

    # Load checkpoint
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"\n[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"  Loading checkpoint: {ckpt_path.name} ...", end="", flush=True)
    ck = torch.load(str(ckpt_path), map_location="cpu")
    cfg = ck.get("config", {})
    print(f" (epoch {ck.get('epoch', '?')})")

    # Build model
    print("  Loading encoders (MuRIL + CLIP) ...", flush=True)
    model = IndicSentM(
        text_model   = cfg.get("text_model",   TEXT_MODEL),
        vision_model = cfg.get("vision_model", VISION_MODEL),
        hidden_dim   = cfg.get("hidden_dim",   HIDDEN_DIM),
        num_heads    = cfg.get("num_heads",    NUM_HEADS),
        dropout      = cfg.get("dropout",      DROPOUT),
        freeze_vision=True, freeze_text=False,
    )
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    print("  Model ready ✅\n")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.get("text_model", TEXT_MODEL))

    # Decide samples to run
    if args.text:
        samples = [{"text": args.text, "language": args.language}]
    else:
        samples = DEMO_SAMPLES

    # Run predictions
    print("="*62)
    print(f"  Running inference on {len(samples)} sample(s)")
    print("="*62)

    for i, sample in enumerate(samples, 1):
        text = sample["text"]
        lang = sample["language"]
        result = predict(model, tokenizer, device, text)

        print(f"\n[{i}] Language : {lang}")
        print(f"    Text     : {text[:80]}{'...' if len(text)>80 else ''}")
        print(f"    ─────────────────────────────────────────")
        print(f"    Sentiment  : {result['sentiment']}  (confidence: {result['sentiment_confidence']})")
        print(f"    Offensive  : {result['offensive']}  (confidence: {result['offensive_confidence']})")
        print(f"    All probs  : {result['sentiment_probs']}")

    print("\n" + "="*62)
    print("  Demo complete! ✅")
    print("="*62)
    print(f"\n  To test your own text:")
    print(f"  python3 demo.py --text \"your text here\" --language Hindi\n")


if __name__ == "__main__":
    main()
