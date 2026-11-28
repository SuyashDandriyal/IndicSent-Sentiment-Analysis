#!/usr/bin/env python3
"""IndicSent-M Flask Web App — run: python3 app.py"""

import os, sys, base64, io
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForSequenceClassification, AutoTokenizer, XLMRobertaTokenizer
from flask import Flask, request, jsonify, render_template_string
from src.models.indicsent_m import IndicSentM

# ── Config ────────────────────────────────────────────────────────────────────
CHECKPOINT   = PROJECT_ROOT / "checkpoints/sifting_truth/indicsent_m_inference.pt"
TEXT_MODEL   = "google/muril-base-cased"
VISION_MODEL = "openai/clip-vit-base-patch32"
TEXT_SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
HIDDEN_DIM, NUM_HEADS, DROPOUT, MAX_LEN = 512, 8, 0.3, 128
SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466,0.4578275,0.40821073],
                         std=[0.26862954,0.26130258,0.27577711]),
])

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading IndicSent-M...", flush=True)
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
if not CHECKPOINT.is_file():
  raise FileNotFoundError(
    f"Trained Sifting-Truth checkpoint not found at {CHECKPOINT}. "
    "Prepare the dataset and run train.py first."
  )
ck     = torch.load(str(CHECKPOINT), map_location="cpu")
cfg    = ck.get("config", {})
cfg_model = cfg.get("model", {})
cfg_text = cfg_model.get("text_encoder", {})
cfg_vision = cfg_model.get("vision_encoder", {})
cfg_arch = cfg_model.get("architecture", {})
cfg_data = cfg.get("data", {})
text_model = cfg_text.get("name", TEXT_MODEL)
vision_model = cfg_vision.get("name", VISION_MODEL)
MAX_LEN = cfg_data.get("max_text_seq_len", MAX_LEN)
model  = IndicSentM(
  text_model_name=text_model,
  vision_model_name=vision_model,
  hidden_dim=cfg_arch.get("hidden_dim", HIDDEN_DIM),
  num_heads=cfg_arch.get("num_heads", NUM_HEADS),
  num_sentiment_classes=cfg_arch.get("num_sentiment_classes", 3),
  num_offensive_classes=cfg_arch.get("num_offensive_classes", 2),
  dropout=cfg_arch.get("dropout", DROPOUT),
  freeze_vision_encoder=True,
)
model.load_state_dict(ck["model_state_dict"])
model.to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(text_model)
text_sentiment_tokenizer = XLMRobertaTokenizer.from_pretrained(TEXT_SENTIMENT_MODEL)
text_sentiment_model = AutoModelForSequenceClassification.from_pretrained(TEXT_SENTIMENT_MODEL).eval()
text_sentiment_labels = [
  text_sentiment_model.config.id2label[index].capitalize()
  for index in range(text_sentiment_model.config.num_labels)
]
print(f"Model ready ✅  (epoch {ck.get('epoch','?')}, device={device})", flush=True)

# ── HTML Template ─────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IndicSent-M · Sentiment Analysis</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#08090e;--surface:#0f1117;--card:#13151f;--border:#1e2130;
  --accent:#6366f1;--accent2:#818cf8;--accent-glow:#6366f133;
  --text:#f1f5f9;--muted:#64748b;--subtle:#1e2130;
  --neg:#ef4444;--neu:#22c55e;--pos:#3b82f6;
  --neg-bg:#ef444415;--neu-bg:#22c55e15;--pos-bg:#3b82f615;
  --red:#f87171;--amber:#fb923c;--green:#4ade80;--blue:#60a5fa;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;
     background-image:radial-gradient(ellipse 80% 50% at 50% -20%,#6366f120,transparent)}

/* ── NAV ── */
nav{display:flex;align-items:center;justify-content:space-between;padding:18px 40px;
    border-bottom:1px solid var(--border);background:#08090ef0;backdrop-filter:blur(12px);
    position:sticky;top:0;z-index:100}
.nav-logo{font-size:1.1em;font-weight:700;letter-spacing:-.3px;color:var(--text)}
.nav-logo span{color:var(--accent2)}
.nav-pills{display:flex;gap:8px}
.pill{background:var(--subtle);border:1px solid var(--border);color:var(--muted);
      padding:4px 12px;border-radius:20px;font-size:.75em;font-weight:500;letter-spacing:.3px}

/* ── HERO ── */
.hero{text-align:center;padding:72px 24px 48px;max-width:720px;margin:0 auto}
.hero-tag{display:inline-flex;align-items:center;gap:6px;background:var(--accent-glow);
           border:1px solid var(--accent)44;color:var(--accent2);padding:5px 14px;
           border-radius:20px;font-size:.78em;font-weight:600;letter-spacing:.5px;margin-bottom:24px}
.hero-tag::before{content:"";width:7px;height:7px;background:var(--accent);border-radius:50%;
                   animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}
.hero h1{font-size:clamp(2em,5vw,3.2em);font-weight:700;letter-spacing:-1.5px;line-height:1.1;
          background:linear-gradient(135deg,#f1f5f9 30%,#818cf8);-webkit-background-clip:text;
          -webkit-text-fill-color:transparent;background-clip:text;margin-bottom:16px}
.hero p{color:var(--muted);font-size:1em;line-height:1.7;max-width:540px;margin:0 auto 32px}
.lang-chips{display:flex;gap:8px;justify-content:center;flex-wrap:wrap}
.chip{background:var(--card);border:1px solid var(--border);color:#94a3b8;
      padding:5px 14px;border-radius:8px;font-size:.8em;font-weight:500}

/* ── MAIN GRID ── */
.main{max-width:1100px;margin:0 auto;padding:0 24px 80px;
      display:grid;grid-template-columns:1.1fr 1fr;gap:20px;align-items:start}
@media(max-width:768px){.main{grid-template-columns:1fr}}

/* ── CARD ── */
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:28px;
      transition:.3s}
.card-title{font-size:.8em;font-weight:600;letter-spacing:.8px;text-transform:uppercase;
            color:var(--muted);margin-bottom:20px;display:flex;align-items:center;gap:8px}
.card-title svg{opacity:.6}
.clear-btn{margin-left:auto;display:inline-flex;align-items:center;gap:6px;border:1px solid var(--border);
           border-radius:7px;background:transparent;color:var(--muted);padding:6px 9px;
           font:500 .78em 'Inter',sans-serif;cursor:pointer;transition:.2s;text-transform:none;letter-spacing:0}
.clear-btn:hover,.remove-image:hover{border-color:var(--accent);color:var(--text);background:var(--accent-glow)}

/* ── INPUT MODES ── */
.mode-switch{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;padding:4px;
             background:#0a0b10;border:1px solid var(--border);border-radius:9px;margin-bottom:18px}
.mode-btn{min-height:36px;border:1px solid transparent;border-radius:6px;background:transparent;
          color:var(--muted);font:500 .82em 'Inter',sans-serif;cursor:pointer;transition:.2s}
.mode-btn:hover{color:var(--text)}
.mode-btn[aria-pressed="true"]{background:#232638;border-color:#34384c;color:var(--text)}

/* ── TEXTAREA ── */
textarea{width:100%;background:#0a0b10;border:1px solid var(--border);border-radius:10px;
         color:var(--text);padding:16px;font-family:'Inter',sans-serif;font-size:.93em;
         line-height:1.6;resize:vertical;min-height:130px;outline:none;transition:.25s}
textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-glow)}
textarea::placeholder{color:var(--muted)}

/* ── SECTION LABEL ── */
.section-label{font-size:.72em;font-weight:600;letter-spacing:.6px;text-transform:uppercase;
               color:var(--muted);margin:18px 0 10px}

/* ── EXAMPLE CHIPS ── */
.examples{display:flex;flex-wrap:wrap;gap:7px}
.ex-btn{background:transparent;border:1px solid var(--border);color:#94a3b8;
        padding:5px 11px;border-radius:7px;font-size:.78em;font-weight:500;
        cursor:pointer;transition:.2s;font-family:'Inter',sans-serif}
.ex-btn:hover{border-color:var(--accent);color:var(--accent2);background:var(--accent-glow)}

/* ── UPLOAD ── */
.upload-wrap{margin-top:4px;border:1.5px dashed var(--border);border-radius:10px;
             padding:18px;text-align:center;cursor:pointer;transition:.25s;color:var(--muted);
             font-size:.85em}
.upload-wrap:hover{border-color:var(--accent);color:var(--accent2);background:var(--accent-glow)}
.upload-wrap svg{margin-bottom:6px;opacity:.5}
#img-preview{max-width:100%;border-radius:8px;margin-top:10px;display:none;border:1px solid var(--border)}
.image-actions{display:none;align-items:center;justify-content:center;gap:10px;margin-top:10px}
.image-name{max-width:60%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#94a3b8;font-size:.78em}
.remove-image{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--border);border-radius:7px;
              background:transparent;color:var(--muted);padding:5px 8px;font:500 .76em 'Inter',sans-serif;
              cursor:pointer;transition:.2s}

/* ── ANALYSE BTN ── */
.btn-analyse{width:100%;margin-top:20px;padding:14px;border:none;border-radius:10px;
             background:linear-gradient(135deg,var(--accent),#4f46e5);color:#fff;
             font-family:'Inter',sans-serif;font-size:.93em;font-weight:600;letter-spacing:.3px;
             cursor:pointer;transition:.25s;position:relative;overflow:hidden}
.btn-analyse::after{content:"";position:absolute;inset:0;background:linear-gradient(135deg,#ffffff15,transparent);
                    opacity:0;transition:.25s}
.btn-analyse:hover::after{opacity:1}
.btn-analyse:hover{transform:translateY(-1px);box-shadow:0 8px 24px #6366f140}
.btn-analyse:disabled{opacity:.45;cursor:not-allowed;transform:none;box-shadow:none}
.btn-analyse:active{transform:translateY(0)}

/* ── LOADER ── */
.loader{display:none;align-items:center;justify-content:center;gap:10px;
        margin-top:14px;color:var(--muted);font-size:.85em}
.dots{display:flex;gap:5px}
.dot{width:6px;height:6px;background:var(--accent);border-radius:50%;animation:bounce .9s infinite}
.dot:nth-child(2){animation-delay:.15s}.dot:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-8px)}}

/* ── PLACEHOLDER ── */
.placeholder{text-align:center;padding:52px 20px;color:var(--muted)}
.placeholder-icon{width:52px;height:52px;border-radius:14px;background:var(--subtle);
                   display:flex;align-items:center;justify-content:center;margin:0 auto 16px;opacity:.6}
.placeholder p{font-size:.88em;line-height:1.6}

/* ── SENTIMENT BADGE ── */
.sent-badge{border-radius:12px;padding:22px 16px;text-align:center;margin-bottom:20px;
            transition:.4s;position:relative;overflow:hidden}
.sent-badge::before{content:"";position:absolute;inset:0;opacity:.06;
                     background:radial-gradient(circle at 50% 0%,#fff,transparent 70%)}
.sent-badge-label{font-size:1.4em;font-weight:700;letter-spacing:-.3px}
.sent-badge-sub{font-size:.78em;margin-top:5px;opacity:.7;font-weight:500}
.s-neg{background:var(--neg-bg);border:1.5px solid var(--neg)66;color:var(--red)}
.s-neu{background:var(--neu-bg);border:1.5px solid var(--neu)66;color:var(--green)}
.s-pos{background:var(--pos-bg);border:1.5px solid var(--pos)66;color:var(--blue)}
.s-uncertain{background:#64748b18;border:1.5px solid #94a3b866;color:#cbd5e1}

/* ── PROB BARS ── */
.bars-title{font-size:.72em;font-weight:600;letter-spacing:.6px;text-transform:uppercase;
            color:var(--muted);margin-bottom:12px}
.bar-row{display:flex;align-items:center;gap:10px;margin-bottom:9px}
.bar-label{width:76px;font-size:.8em;color:#94a3b8;text-align:right;flex-shrink:0;font-weight:500}
.bar-bg{flex:1;background:#0a0b10;border-radius:999px;height:8px;overflow:hidden}
.bar-fill{height:100%;border-radius:999px;width:0;transition:width .7s cubic-bezier(.4,0,.2,1)}
.bar-neg{background:linear-gradient(90deg,#b91c1c,#ef4444)}
.bar-neu{background:linear-gradient(90deg,#15803d,#22c55e)}
.bar-pos{background:linear-gradient(90deg,#1d4ed8,#3b82f6)}
.bar-off{background:linear-gradient(90deg,#c2410c,#f97316)}
.bar-nof{background:linear-gradient(90deg,#15803d,#22c55e)}
.bar-pct{width:40px;font-size:.8em;color:var(--muted);text-align:right;flex-shrink:0;font-weight:600}

/* ── DIVIDER ── */
.divider{border:none;border-top:1px solid var(--border);margin:20px 0}

/* ── OFFENSIVE ── */
.off-badge{display:flex;align-items:center;gap:10px;padding:14px 16px;border-radius:10px;
           font-weight:600;font-size:.88em;margin-bottom:16px}
.off-icon{width:32px;height:32px;border-radius:8px;display:flex;align-items:center;
          justify-content:center;font-size:1.1em;flex-shrink:0}
.off-safe{background:#15803d15;border:1px solid #15803d44;color:var(--green)}
.off-safe .off-icon{background:#15803d22}
.off-warn{background:#c2410c15;border:1px solid #c2410c44;color:var(--amber)}
.off-warn .off-icon{background:#c2410c22}

/* ── CONFIDENCE ROW ── */
.conf-row{display:flex;gap:10px;margin-top:16px}
.conf-box{flex:1;background:#0a0b10;border:1px solid var(--border);border-radius:10px;
          padding:12px;text-align:center}
.conf-box .val{font-size:1.3em;font-weight:700;color:var(--text)}
.conf-box .lbl{font-size:.7em;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-top:3px}

/* ── FOOTER ── */
footer{border-top:1px solid var(--border);padding:28px 24px;text-align:center}
.footer-row{display:flex;align-items:center;justify-content:center;gap:24px;flex-wrap:wrap}
.foot-stat{text-align:center}
.foot-stat .num{font-size:1.2em;font-weight:700;color:var(--text)}
.foot-stat .desc{font-size:.72em;color:var(--muted);margin-top:2px}
.foot-sep{width:1px;height:28px;background:var(--border)}
.foot-copy{font-size:.75em;color:var(--muted);margin-top:16px}
</style>
</head>
<body>

<nav>
  <div class="nav-logo">IndicSent<span>-M</span></div>
  <div class="nav-pills">
    <span class="pill">HINDI SENTIMENT</span>
    <span class="pill">SIFTING-TRUTH</span>
  </div>
</nav>

<section class="hero">
  <div class="hero-tag">Sifting-Truth · Hindi · Text + Image</div>
  <h1>Hindi Sentiment<br>Analysis</h1>
  <p>Estimate the sentiment expressed in Hindi news text, an image, or both.</p>
  <div class="lang-chips">
    <span class="chip">हिंदी Hindi</span>
    <span class="chip">Text</span>
    <span class="chip">Image</span>
  </div>
</section>

<div class="main">

  <!-- ── LEFT: INPUT ── -->
  <div class="card">
    <div class="card-title">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/></svg>
      <span id="input-heading">Text Input</span>
      <button class="clear-btn" type="button" onclick="clearInputs()" title="Clear all inputs" aria-label="Clear all inputs">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M8 6V4h8v2m3 0-1 14H6L5 6m4 4v6m6-6v6"/></svg>
        Clear
      </button>
    </div>

    <div class="mode-switch" role="group" aria-label="Choose input mode">
      <button class="mode-btn" type="button" data-mode="text" aria-pressed="true" onclick="setMode('text')">Text</button>
      <button class="mode-btn" type="button" data-mode="image" aria-pressed="false" onclick="setMode('image')">Image</button>
      <button class="mode-btn" type="button" data-mode="both" aria-pressed="false" onclick="setMode('both')">Text + Image</button>
    </div>

    <div id="text-panel">
      <textarea id="txt" placeholder="Paste or type Hindi text here."></textarea>
      <div class="section-label">Try an example</div>
      <div class="examples">
        <button class="ex-btn" type="button" onclick="setExample('आज का दिन बहुत खराब था')">Negative</button>
        <button class="ex-btn" type="button" onclick="setExample('यह निर्णय बहुत अच्छा और सराहनीय है।')">Positive</button>
        <button class="ex-btn" type="button" onclick="setExample('आज मौसम सामान्य है।')">Neutral</button>
      </div>
    </div>

    <div id="image-panel" hidden>
      <div class="section-label" style="margin-top:20px">Image</div>
      <div class="upload-wrap" onclick="document.getElementById('img-input').click()" ondragover="handleDragOver(event)" ondrop="handleImageDrop(event)">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" style="display:block;margin:0 auto 8px"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
        <span id="upload-prompt">Choose or drop an image</span>
        <br><small style="opacity:.6">JPG, PNG, or WebP</small>
        <input type="file" id="img-input" accept="image/*" style="display:none" onchange="previewImg(this)">
        <img id="img-preview" alt="Selected image preview">
      </div>
      <div class="image-actions" id="image-actions">
        <span class="image-name" id="image-name"></span>
        <button class="remove-image" type="button" onclick="removeImage(event)" title="Remove selected image">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg>
          Remove image
        </button>
      </div>
    </div>

    <button class="btn-analyse" id="run-btn" onclick="analyse()">
      Analyse Sentiment
    </button>
    <div id="input-error" role="alert" style="display:none;color:#f87171;font-size:.82em;margin-top:10px"></div>
    <div class="loader" id="loader">
      <div class="dots"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>
      Analyzing selected input…
    </div>
  </div>

  <!-- ── RIGHT: RESULTS ── -->
  <div class="card">
    <div class="card-title">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
      Analysis Results
    </div>

    <div id="placeholder" class="placeholder">
      <div class="placeholder-icon">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
      </div>
      <p>Enter text or choose an image<br>to see a sentiment prediction here.</p>
    </div>

    <div id="result-content" style="display:none">
      <!-- Sentiment -->
      <div id="sent-badge" class="sent-badge">
        <div class="sent-badge-label" id="sent-label-text"></div>
        <div class="sent-badge-sub" id="sent-sub"></div>
      </div>

      <div class="bars-title">Sentiment Distribution</div>
      <div id="sent-bars"></div>

      <hr class="divider">

      <div class="conf-row">
        <div class="conf-box">
          <div class="val" id="conf-sent">—</div>
          <div class="lbl">Sentiment Conf.</div>
        </div>
      </div>
    </div>
  </div>

</div>

<footer>
  <div class="footer-row">
    <div class="foot-stat"><div class="num">6,544</div><div class="desc">Source samples</div></div>
    <div class="foot-sep"></div>
    <div class="foot-stat"><div class="num">3</div><div class="desc">Sentiment classes</div></div>
    <div class="foot-sep"></div>
    <div class="foot-stat"><div class="num">Hindi</div><div class="desc">Training language</div></div>
  </div>
  <div class="foot-copy">IndicSent-M · MuRIL text encoder + CLIP image encoder</div>
</footer>

<script>
let selectedMode = 'text';

function resetResult(){
  document.getElementById('result-content').style.display = 'none';
  document.getElementById('placeholder').style.display = 'block';
}

function setMode(mode){
  selectedMode = mode;
  document.getElementById('input-heading').textContent = {
    text: 'Text Input', image: 'Image Input', both: 'Text + Image Input'
  }[mode];
  document.querySelectorAll('.mode-btn').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
  });
  document.getElementById('text-panel').hidden = mode === 'image';
  document.getElementById('image-panel').hidden = mode === 'text';
  document.getElementById('input-error').style.display = 'none';
  resetResult();
}

function setExample(text){
  setMode('text');
  document.getElementById('txt').value = text;
  document.getElementById('txt').focus();
}

function clearInputs(){
  document.getElementById('txt').value = '';
  removeImage();
  setMode('text');
  document.getElementById('input-error').style.display = 'none';
  resetResult();
}

function previewImg(inp){
  if(!inp.files[0]) return;
  const r = new FileReader();
  r.onload = e => {
    const img = document.getElementById('img-preview');
    img.src = e.target.result; img.style.display='block';
    document.getElementById('image-name').textContent = inp.files[0].name;
    document.getElementById('image-actions').style.display = 'flex';
    document.getElementById('upload-prompt').textContent = 'Image ready · choose another to replace';
    document.getElementById('input-error').style.display = 'none';
    resetResult();
  };
  r.readAsDataURL(inp.files[0]);
}

function removeImage(event){
  if(event) event.stopPropagation();
  const input = document.getElementById('img-input');
  input.value = '';
  const preview = document.getElementById('img-preview');
  preview.removeAttribute('src');
  preview.style.display = 'none';
  document.getElementById('image-name').textContent = '';
  document.getElementById('image-actions').style.display = 'none';
  document.getElementById('upload-prompt').textContent = 'Choose or drop an image';
  resetResult();
}

function handleDragOver(event){
  event.preventDefault();
  event.currentTarget.style.borderColor = 'var(--accent)';
}

function handleImageDrop(event){
  event.preventDefault();
  event.currentTarget.style.borderColor = '';
  const file = [...event.dataTransfer.files].find(item => item.type.startsWith('image/'));
  if(!file){
    const errorEl = document.getElementById('input-error');
    errorEl.textContent = 'Drop an image file to continue.';
    errorEl.style.display = 'block';
    return;
  }
  const transfer = new DataTransfer();
  transfer.items.add(file);
  const input = document.getElementById('img-input');
  input.files = transfer.files;
  previewImg(input);
}

async function analyse(){
  const text = selectedMode === 'image' ? '' : document.getElementById('txt').value.trim();
  const imageFile = selectedMode === 'text' ? null : document.getElementById('img-input').files[0];
  const errorEl = document.getElementById('input-error');
  errorEl.style.display = 'none';
  const missingInput = selectedMode === 'text' ? !text
    : selectedMode === 'image' ? !imageFile
    : !text || !imageFile;
  if(missingInput){
    errorEl.textContent = selectedMode === 'both'
      ? 'Text + Image mode needs both a Hindi text and an image.'
      : selectedMode === 'image' ? 'Choose an image to continue.' : 'Enter Hindi text to continue.';
    errorEl.style.display = 'block';
    return;
  }
  document.getElementById('run-btn').disabled = true;
  document.getElementById('loader').style.display = 'flex';
  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('result-content').style.display = 'none';

  const fd = new FormData();
  fd.append('text', text);
  fd.append('mode', selectedMode);
  if(imageFile) fd.append('image', imageFile);

  try {
    const res = await fetch('/predict', {method:'POST', body: fd});
    const d   = await res.json();
    if(d.error){
      errorEl.textContent = d.error;
      errorEl.style.display = 'block';
      document.getElementById('placeholder').style.display = 'block';
      return;
    }
    renderResults(d);
  } catch(e){
    errorEl.textContent = 'Analysis failed. Check the image and try again.';
    errorEl.style.display = 'block';
    document.getElementById('placeholder').style.display = 'block';
  }
  finally {
    document.getElementById('run-btn').disabled = false;
    document.getElementById('loader').style.display = 'none';
  }
}

document.getElementById('img-input').addEventListener('change', function(){
  if(this.files[0]) setMode(selectedMode === 'text' ? 'image' : selectedMode);
});

function bar(label, pct, cls){
  return `<div class="bar-row">
    <div class="bar-label">${label}</div>
    <div class="bar-bg"><div class="bar-fill ${cls}" style="width:${(pct*100).toFixed(1)}%"></div></div>
    <div class="bar-pct">${(pct*100).toFixed(1)}%</div>
  </div>`;
}

function renderResults(d){
  // Sentiment badge
  const badge = document.getElementById('sent-badge');
  const cls = {Negative:'s-neg', Neutral:'s-neu', Positive:'s-pos'};
  const confidence = Math.max(...d.sent_probs);
  const sorted = [...d.sent_probs].sort((a,b) => b-a);
  const uncertain = d.uncertain || confidence < 0.45 || sorted[0] - sorted[1] < 0.06;
  badge.className = 'sent-badge ' + (uncertain ? 's-uncertain' : (cls[d.sentiment]||'s-uncertain'));
  document.getElementById('sent-label-text').textContent = uncertain ? 'Uncertain' : d.sentiment;
  document.getElementById('sent-sub').textContent = uncertain
    ? `${(confidence*100).toFixed(1)}% top score · Add context for a clearer result`
    : `${(confidence*100).toFixed(1)}% confidence`;

  document.getElementById('sent-bars').innerHTML =
    bar('Negative', d.sent_probs[0], 'bar-neg') +
    bar('Neutral',  d.sent_probs[1], 'bar-neu') +
    bar('Positive', d.sent_probs[2], 'bar-pos');

  document.getElementById('conf-sent').textContent = (Math.max(...d.sent_probs)*100).toFixed(1) + '%';

  document.getElementById('result-content').style.display = 'block';
}

// Enter key support
document.addEventListener('keydown', e => {
  if(e.key === 'Enter' && e.ctrlKey) analyse();
});
</script>
</body></html>"""

# ── Flask routes ──────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "").strip()
    img_file = request.files.get("image")
    image_present = bool(img_file and img_file.filename)
    text_present = bool(text)
    if not text_present and not image_present:
        return jsonify({"error": "Enter Hindi text or upload an image."}), 400

    if text_present and not image_present:
      text_enc = text_sentiment_tokenizer(
        text,
        max_length=256,
        truncation=True,
        return_tensors="pt",
      )
      with torch.inference_mode():
        text_logits = text_sentiment_model(**text_enc).logits[0]
        text_probs = torch.softmax(text_logits, dim=-1).tolist()
      order = sorted(range(len(text_probs)), key=text_probs.__getitem__, reverse=True)
      text_pred = order[0]
      uncertain = text_probs[text_pred] < 0.45 or text_probs[text_pred] - text_probs[order[1]] < 0.06
      return jsonify({
        "sentiment": text_sentiment_labels[text_pred],
        "sent_probs": [round(float(probability), 4) for probability in text_probs],
        "uncertain": uncertain,
      })

    enc = tokenizer(text or "", max_length=MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt")

    try:
        img = Image.open(img_file.stream).convert("RGB") if image_present else Image.new("RGB", (224, 224), (128, 128, 128))
    except Exception:
        return jsonify({"error": "The uploaded file is not a readable image."}), 400

    pv = TRANSFORM(img).unsqueeze(0)

    with torch.no_grad():
        s_logits, _ = model(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
            pv.to(device),
          text_present=torch.tensor([text_present], device=device),
          image_present=torch.tensor([image_present], device=device),
        )

    s_probs = torch.softmax(s_logits, dim=-1)[0].cpu().tolist()
    s_pred  = int(torch.tensor(s_probs).argmax())
    ordered_probs = sorted(s_probs, reverse=True)
    uncertain = ordered_probs[0] < 0.45 or ordered_probs[0] - ordered_probs[1] < 0.06

    return jsonify({
        "sentiment":  SENTIMENT_LABELS[s_pred],
        "sent_probs": [round(p, 4) for p in s_probs],
      "uncertain": uncertain,
    })

if __name__ == "__main__":
    import webbrowser, threading
    url = "http://127.0.0.1:5002"
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\n🌐 Opening browser at {url}\n", flush=True)
    app.run(host="127.0.0.1", port=5002, debug=False)
