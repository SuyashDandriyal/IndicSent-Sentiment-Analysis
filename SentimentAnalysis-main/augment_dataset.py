"""
augment_dataset.py — Expand IndicSent-M dataset with:
  1. Synthetic text augmentation (Hinglish + Bengali) — existing OCR text paraphrased
  2. Full unused Memotion 3.0 rows (the raw CSV has 51k rows; only ~10k were used)
  3. Synthetic Telugu data  
  4. Synthetic Hindi-only text data
  
Final output overwrites data/processed/{train,val,test}.csv and rebuilds images.
"""
import os, sys, random, hashlib, re, csv
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
IMG_SYNT     = PROJECT_ROOT / "data" / "synthetic_images"
IMG_SYNT.mkdir(parents=True, exist_ok=True)

SENTIMENT_COLORS = {0: (220, 60, 60), 1: (60, 180, 60), 2: (60, 100, 220)}
SENTIMENT_NAMES  = {0: "negative", 1: "neutral", 2: "positive"}

# ─────────────────────────────────────────────────────────────
# SECTION 1: Augmentation helpers
# ─────────────────────────────────────────────────────────────
# Hinglish swap pool: common sentiment-carrying word alternatives
HINGLISH_SWAPS = {
    "bahut": ["bht", "bohot", "kaafi"],
    "acha": ["theek", "sahi", "badhiya"],
    "bura": ["bekar", "kharab", "ganda"],
    "dost": ["yaar", "buddy", "mitra"],
    "khushi": ["mast", "happy", "anand"],
    "dukh": ["sadness", "dard", "taklif"],
    "great": ["mast", "zabardast", "kamaal"],
    "bad": ["bekar", "bura", "ganda"],
    "love": ["pyaar", "mohabbat", "ishq"],
    "hate": ["nafrat", "chipchip", "bura lagta"],
    "funny": ["maza", "comedy", "hansi"],
}

# Bengali swap pool (romanised + script variants)
BENGALI_SWAPS = {
    "ভালো": ["ভালো লাগছে", "মজার", "সুন্দর"],
    "খারাপ": ["বাজে", "ভয়ানক", "খারাপ লাগছে"],
    "হাসি": ["মজা", "কমেডি"],
    "মন": ["মানসিক", "অনুভব"],
    "আমি": ["আমরা"],
    "তুমি": ["তোমার", "আপনি"],
}

FILLERS_HINGLISH = [
    "yaar ", "bhai ", "dude ", "bro ", "re ", "",
    "arre ", "ek dum ", "bilkul ",
]
FILLERS_BENGALI = ["ভাই ", "দোস্ত ", "আরে ", ""]


def swap_words(text: str, swap_dict: dict, prob: float = 0.25) -> str:
    words = text.split()
    out = []
    for w in words:
        lw = w.lower()
        if lw in swap_dict and random.random() < prob:
            out.append(random.choice(swap_dict[lw]))
        else:
            out.append(w)
    return " ".join(out)


def random_delete(text: str, prob: float = 0.10) -> str:
    words = text.split()
    if len(words) <= 3:
        return text
    return " ".join(w for w in words if random.random() > prob)


def prepend_filler(text: str, fillers: list) -> str:
    return random.choice(fillers) + text


def augment_text(text: str, language: str, n: int = 2) -> list:
    """Return n augmented variants of text."""
    variants = []
    for _ in range(n):
        t = text
        if language == "hinglish":
            t = swap_words(t, HINGLISH_SWAPS)
            t = random_delete(t)
            t = prepend_filler(t, FILLERS_HINGLISH)
        elif language == "bengali":
            t = swap_words(t, BENGALI_SWAPS)
            t = random_delete(t)
            t = prepend_filler(t, FILLERS_BENGALI)
        variants.append(t.strip())
    return variants


# ─────────────────────────────────────────────────────────────
# SECTION 2: Synthetic image generator
# ─────────────────────────────────────────────────────────────
def make_synthetic_image(text: str, sentiment: int, uid: str) -> str:
    """Generate a colour-coded 224×224 image with text overlay, return relative path."""
    color = SENTIMENT_COLORS[sentiment]
    # Vary shade slightly per sample so images aren't all identical
    shade = tuple(min(255, max(0, c + random.randint(-30, 30))) for c in color)
    img = Image.new("RGB", (224, 224), shade)
    draw = ImageDraw.Draw(img)
    # Write first 60 chars of text as overlay
    snippet = text[:60].replace("\n", " ")
    draw.text((10, 90), snippet, fill=(255, 255, 255))
    fname = f"synt_{uid}.jpg"
    fpath = IMG_SYNT / fname
    img.save(str(fpath), "JPEG", quality=85)
    return str(fpath.relative_to(PROJECT_ROOT))


def uid_for(text: str, suffix: str) -> str:
    return hashlib.md5((text + suffix).encode()).hexdigest()[:10]


# ─────────────────────────────────────────────────────────────
# SECTION 3: Telugu synthetic data
# ─────────────────────────────────────────────────────────────
# Hand-crafted Telugu meme-style sentences (positive/negative/neutral)
TELUGU_SAMPLES = [
    # negative (0)
    ("ఇది చాలా నిరాశగా ఉంది, నమ్మలేకపోతున్నాను", 0),
    ("మీరు నన్ను చాలా హాని చేశారు", 0),
    ("ఈ పరిస్థితి చాలా దారుణంగా ఉంది", 0),
    ("నాకు ఏమీ అర్థం కావడం లేదు", 0),
    ("ఇది అన్యాయం అని నాకు అనిపిస్తోంది", 0),
    ("ప్రభుత్వం ప్రజలను మోసం చేస్తోంది", 0),
    ("చాలా నొప్పిగా ఉంది ఇది చూస్తే", 0),
    ("వారు వాగ్దానం చేసి నెరవేర్చలేదు", 0),
    ("దారుణమైన సంఘటన జరిగింది", 0),
    ("ఈ సిస్టమ్ సరిగా పని చేయడం లేదు", 0),
    # neutral (1)
    ("ఈ రోజు వాతావరణం సాధారణంగా ఉంది", 1),
    ("ఇది ఒక సాధారణ విషయం", 1),
    ("ఆ సినిమా అంత గొప్పగా కూడా లేదు అంత చెత్తగా కూడా లేదు", 1),
    ("మన దేశంలో అనేక భాషలు మాట్లాడతారు", 1),
    ("ఆఫీసు పని అయిపోయింది", 1),
    ("రేపు పని చేద్దాం", 1),
    ("ఇది మీ నిర్ణయం", 1),
    ("ఇక్కడ చాలా జనం ఉన్నారు", 1),
    ("బస్సు సమయానికి వచ్చింది", 1),
    ("మార్కెట్ ధరలు మారుతున్నాయి", 1),
    # positive (2)
    ("ఇది చాలా అద్భుతంగా ఉంది!", 2),
    ("మీరు చాలా బాగా చేశారు", 2),
    ("ఇది నాకు చాలా సంతోషంగా అనిపిస్తోంది", 2),
    ("మన జట్టు గెలిచింది చాలా సంతోషం", 2),
    ("చాలా మంచి వార్త వినిపించింది", 2),
    ("ఈ పండుగ చాలా ఆనందంగా గడిచింది", 2),
    ("అద్భుతమైన ప్రదర్శన ఇచ్చారు", 2),
    ("మీకు అభినందనలు!", 2),
    ("ఈ ఆవిష్కరణ మన జీవితాలను మారుస్తుంది", 2),
    ("చాలా ఉత్సాహంగా ఉంది ఈ రోజు", 2),
]

# More varied Telugu meme texts (romanised + mixed)
TELUGU_MEME_SAMPLES = [
    ("Allu Arjun gari performance chala amazing ga undi", 2),
    ("Pawan Kalyan ki vote ivvali bro, chala better undatlu", 2),
    ("Ee movie chala boring ga undi yaar", 0),
    ("Cinema ticket price chala ekkuvga undi, afford cheyyadam kashtam", 0),
    ("Ee result chusaka naku emi feel avutundo teliyadam ledu", 1),
    ("Group project lo naaku paniki radu, babu chestunnaru", 1),
    ("Nenu full happy ga unnanu today, exam well chesa", 2),
    ("Akkada chala funny situation create ayyindi", 2),
    ("Traffic chala undi bhai, late avutam", 0),
    ("Idi correct kaadu, change kavali", 0),
    ("Mana team galichiindi, celebration time!", 2),
    ("Results March lo vastayi, preparation start cheyandi", 1),
    ("Weather chala hot ga undi today, AC undali", 0),
    ("Idi concept correct ga explain chesaru", 1),
    ("New phone chala fast ga undi, satisfied", 2),
    ("Internet slow ga undi, frustrating", 0),
    ("Exam cancelled, relief ga feel avutunna", 2),
    ("Bus miss ayyindi, next bus ki wait cheyali", 1),
    ("Movie interval block buster ani cheppindi", 2),
    ("Fee increase chesaru, students koosam kashtam", 0),
]


# ─────────────────────────────────────────────────────────────
# SECTION 4: Hindi synthetic data
# ─────────────────────────────────────────────────────────────
HINDI_SAMPLES = [
    # negative (0)
    ("यह बहुत बुरा है, मुझे बिल्कुल पसंद नहीं आया", 0),
    ("सरकार ने फिर झूठ बोला", 0),
    ("इस फिल्म ने मेरा समय बर्बाद किया", 0),
    ("महंगाई बहुत बढ़ गई है, जनता परेशान है", 0),
    ("ये नेता सिर्फ वोट के लिए वादे करते हैं", 0),
    ("बहुत दुख हुआ यह सुनकर", 0),
    ("यह पूरी तरह से गलत है", 0),
    ("मैं बहुत निराश हूं इस बात से", 0),
    ("ऑनलाइन ठगी बढ़ती जा रही है", 0),
    ("बिजली फिर से गई, बड़ी परेशानी है", 0),
    ("परीक्षा में फेल हो गया, बहुत बुरा लगा", 0),
    ("ट्रेन लेट हो गई, सब गड़बड़ हो गया", 0),
    # neutral (1)
    ("आज मौसम ठीक-ठाक है", 1),
    ("यह एक साधारण बात है", 1),
    ("हमारे देश में कई भाषाएं बोली जाती हैं", 1),
    ("ऑफिस का काम हो गया", 1),
    ("कल फिर से काम करेंगे", 1),
    ("बाजार में कीमतें बदल रही हैं", 1),
    ("यह आपका फैसला है", 1),
    ("बस समय पर आई", 1),
    ("मीटिंग में सब लोग आए थे", 1),
    ("यह रिपोर्ट पढ़नी होगी", 1),
    # positive (2)
    ("बहुत शानदार प्रदर्शन रहा!", 2),
    ("आपने बहुत अच्छा किया, बधाई हो!", 2),
    ("यह खबर सुनकर बहुत खुशी हुई", 2),
    ("हमारी टीम जीत गई! जश्न का माहौल है", 2),
    ("इस फिल्म ने दिल जीत लिया", 2),
    ("नया फोन बहुत जबरदस्त है!", 2),
    ("त्योहार का मौसम आ गया, बहुत मजा आएगा", 2),
    ("यह काम बहुत शानदार तरीके से पूरा हुआ", 2),
    ("बच्चा पैदा हुआ, पूरे घर में खुशी है", 2),
    ("परीक्षा में टॉप किया! माँ-बाप खुश हुए", 2),
]

# Hindi meme/social-media style
HINDI_MEME_SAMPLES = [
    ("Bhai yeh exam toh bilkul bekar tha, kuch nahi aaya", 0),
    ("Modi ji ne phir ek nayi scheme launch ki, dekhte hain kya hota hai", 1),
    ("IPL mein apni team jeet gayi, maja aa gaya!", 2),
    ("Dilli ki garmi mein bahar nikalna mushkil ho gaya", 0),
    ("Yaar yeh meme dekh ke ruk hi nahi paya hans-hans ke", 2),
    ("Train ki seat confirm nahi hui, bahut gussa aa raha hai", 0),
    ("UPSC ki taiyari kar raha hoon, dekhte hain", 1),
    ("Naya budget aaya, aam aadmi ko kya mila?", 1),
    ("Sharma ji ke bete ne IIT crack kiya, kya baat hai!", 2),
    ("Online shopping mein product hi nahi mila, fraud hai yeh", 0),
    ("Cricket mein century maari Virat ne, legend hai!", 2),
    ("Petrol ke daam phir badhe, haaye re haaye", 0),
    ("School mein teacher ne bahut acha samjhaya aaj", 2),
    ("Yeh show acha nahi tha, bakwas plot tha", 0),
    ("Dost ki shaadi mein bahut maza aaya", 2),
    ("Internet band ho gaya, kya karein", 0),
    ("Naya smartphone mast hai bhai, speed ekdum best", 2),
    ("Admission nahi mili, bahut bura laga", 0),
    ("Kal holiday hai, rest karenge", 1),
    ("Exam pass ho gaya, bahut khushi hai", 2),
]


# ─────────────────────────────────────────────────────────────
# SECTION 5: Build expanded DataFrame
# ─────────────────────────────────────────────────────────────
def build_rows(samples, language, source, aug_n=3):
    """Convert (text, sentiment) list into DataFrame rows with augmented variants."""
    rows = []
    for text, sentiment in samples:
        uid = uid_for(text, language)
        img_path = make_synthetic_image(text, sentiment, uid)
        rows.append({
            "image_path": img_path,
            "ocr_text": text,
            "language": language,
            "sentiment": sentiment,
            "offensive": -1,
            "dataset_source": source,
        })
        # Augmented variants
        for i, aug_text in enumerate(augment_text(text, language, aug_n)):
            auid = uid_for(aug_text, language + str(i))
            aimg = make_synthetic_image(aug_text, sentiment, auid)
            rows.append({
                "image_path": aimg,
                "ocr_text": aug_text,
                "language": language,
                "sentiment": sentiment,
                "offensive": -1,
                "dataset_source": source + "_aug",
            })
    return rows


def augment_existing(df: pd.DataFrame, n_per_sample: int = 2) -> pd.DataFrame:
    """Augment existing Hinglish and Bengali training rows."""
    print(f"Augmenting {len(df)} existing samples (n={n_per_sample} each)...")
    new_rows = []
    for _, row in df.iterrows():
        lang = row["language"]
        if lang not in ("hinglish", "bengali"):
            continue
        for i, aug_text in enumerate(augment_text(row["ocr_text"], lang, n_per_sample)):
            uid = uid_for(aug_text, lang + str(i) + row["ocr_text"][:10])
            img_path = make_synthetic_image(aug_text, int(row["sentiment"]), uid)
            new_rows.append({
                "image_path": img_path,
                "ocr_text": aug_text,
                "language": lang,
                "sentiment": int(row["sentiment"]),
                "offensive": int(row["offensive"]),
                "dataset_source": row["dataset_source"] + "_aug",
            })
    return pd.DataFrame(new_rows)


# ─────────────────────────────────────────────────────────────
# SECTION 6: Use more of the full Memotion 3.0 CSV
# ─────────────────────────────────────────────────────────────
def load_extra_memotion(already_used_texts: set, max_extra: int = 5000) -> pd.DataFrame:
    """Load up to max_extra unused rows from the full Memotion 3.0 CSV."""
    raw_csv = DATA_RAW / "memotion_3.0" / "memotion_labels.csv"
    if not raw_csv.exists():
        print("  Memotion 3.0 raw CSV not found, skipping.")
        return pd.DataFrame()

    SENTIMENT_MAP = {
        "positive": 2, "negative": 0, "neutral": 1,
        "very_positive": 2, "very_negative": 0,
    }
    OFFENSIVE_MAP = {
        "not_offensive": 0, "slight": 1, "very_offensive": 1, "hateful_offensive": 1,
        "0": 0, "1": 1,
    }

    raw = pd.read_csv(str(raw_csv))
    # Standardise column names (Memotion 3 raw has: image_name, text, sentiment, offensive, ...)
    col_map = {}
    for c in raw.columns:
        lc = c.lower().strip()
        if lc in ("image_name", "image"): col_map[c] = "image_path"
        elif lc in ("text", "ocr_text", "caption"): col_map[c] = "ocr_text"
        elif lc == "sentiment": col_map[c] = "sentiment"
        elif lc == "offensive": col_map[c] = "offensive"
    raw = raw.rename(columns=col_map)

    if "ocr_text" not in raw.columns or "sentiment" not in raw.columns:
        print(f"  Unexpected columns: {list(raw.columns)}. Skipping extra Memotion.")
        return pd.DataFrame()

    raw = raw.dropna(subset=["ocr_text", "sentiment"])
    raw["sentiment_str"] = raw["sentiment"].astype(str).str.strip().str.lower()
    raw["sentiment"] = raw["sentiment_str"].map(SENTIMENT_MAP)
    raw = raw.dropna(subset=["sentiment"])
    raw["sentiment"] = raw["sentiment"].astype(int)

    if "offensive" in raw.columns:
        raw["offensive_str"] = raw["offensive"].astype(str).str.strip().str.lower()
        raw["offensive"] = raw["offensive_str"].map(OFFENSIVE_MAP).fillna(-1).astype(int)
    else:
        raw["offensive"] = -1

    # Filter to texts NOT already in the processed dataset
    raw = raw[~raw["ocr_text"].isin(already_used_texts)]
    raw = raw.sample(min(max_extra, len(raw)), random_state=42)
    print(f"  Extra Memotion 3.0 rows available: {len(raw)}")

    new_rows = []
    for _, row in raw.iterrows():
        text = str(row["ocr_text"])
        sentiment = int(row["sentiment"])
        uid = uid_for(text, "memotion_extra")
        img_path = make_synthetic_image(text, sentiment, uid)
        new_rows.append({
            "image_path": img_path,
            "ocr_text": text,
            "language": "hinglish",
            "sentiment": sentiment,
            "offensive": int(row.get("offensive", -1)),
            "dataset_source": "memotion_extra",
        })
    return pd.DataFrame(new_rows)


# ─────────────────────────────────────────────────────────────
# SECTION 7: Main pipeline
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("IndicSent-M Dataset Augmentation Pipeline")
    print("=" * 60)

    # Load existing processed data
    existing_dfs = []
    for split in ("train", "val", "test"):
        path = DATA_PROC / f"{split}.csv"
        if path.exists():
            df = pd.read_csv(str(path))
            df["_split"] = split
            existing_dfs.append(df)

    existing = pd.concat(existing_dfs, ignore_index=True)
    print(f"\n[1] Existing samples: {len(existing):,}")
    already_used = set(existing["ocr_text"].dropna().tolist())

    # --- Augment existing Hinglish + Bengali ---
    aug_df = augment_existing(existing[existing["_split"] == "train"].drop(columns=["_split"]), n_per_sample=2)
    print(f"[2] Augmented existing: +{len(aug_df):,}")

    # --- Extra Memotion 3.0 unused rows ---
    extra_memotion = load_extra_memotion(already_used, max_extra=5000)
    print(f"[3] Extra Memotion 3.0: +{len(extra_memotion):,}")

    # --- Telugu synthetic ---
    print("[4] Building Telugu synthetic data...")
    tel_rows = build_rows(TELUGU_SAMPLES + TELUGU_MEME_SAMPLES, "telugu", "telmemood_synt", aug_n=3)
    tel_df = pd.DataFrame(tel_rows)
    print(f"    Telugu rows: +{len(tel_df):,}")

    # --- Hindi synthetic ---
    print("[5] Building Hindi synthetic data...")
    hin_rows = build_rows(HINDI_SAMPLES + HINDI_MEME_SAMPLES, "hindi", "hindi_synt", aug_n=3)
    hin_df = pd.DataFrame(hin_rows)
    print(f"    Hindi rows: +{len(hin_df):,}")

    # --- Combine everything ---
    base = existing.drop(columns=["_split"])
    all_new = pd.concat([aug_df, extra_memotion, tel_df, hin_df], ignore_index=True)
    combined = pd.concat([base, all_new], ignore_index=True)

    # De-duplicate by ocr_text
    before = len(combined)
    combined = combined.drop_duplicates(subset=["ocr_text"])
    print(f"\n[6] Deduplication: {before:,} → {len(combined):,} rows")

    # --- Stratified split ---
    print("[7] Rebuilding stratified train/val/test splits...")
    combined["stratify_key"] = combined["language"].astype(str) + "_" + combined["sentiment"].astype(str)
    min_class = combined["stratify_key"].value_counts().min()

    # Ensure minimum class has enough for stratified split
    if min_class < 3:
        print(f"  Warning: min class size = {min_class}, falling back to random split")
        strat_col = None
    else:
        strat_col = combined["stratify_key"]

    train_val, test = train_test_split(combined, test_size=0.10, random_state=42, stratify=strat_col)
    strat2 = train_val["stratify_key"] if strat_col is not None else None
    train, val = train_test_split(train_val, test_size=0.111, random_state=42, stratify=strat2)  # 0.111*0.9=0.10

    TARGET_COLS = ["image_path", "ocr_text", "language", "sentiment", "offensive", "dataset_source"]

    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        out_path = DATA_PROC / f"{split_name}.csv"
        split_df[TARGET_COLS].to_csv(str(out_path), index=False)
        print(f"  {split_name:5s}: {len(split_df):,} samples → {out_path}")

    # --- Save unified CSV ---
    combined[TARGET_COLS].to_csv(str(DATA_PROC / "unified_multilingual_memes.csv"), index=False)

    print("\n[8] Final distribution:")
    dist = combined.groupby(["language", "sentiment"]).size().reset_index(name="count")
    print(dist.to_string(index=False))

    print("\n[9] Language totals:")
    print(combined["language"].value_counts().to_string())

    print("\n✅ Dataset augmentation complete!")
    print(f"   Total samples: {len(combined):,}")
    print(f"   Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")
    print(f"\n   New languages added: telugu, hindi")
    print(f"   Run setup_and_train.py to retrain the model.")


if __name__ == "__main__":
    main()
