"""Data loading, SHA-256 verification, Egyptian Arabic text cleaning, deduplication, and splits.

This module prepares both:
1. The primary dataset: 40,000 Egyptian Arabic tweets (Kora & Mohammed, 2019).
2. The external transfer-test dataset: ArSarcasm-v2 ("egypt" dialect, POS/NEG only).

Key design decisions to remember for the presentation:
- Keep negation words (like "مش", "مفيش", "لا") because they flip sentiment.
- Normalize Arabic letter variants and repeated letters so spellings match better.
- Remove conflicting duplicate groups entirely (same cleaned text with opposite labels)
  instead of guessing one label.
- Guarantee zero text-key overlap between train, validation, test, and external sets
  to prevent data leakage.
"""

from pathlib import Path
import hashlib
import re
import unicodedata
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

# Fixed random seed (course code ECE471) so splits are 100% reproducible.
SEED = 471
DATA = Path("data")
OUT = Path("outputs")
BOOK = "40000-Egyptian-tweets.xlsx"

# Official download URLs and expected SHA-256 checksums for integrity verification.
SOURCES = {
    BOOK: (
        "https://dataverse.harvard.edu/api/access/datafile/3444025",
        "3e42b8c70476c0a78df9044dabbef2040580039b3833b9df60a2f1d9637b3bb7",
    ),
    "training_data.csv": (
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/training_data.csv",
        "1da727eb763459f436c4e61f52c6a0bc63d5300af8fcc99b5675ae4616dae04a",
    ),
    "testing_data.csv": (
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/testing_data.csv",
        "0f0a77ba8a4a0a9370846a42a93a63244092f1fb30a909595b70e17e299bcf6c",
    ),
}


def verified_file(name):
    """Return path to a data file, downloading it only if missing, and verify its SHA-256 hash."""
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    url, expected_sha256 = SOURCES[name]

    if path.exists():
        content = path.read_bytes()
    else:
        content = urllib.request.urlopen(url, timeout=90).read()

    # Check SHA-256 so we know the dataset was not corrupted or accidentally modified.
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"Unexpected checksum for {name}. Restore the original file.")

    if not path.exists():
        path.write_bytes(content)
    return path


# --- Arabic normalization rules ---
# Map different forms of Alef, Ya, Heh, and Kaf to one standard form.
# Notice we keep negation words untouched.
FOLD = str.maketrans("أإآٱىیھک", "ااااييهك")

# Remove Arabic diacritics (tashkeel), tatweel (ـ), and invisible Unicode direction marks.
MARKS = re.compile(
    r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed\u200b-\u200f\u202a-\u202e\ufeff]"
)

# Remove URLs and @mentions because they add noise without sentiment signal.
WEB = re.compile(r"https?://\S+|www\.\S+|@[a-zA-Z0-9_]+", re.I)

# Keep Arabic letters only (drops English, numbers, punctuation, emojis).
NON_AR = re.compile(r"[^ء-غف-ي]+")

# Collapse 3+ repeated characters (e.g., "مبسووووط" -> "مبسوط").
# Double letters like "حلوو" are intentionally preserved here for natural spelling;
# see `key()` below for stricter duplicate checking.
STRETCH = re.compile(r"(.)\1{2,}")

# Common Egyptian Arabic negation words used ONLY for error-slice analysis in train.py
# (NOT removed during preprocessing, and NOT used as manual features).
NEGATORS = {"مش", "موش", "مفيش", "مافيش", "ما", "لا", "مبقتش", "محدش", "مليش", "لم", "لن"}


def normalize(text):
    """Clean and standardize an Egyptian Arabic tweet while keeping negation words."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = WEB.sub(" ", text)
    text = MARKS.sub("", text).translate(FOLD)
    text = NON_AR.sub(" ", text).strip()
    return STRETCH.sub(r"\1", text)


def key(text):
    """Build a strict comparison key used ONLY for duplicate and leakage detection.

    Spaces and repeated letters (2+) are collapsed so minor formatting differences
    like "حلو جدا" vs "حلووو جدا" are caught as duplicates.
    """
    return re.sub(r"(.)\1+", r"\1", text.replace(" ", ""))


def unique_text(frame):
    """Drop empty texts, conflicting duplicate groups, and exact/near duplicates.

    Returns:
        clean (DataFrame): Unique, non-conflicting rows.
        audit (dict): Summary counts of what was kept and removed.
    """
    df = frame.copy()
    df["key"] = df["text"].map(key)

    # 1. Remove tweets that became empty after keeping only Arabic letters.
    valid = df.loc[df["key"].str.len() > 0]

    # 2. Find texts that appear with BOTH "positive" and "negative" labels.
    #    We drop the entire conflicting group because the label itself is ambiguous.
    has_conflict = valid.groupby("key")["label"].transform("nunique").gt(1)

    # 3. For non-conflicting duplicates, keep only the first occurrence.
    clean = valid[~has_conflict].drop_duplicates("key", keep="first").copy()

    audit = dict(
        input_rows=len(df),
        empty=int(len(df) - len(valid)),
        conflict_groups=int(valid[has_conflict]["key"].nunique()),
        conflict_rows=int(has_conflict.sum()),
        duplicates=int((~has_conflict).sum() - len(clean)),
        retained=len(clean),
    )
    return clean, audit


def primary():
    """Load, verify, clean, and deduplicate the primary 40k Egyptian tweets dataset."""
    frame = pd.read_excel(verified_file(BOOK), engine="openpyxl")
    # Store physical Excel row number (index starts at 0, row 1 is the header).
    frame["row"] = frame.index + 2

    raw_labels = frame["label"].copy()
    # Fix 7 labels that contain hidden whitespace or invisible Unicode marks.
    frame["label"] = raw_labels.str.replace(r"[\s\u200b-\u200f\ufeff]", "", regex=True).str.lower()
    assert set(frame["label"]) == {"negative", "positive"}

    frame["text"] = frame["review"].map(normalize)
    clean, audit = unique_text(frame)

    audit.update(
        fixed_labels=int((raw_labels != frame["label"]).sum()),
        class_counts=frame["label"].value_counts().to_dict(),
    )
    return clean.reset_index(drop=True), audit


def partition(df):
    """Split the cleaned primary data into stratified 70% train / 15% validation / 15% test.

    Stratification keeps the positive/negative ratio equal across all three splits.
    Assertions verify that zero comparison keys leak between splits.
    """
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    validation, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)

    parts = {"train": train, "validation": validation, "test": test}

    # Sanity checks: every row accounted for, and zero overlap across splits.
    assert sum(len(part) for part in parts.values()) == df["key"].nunique()
    assert len(set(train["key"]) & set(test["key"])) == 0
    assert len(set(validation["key"]) & (set(train["key"]) | set(test["key"]))) == 0
    return parts


def external(exclude):
    """Load ArSarcasm-v2 ("egypt" dialect, POS/NEG only) for external transfer testing.

    Important:
    - Neither training_data.csv nor testing_data.csv is ever used for training or tuning.
    - Neutral tweets are excluded because our model is binary (positive vs. negative).
    - Any text key that overlaps with the primary corpus is excluded.
    """
    frames = []
    for source_name in ("training_data.csv", "testing_data.csv"):
        df = pd.read_csv(verified_file(source_name))
        df["source"] = source_name
        df["row"] = df.index + 2  # 1-based CSV record number (header is row 1)
        frames.append(df.loc[df["dialect"].eq("egypt")])

    regional = pd.concat(frames, ignore_index=True)
    binary = regional[regional["sentiment"].isin(["NEG", "POS"])].copy()
    binary["text"] = binary["tweet"].map(normalize)
    binary["label"] = binary["sentiment"].map({"NEG": "negative", "POS": "positive"})

    clean, audit = unique_text(binary)
    overlaps_primary = clean["key"].isin(exclude)

    audit.update(
        regional=len(regional),
        neutral_excluded=len(regional) - len(binary),
        overlap=int(overlaps_primary.sum()),
        evaluated=int((~overlaps_primary).sum()),
    )
    return clean.loc[~overlaps_primary].copy(), audit
