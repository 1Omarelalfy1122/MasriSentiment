"""Source checks, Egyptian Arabic normalization, duplicate policy and partitions."""
from pathlib import Path
import re
import unicodedata
import hashlib
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 471
DATA = Path("data")
OUT = Path("outputs")
BOOK = "40000-Egyptian-tweets.xlsx"
SOURCES = {
    BOOK: ("https://dataverse.harvard.edu/api/access/datafile/3444025",
           "3e42b8c70476c0a78df9044dabbef2040580039b3833b9df60a2f1d9637b3bb7"),
    "training_data.csv": ("https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/training_data.csv",
                           "1da727eb763459f436c4e61f52c6a0bc63d5300af8fcc99b5675ae4616dae04a"),
    "testing_data.csv": ("https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/testing_data.csv",
                          "0f0a77ba8a4a0a9370846a42a93a63244092f1fb30a909595b70e17e299bcf6c"),
}

def verified_file(name):
    """Only download when the bundled data file is absent."""
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    url, digest = SOURCES[name]
    content = path.read_bytes() if path.exists() else urllib.request.urlopen(url, timeout=90).read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {name}. Restore the original file.")
    if not path.exists():
        path.write_bytes(content)
    return path

# Restrict this particular representation to Arabic letters. Retain negation.
FOLD = str.maketrans("أإآٱىیھک", "ااااييهك")
MARKS = re.compile(r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed\u200b-\u200f\u202a-\u202e\ufeff]")
WEB = re.compile(r"https?://\S+|www\.\S+|@[a-zA-Z0-9_]+", re.I)
NON_AR = re.compile(r"[^ء-غف-ي]+")
STRETCH = re.compile(r"(.)\1{2,}")
NEGATORS = {"مش", "موش", "مفيش", "مافيش", "ما", "لا", "مبقتش", "محدش", "مليش", "لم", "لن"}

def normalize(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = WEB.sub(" ", text)
    text = MARKS.sub("", text).translate(FOLD)
    return STRETCH.sub(r"\1", NON_AR.sub(" ", text).strip())

def key(text):
    # Ignore spacing and doubled letters for duplicate checks only.
    return re.sub(r"(.)\1+", r"\1", text.replace(" ", ""))

def unique_text(frame):
    frame = frame.copy()
    frame["key"] = frame.text.map(key)
    valid = frame.loc[frame.key.str.len() > 0]
    conflict = valid.groupby("key").label.transform("nunique").gt(1)
    clean = valid[~conflict].drop_duplicates("key", keep="first").copy()
    audit = dict(input_rows=len(frame), empty=int(len(frame)-len(valid)),
                 conflict_groups=int(valid[conflict].key.nunique()),
                 conflict_rows=int(conflict.sum()), duplicates=int((~conflict).sum()-len(clean)),
                 retained=len(clean))
    return clean, audit

def primary():
    frame = pd.read_excel(verified_file(BOOK), engine="openpyxl")
    frame["row"] = frame.index + 2  # physical Excel row, after the header
    raw = frame.label.copy()
    frame["label"] = raw.str.replace(r"[\s\u200b-\u200f\ufeff]", "", regex=True).str.lower()
    assert set(frame.label) == {"negative", "positive"}
    frame["text"] = frame.review.map(normalize)
    clean, audit = unique_text(frame)
    audit.update(fixed_labels=int((raw != frame.label).sum()), class_counts=frame.label.value_counts().to_dict())
    return clean.reset_index(drop=True), audit

def partition(df):
    train, rest = train_test_split(df, test_size=.30, stratify=df.label, random_state=SEED)
    dev, test = train_test_split(rest, test_size=.50, stratify=rest.label, random_state=SEED)
    parts = {"train":train, "validation":dev, "test":test}
    assert sum(map(len, parts.values())) == df.key.nunique()
    assert len(set(train.key) & set(test.key)) == 0
    assert len(set(dev.key) & (set(train.key) | set(test.key))) == 0
    return parts

def external(exclude):
    """A separate transfer check. Neither split contributes training or tuning rows."""
    frames = []
    for source in ("training_data.csv", "testing_data.csv"):
        df = pd.read_csv(verified_file(source))
        df["source"] = source
        df["row"] = df.index + 2
        frames.append(df.loc[df.dialect.eq("egypt")])
    frame = pd.concat(frames, ignore_index=True)
    binary = frame[frame.sentiment.isin(["NEG","POS"])].copy()
    binary["text"] = binary.tweet.map(normalize)
    binary["label"] = binary.sentiment.map({"NEG":"negative","POS":"positive"})
    clean, audit = unique_text(binary)
    overlap = clean.key.isin(exclude)
    audit.update(regional=len(frame), neutral_excluded=len(frame)-len(binary),
                 overlap=int(overlap.sum()), evaluated=int((~overlap).sum()))
    return clean.loc[~overlap].copy(), audit
