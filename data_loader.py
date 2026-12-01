"""
data_loader.py
---------------
Loaders for the two datasets used in the paper (Sec IV.A), with automatic
download built in.

  - Blog Authorship Corpus  -> victim/attacker author timelines
      Source: http://www.cs.biu.ac.il/~koppel/blogs/blogs.zip
      (this is the ORIGINAL per-author XML corpus -- the HF mirror
      'barilan/blog_authorship_corpus' strips the author ID and can't be
      used to build per-author timelines, so we don't use it here)

  - UCI SMS Spam Collection -> spam/topic-drift injection material
      Source: https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
      (official UCI static download link, dataset id 228)

Both downloads are cached under ~/.cache/easuv_data/ by default so re-runs
don't re-download. If a download fails (no internet, source moved, etc.),
the functions raise a clear error telling you what to do -- they never
silently fall back to synthetic data, so you always know what you actually
evaluated on.
"""

import glob
import os
import random
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List
import pandas as pd

import requests

DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/easuv_data")

BLOG_CORPUS_URL = "http://www.cs.biu.ac.il/~koppel/blogs/blogs.zip"
SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


# ----------------------------------------------------------------------
# Generic download helper
# ----------------------------------------------------------------------

def _download_and_extract(url: str, cache_dir: str, marker_name: str, timeout: int = 120) -> str:
    """
    Downloads `url` into cache_dir (if not already done -- checked via a
    marker file/dir) and extracts it if it's a zip. Returns the extraction
    directory. Raises RuntimeError with a clear message on any failure.
    """
    os.makedirs(cache_dir, exist_ok=True)
    marker_path = os.path.join(cache_dir, marker_name)

    if os.path.exists(marker_path):
        return marker_path  # already downloaded + extracted in a previous run

    zip_path = os.path.join(cache_dir, os.path.basename(url.split("?")[0]))

    try:
        print(f"[download] Fetching {url} ...")
        headers = {"User-Agent": "Mozilla/5.0 (EASUV-reviewer-response-script)"}
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            downloaded = 0
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            print(f"[download] Saved {downloaded / 1e6:.1f} MB to {zip_path}")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Failed to download {url} ({type(e).__name__}: {e}).\n"
            f"This usually means either (a) no internet access from this "
            f"machine, or (b) the source has moved. If (b), search for the "
            f"current URL and pass it via the corresponding --*-url flag, or "
            f"download the file manually and point --blog-dir / --sms-path "
            f"at the local copy instead."
        ) from e

    if zipfile.is_zipfile(zip_path):
        print(f"[download] Extracting {zip_path} ...")
        extract_dir = os.path.join(cache_dir, marker_name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        os.remove(zip_path)  # keep the cache dir lean
        return extract_dir

    # Not a zip -- e.g. some UCI mirrors serve the raw file directly.
    return zip_path


def download_blog_corpus(cache_dir: str = DEFAULT_CACHE_DIR, url: str = BLOG_CORPUS_URL) -> str:
    extract_dir = _download_and_extract(url, cache_dir, marker_name="blogs_extracted")
    xml_dirs = set(
        os.path.dirname(p) for p in glob.glob(os.path.join(extract_dir, "**", "*.xml"), recursive=True)
    )
    if not xml_dirs:
        raise RuntimeError(
            f"Downloaded {url} but found no .xml files under {extract_dir}. "
            f"The archive layout may have changed -- inspect {extract_dir} manually."
        )
    return extract_dir


def download_sms_spam(cache_dir: str = DEFAULT_CACHE_DIR, url: str = SMS_SPAM_URL) -> str:
    extract_dir = _download_and_extract(url, cache_dir, marker_name="sms_spam_extracted")
    candidates = glob.glob(os.path.join(extract_dir, "**", "SMSSpamCollection*"), recursive=True)
    candidates = [c for c in candidates if os.path.isfile(c)]
    if not candidates:
        raise RuntimeError(
            f"Downloaded {url} but couldn't find an 'SMSSpamCollection' file "
            f"under {extract_dir}. Inspect the directory manually -- the file "
            f"may have been renamed in a newer archive version."
        )
    return candidates[0]


# ----------------------------------------------------------------------
# Real loaders (auto-download if no local path is given)
# ----------------------------------------------------------------------

def load_blog_authorship_corpus(
    corpus_dir: str = None,
    min_posts: int = 300,
    min_avg_len: int = 120,
    n_authors: int = 12,
    seed: int = 42,
    cache_dir: str = DEFAULT_CACHE_DIR,
    url: str = BLOG_CORPUS_URL,
) -> Dict[str, List[str]]:
    """
    Load the Blog Authorship Corpus.

    Supports:
      1. Original per-author XML corpus
      2. Kaggle blogtext.csv version

    Filters authors with >= min_posts posts and average post length
    > min_avg_len characters, then randomly selects n_authors.
    """

    if corpus_dir is None:
        corpus_dir = download_blog_corpus(cache_dir=cache_dir, url=url)

    # --------------------------------------------------------------
    # Case 1: Kaggle blogtext.csv
    # --------------------------------------------------------------
    csv_candidates = []

    if os.path.isfile(corpus_dir) and corpus_dir.lower().endswith(".csv"):
        csv_candidates.append(corpus_dir)

    elif os.path.isdir(corpus_dir):
        csv_candidates = glob.glob(
            os.path.join(corpus_dir, "**", "blogtext.csv"),
            recursive=True
        )

    if csv_candidates:
        csv_path = csv_candidates[0]

        print(f"[data] Loading Blog Authorship CSV: {csv_path}")

        df = pd.read_csv(
            csv_path,
            encoding="utf-8",
            on_bad_lines="skip"
        )

        print(f"[data] Loaded {len(df):,} blog posts")
        print(f"[data] Columns: {df.columns.tolist()}")

        required_columns = {"id", "text"}

        if not required_columns.issubset(df.columns):
            raise ValueError(
                f"blogtext.csv must contain columns {required_columns}, "
                f"but found {df.columns.tolist()}"
            )

        # Remove missing/empty posts
        df = df.dropna(subset=["id", "text"]).copy()
        df["text"] = df["text"].astype(str).str.strip()

        df = df[df["text"].str.len() > 0]

        # Preserve chronological order when the date column exists
        if "date" in df.columns:
            df["_date"] = pd.to_datetime(
                df["date"],
                errors="coerce",
                dayfirst=True
            )

            df = df.sort_values(
                ["id", "_date"],
                kind="stable"
            )

        # Group posts by author
        grouped = df.groupby("id", sort=True)["text"].apply(list)

        eligible = {}

        for author_id, posts in grouped.items():

            if len(posts) < min_posts:
                continue

            avg_len = sum(len(p) for p in posts) / len(posts)

            if avg_len <= min_avg_len:
                continue

            # Keep the first 250 chronological posts,
            # matching the original experiment design.
            eligible[str(author_id)] = posts[:250]

        print(
            f"[data] Eligible authors after filtering: "
            f"{len(eligible)}"
        )

        if len(eligible) < n_authors:
            raise ValueError(
                f"Only {len(eligible)} authors met the "
                f">= {min_posts} posts / >{min_avg_len} character "
                f"filter; need {n_authors}."
            )

        rng = random.Random(seed)
        chosen = rng.sample(sorted(eligible.keys()), n_authors)

        print(f"[data] Selected authors: {chosen}")

        return {author: eligible[author] for author in chosen}

    # --------------------------------------------------------------
    # Case 2: Original XML Blog Authorship Corpus
    # --------------------------------------------------------------
    files = glob.glob(
        os.path.join(corpus_dir, "**", "*.xml"),
        recursive=True
    )

    if not files:
        raise FileNotFoundError(
            f"No blogtext.csv or .xml author files found under "
            f"{corpus_dir}."
        )

    eligible = {}

    for path in files:
        try:
            try:
                tree = ET.parse(path)

                posts = [
                    p.text.strip()
                    for p in tree.findall(".//post")
                    if p.text and p.text.strip()
                ]

            except ET.ParseError:
                posts = _lenient_extract_posts(path)

        except (OSError, UnicodeDecodeError):
            continue

        if len(posts) < min_posts:
            continue

        avg_len = sum(len(p) for p in posts) / len(posts)

        if avg_len <= min_avg_len:
            continue

        author_id = os.path.basename(path).split(".")[0]

        eligible[author_id] = posts[:250]

    if len(eligible) < n_authors:
        raise ValueError(
            f"Only {len(eligible)} authors met the "
            f">= {min_posts} posts / >{min_avg_len} char filter "
            f"(out of {len(files)} files scanned); "
            f"need {n_authors}."
        )

    rng = random.Random(seed)
    chosen = rng.sample(sorted(eligible.keys()), n_authors)

    return {author: eligible[author] for author in chosen}


def _lenient_extract_posts(path: str) -> List[str]:
    """Regex-based fallback for the blog corpus's occasionally malformed XML."""
    import re

    with open(path, encoding="latin-1", errors="ignore") as f:
        content = f.read()
    return [m.strip() for m in re.findall(r"<post>(.*?)</post>", content, flags=re.S) if m.strip()]


def load_uci_sms_spam(
    tsv_path: str = None,
    cache_dir: str = DEFAULT_CACHE_DIR,
    url: str = SMS_SPAM_URL,
) -> List[str]:
    """
    If tsv_path is None, downloads and extracts the UCI SMS Spam Collection
    automatically. Otherwise reads the given local 'SMSSpamCollection' file
    (tab-separated: label \\t message). Returns only messages labeled 'spam'.
    """
    if tsv_path is None:
        tsv_path = download_sms_spam(cache_dir=cache_dir, url=url)

    if not os.path.exists(tsv_path):
        raise FileNotFoundError(
            f"{tsv_path} not found. Pass --sms-path explicitly if you have a "
            f"local copy, or check that the auto-download succeeded."
        )
    spam_messages = []
    with open(tsv_path, encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0].strip().lower() == "spam":
                spam_messages.append(parts[1].strip())
    return spam_messages


# ----------------------------------------------------------------------
# Synthetic fallback (schema-compatible, NOT for reported results)
# ----------------------------------------------------------------------

_TOPIC_WORDS = {
    0: ["garden", "recipe", "family", "weekend", "coffee", "novel", "hike"],
    1: ["politics", "election", "policy", "senator", "debate", "vote", "economy"],
    2: ["startup", "code", "server", "deploy", "bug", "release", "api"],
}
_SPAM_WORDS = ["FREE", "WIN", "prize", "urgent", "click", "offer", "cash", "claim", "now!!!"]


def _make_sentence(rng: random.Random, vocab: List[str], length: int) -> str:
    words = [rng.choice(vocab) for _ in range(length)]
    s = " ".join(words)
    if rng.random() < 0.1:
        s = s.upper()
    return s + rng.choice([".", "!", "...", ""])


def load_synthetic_authors(n_authors: int = 12, n_posts: int = 250, seed: int = 42) -> Dict[str, List[str]]:
    rng = random.Random(seed)
    authors = {}
    for i in range(n_authors):
        author_id = f"synuser{1000 + i}"
        topic = i % len(_TOPIC_WORDS)
        vocab = _TOPIC_WORDS[topic] + [f"word{i}_{j}" for j in range(5)]  # per-author idiolect
        length = rng.randint(6, 14)
        posts = [_make_sentence(rng, vocab, length) for _ in range(n_posts)]
        authors[author_id] = posts
    return authors


def load_synthetic_spam(n_messages: int = 200, seed: int = 7) -> List[str]:
    rng = random.Random(seed)
    return [_make_sentence(rng, _SPAM_WORDS, rng.randint(4, 10)) for _ in range(n_messages)]
