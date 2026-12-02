"""
Google Play review collector

Collects English user reviews of a curated list of Android apps from the
Google Play Store using the ``google-play-scraper`` library. Every review has
a 1-5 star rating, which is used later as the sentiment label
(1-2 = negative, 4-5 = positive, 3 = neutral), so no manual labelling is needed.

"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, app, reviews
from google_play_scraper.exceptions import NotFoundError

# Configuration

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_CSV = PROJECT_ROOT / "data" / "play_reviews.csv"
APPS_CSV = PROJECT_ROOT / "data" / "apps.csv"

LANG = "en"
COUNTRY = "gb"
PAGE_SIZE = 200  # largest page the Play Store returns per request

APP_IDS = [
    # Social & communication
    "com.whatsapp", "com.instagram.android", "com.facebook.katana",
    "com.zhiliaoapp.musically", "com.twitter.android", "com.snapchat.android",
    "org.telegram.messenger", "com.discord", "com.reddit.frontpage",
    "com.linkedin.android", "com.pinterest", "com.tinder",
    # Music & video
    "com.spotify.music", "com.netflix.mediaclient", "com.google.android.youtube",
    "com.shazam.android", "com.amazon.avod.thirdpartyclient",
    # Shopping & food
    "com.amazon.mShop.android.shopping", "com.ebay.mobile",
    "com.einnovation.temu", "com.alibaba.aliexpresshd", "com.deliveroo.orderapp",
    "com.ubercab.eats",
    # Travel & transport
    "com.ubercab", "com.airbnb.android", "com.booking",
    "com.google.android.apps.maps",
    # Finance
    "com.paypal.android.p2pmobile", "com.revolut.revolut",
    # Productivity & tools
    "com.microsoft.teams", "us.zoom.videomeetings", "com.Slack",
    "com.microsoft.office.outlook", "com.dropbox.android", "com.canva.editor",
    "com.adobe.reader", "com.openai.chatgpt",
    # Education, health & fitness
    "com.duolingo", "com.calm.android", "com.myfitnesspal.android", "com.strava",
    # Games
    "com.king.candycrushsaga", "com.supercell.clashofclans", "com.roblox.client",
    "com.mojang.minecraftpe", "com.nianticlabs.pokemongo",
]

STARS = [1, 2, 3, 4, 5]

# Review fields that are kept. userName and userImage are deliberately dropped.
KEEP_FIELDS = ["reviewId", "content", "score", "thumbsUpCount",
               "reviewCreatedVersion", "at", "appVersion"]

log = logging.getLogger("collector")

# Collection

def with_retries(func, *args, max_retries: int = 5, **kwargs):
    """Call ``func`` and retry with exponential back-off on transient errors."""
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except NotFoundError:
            raise
        except Exception as e:  
            wait = 2 ** attempt * 5
            log.warning("    %s: %s - retrying in %ss", func.__name__, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"{func.__name__} failed after {max_retries} attempts")


def fetch_app_info(app_id: str) -> dict | None:
    """Return title and category of an app, or None if it does not exist."""
    try:
        info = with_retries(app, app_id, lang=LANG, country=COUNTRY)
    except NotFoundError:
        return None
    return {"app_id": app_id, "app_name": info.get("title"),
            "category": info.get("genre"), "overall_score": info.get("score")}


def fetch_reviews(app_id: str, star: int, limit: int, delay: float) -> list[dict]:
    """Page through the newest reviews of one app with one star rating."""
    collected: list[dict] = []
    token = None
    while len(collected) < limit:
        count = min(PAGE_SIZE, limit - len(collected))
        if token is None:
            page, token = with_retries(reviews, app_id, lang=LANG, country=COUNTRY,
                                       sort=Sort.NEWEST, count=count,
                                       filter_score_with=star)
        else:
            page, token = with_retries(reviews, app_id, continuation_token=token)
        if not page:
            break  # no more reviews for this star rating
        for r in page:
            row = {k: r.get(k) for k in KEEP_FIELDS}
            row["at"] = row["at"].isoformat() if row["at"] else None
            row["app_id"] = app_id
            collected.append(row)
        if token is None or getattr(token, "token", None) is None:
            break  # reached the last page
        time.sleep(delay)
    return collected[:limit]


def collect(per_star: int, delay: float) -> None:
    """Collect reviews for every app and star rating, skipping finished files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    apps_info = []
    for i, app_id in enumerate(APP_IDS, 1):
        info = fetch_app_info(app_id)
        if info is None:
            log.warning("[%d/%d] %s not found on Play Store, skipping", i, len(APP_IDS), app_id)
            continue
        apps_info.append(info)
        log.info("[%d/%d] %s (%s)", i, len(APP_IDS), info["app_name"], info["category"])

        for star in STARS:
            out_file = RAW_DIR / f"{app_id}_{star}star.jsonl"
            if out_file.exists():
                log.info("    %d-star: already collected, skipping", star)
                continue
            rows = fetch_reviews(app_id, star, per_star, delay)
            with out_file.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            log.info("    %d-star: %d reviews", star, len(rows))

    pd.DataFrame(apps_info).to_csv(APPS_CSV, index=False)


def merge() -> pd.DataFrame:
    """Merge raw JSONL files into one de-duplicated CSV."""
    frames = [pd.read_json(p, lines=True, dtype={"reviewId": str})
              for p in sorted(RAW_DIR.glob("*.jsonl")) if p.stat().st_size > 0]
    if not frames:
        raise SystemExit("No raw data in data/raw - run the collector first.")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset="reviewId")
    if APPS_CSV.exists():
        df = df.merge(pd.read_csv(APPS_CSV), on="app_id", how="left")
    df.to_csv(OUTPUT_CSV, index=False)

    log.info("Saved %d reviews from %d apps to %s", len(df), df["app_id"].nunique(), OUTPUT_CSV)
    log.info("Reviews per star rating:\n%s", df["score"].value_counts().sort_index().to_string())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Google Play reviews for sentiment analysis.")
    parser.add_argument("--per-star", type=int, default=600,
                        help="max reviews per app per star rating (default 600)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="seconds between page requests (default 0.5)")
    parser.add_argument("--merge-only", action="store_true",
                        help="skip collection, only rebuild data/play_reviews.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not args.merge_only:
        collect(args.per_star, args.delay)
    merge()


if __name__ == "__main__":
    main()
