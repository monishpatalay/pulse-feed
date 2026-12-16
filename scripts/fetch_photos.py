"""Give each KuaiRand tag a stand-in photo topic and fetch CC photos for it from Openverse.

KuaiRand tags are anonymous ids, so the topic names are invented; the point is that a tag looks the
same every time, which makes the recommender's tag learning visible ("like dogs -> more dogs").
Writes frontend/lib/photos.json. One-off: run again only to refresh. No API key needed.

    python3 scripts/fetch_photos.py
"""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

N_TAGS = 69
PER_TOPIC = 12
# Anonymous Openverse limit is ~20 requests/min.
PAUSE_S = 3.5

TOPICS = [
    "dog", "cat", "ocean", "mountains", "street food", "city night", "sports car", "forest",
    "desert", "coffee", "skateboard", "guitar", "flowers", "snow", "beach", "bicycle",
    "horse", "birds", "sushi", "neon", "waterfall", "basketball", "soccer", "train",
    "lighthouse", "pizza", "rabbit", "butterfly", "aurora", "surfing", "bakery", "graffiti",
    "lake", "motorcycle", "kitten", "puppy", "sunset", "fireworks", "aquarium", "rainforest",
    "dessert", "camping", "airplane", "farm", "tiger", "panda", "elephant", "owl",
    "architecture", "library", "market", "temple", "bridge", "river", "garden", "festival",
    "dance", "yoga", "skiing", "climbing", "boat", "volcano", "canyon", "fox",
    "penguin", "dolphin", "noodles", "fruit", "stars",
]  # fmt: skip
assert len(TOPICS) == N_TAGS and len(set(TOPICS)) == N_TAGS

API = "https://api.openverse.org/v1/images/"
OUT = Path(__file__).resolve().parents[1] / "frontend" / "lib" / "photos.json"


def search(topic: str) -> list[dict[str, str]]:
    q = urllib.parse.urlencode(
        {"q": topic, "page_size": PER_TOPIC, "aspect_ratio": "tall", "mature": "false"}
    )
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "pulse-feed-demo"})
    with urllib.request.urlopen(req, timeout=30) as r:
        results = json.load(r)["results"]
    return [
        {
            "src": x["thumbnail"],
            "by": x.get("creator") or "unknown",
            "license": f"CC {x['license'].upper()}",
            "page": x.get("foreign_landing_url") or x["url"],
        }
        for x in results
        if x.get("thumbnail")
    ]


def main() -> None:
    tags = []
    for i, topic in enumerate(TOPICS):
        photos = search(topic)
        if not photos:
            raise SystemExit(f"no photos for {topic!r}; pick another topic")
        tags.append({"topic": topic, "photos": photos})
        print(f"{i:2d} {topic:14s} {len(photos)}")
        time.sleep(PAUSE_S)
    OUT.write_text(json.dumps({"source": "Openverse", "tags": tags}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
