"""Stream a small sample of Google's raw Quick, Draw! files. No account needed."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

WORDS = ("apple", "bicycle", "car", "cat", "dog", "house", "sun", "tree")
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/raw/"
DATA = Path(__file__).resolve().parent / "data"


def fetch(word, count):
    path = DATA / f"{word}.ndjson"
    if path.exists():
        with path.open() as source:
            if sum(1 for _ in source) >= count:
                print(f"{word} already available")
                return
    seen = set()
    temporary = path.with_suffix(".part")
    with urlopen(BASE + word + ".ndjson", timeout=30) as source, temporary.open("w") as out:
        for line in source:
            row = json.loads(line)
            strokes = row["drawing"]
            if row["key_id"] in seen or row["word"] != word or not strokes:
                continue
            if not all(len(s) == 3 and len(s[0]) == len(s[1]) == len(s[2]) > 0 for s in strokes):
                continue
            if strokes[-1][2][-1] <= 0:
                continue
            seen.add(row["key_id"])
            # Retain difficult drawings too, even when the original game missed them.
            record = {k: row[k] for k in ("key_id", "word", "drawing", "recognized")}
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
            if len(seen) == count:
                break
    if len(seen) != count:
        raise ValueError(f"Only {len(seen)} valid drawings found for {word}")
    temporary.replace(path)
    print(f"{word}  {count} drawings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000, help="drawings per word")
    args = parser.parse_args()
    if args.count < 10:
        parser.error("Use at least 10 drawings per word")
    DATA.mkdir(exist_ok=True)
    for word in WORDS:
        fetch(word, args.count)
