"""Vocabulary and four disjoint groups of Google Quick, Draw! categories."""
from concurrent.futures import ThreadPoolExecutor
import time
from fetch import DATA, WORDS, fetch

KNOWN = WORDS + tuple("""
airplane backpack banana bed bird book bus butterfly cactus camera
carrot castle chair clock cloud crown cup elephant eye fish
flower guitar hand hat hammer horse key ladder moon mountain
mushroom pizza rabbit rainbow sailboat shoe snake spider star train
umbrella whale
""".split())
EXPOSURE = tuple("""
ant beach bear bread bucket calculator candle cow crab door duck envelope
fan fence frog grapes helicopter jacket leaf octopus pencil piano spoon tent
""".split())
VALID_UNKNOWN = tuple("basketball bee bridge church dolphin laptop mug onion penguin truck".split())
TEST_UNKNOWN = tuple("barn cake couch giraffe motorbike pear scissors shark snowman violin".split())
assert len(KNOWN) == 50 and len(set(KNOWN + EXPOSURE + VALID_UNKNOWN + TEST_UNKNOWN)) == 94


def retrieve(item):
    word, count = item
    for attempt in range(3):
        try:
            fetch(word, count)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    jobs = [(w, 1000 if w in WORDS else 600) for w in KNOWN]
    jobs += [(w, 150) for w in EXPOSURE]
    jobs += [(w, 60) for w in VALID_UNKNOWN + TEST_UNKNOWN]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(retrieve, jobs))
