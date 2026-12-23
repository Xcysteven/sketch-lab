"""Evaluate live guessing rules on recorded Quick, Draw! timestamps."""
import json
from pathlib import Path
import random
from collections import Counter
from statistics import median

import torch

from fetch import DATA, WORDS, fetch
from guess import Guesser, TICK_MS, DEFAULT_SCORE
from sketch import classifier, normalize, render, tensor

HERE = Path(__file__).resolve().parent
UNKNOWN = ("clock", "rabbit", "banana", "motorbike")


def drawings():
    for label, word in enumerate(WORDS + UNKNOWN):
        known = word in WORDS
        if not known:
            fetch(word, 50)
        with (DATA / f"{word}.ndjson").open() as f:
            rows = [json.loads(next(f)) for _ in range(1000 if known else 50)]
        if known:
            # Exactly the 100 pilot test drawings per word. No training examples.
            random.Random(42 + label).shuffle(rows)
        yield from rows[:100 if known else 50]


@torch.inference_mode()
def replay(model, rows):
    frames, rounds = [], []
    for row in rows:
        duration = row["drawing"][-1][2][-1]
        ticks = []
        # Freeze the final canvas for one extra second. The policy never sees duration.
        for ms in range(TICK_MS, duration+1001, TICK_MS):
            ink = render(row["drawing"], min(1, (ms+0.001)/duration))
            image = normalize(ink)
            ticks.append((ms, image.tobytes() if ink.getbbox() else b""))
            frames.append(image)
        rounds.append((row, ticks))
    values, indices = model(tensor(frames)).softmax(1).max(1)
    outputs = iter(zip(indices.tolist(), values.tolist()))
    for row, ticks in rounds:
        trace = []
        for ms, pixels in ticks:
            i, score = next(outputs)
            trace.append((ms, pixels, WORDS[i], score))
        yield row, trace


def play(row, trace, threshold, limit):
    return play_trace(row["key_id"], row["word"], row["drawing"][-1][2][-1],
                      trace, threshold, limit)


def play_trace(key_id, answer, duration, trace, threshold, limit):
    policy = Guesser(threshold, limit)
    for tick in trace:
        guess = policy.observe(*tick)
        if guess == answer:
            policy.stopped = True
            break
    return dict(id=key_id, answer=answer, duration_ms=duration,
                guesses=policy.guesses, solved=policy.stopped)


def summarize(games):
    solved = [g for g in games if g["solved"]]
    lengths = [len(g["guesses"]) for g in games]
    first = [g["guesses"][0]["ms"] for g in games if g["guesses"]]
    return dict(rounds=len(games), solved=len(solved), silent=lengths.count(0),
                correct_by_attempt=dict(Counter(len(g["guesses"]) for g in solved)),
                attempts_per_round=dict(Counter(lengths)), max_attempts=max(lengths),
                mean_attempts=sum(lengths)/len(games), incorrect=sum(lengths)-len(solved),
                median_first_ms=median(first) if first else None,
                solved_before_final_point=sum(g["guesses"][-1]["ms"] < g["duration_ms"] for g in solved))


if __name__ == "__main__":
    torch.set_num_threads(3)
    checkpoint = torch.load(HERE/"pilot/partial.pt", map_location="cpu", weights_only=True)
    assert tuple(checkpoint["words"]) == WORDS
    model = classifier(len(WORDS))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    rules = {"early": (0.60,20), "balanced": (DEFAULT_SCORE,20),
             "two_only": (DEFAULT_SCORE,2), "cautious": (0.95,20)}
    results = {key: [] for key in rules}
    source = list(drawings())
    for i in range(0, len(source), 16):
        for row, trace in replay(model, source[i:i+16]):
            for key, args in rules.items():
                results[key].append(play(row, trace, *args))
    report = {}
    for key, games in results.items():
        report[key] = dict(rule=rules[key], known=summarize([g for g in games if g["answer"] in WORDS]),
                           unknown=summarize([g for g in games if g["answer"] not in WORDS]))
        print(key, report[key])
    (HERE/"replay_results.json").write_text(json.dumps(report, indent=2))
    (HERE/"rounds.jsonl").write_text("".join(json.dumps(g)+"\n" for g in results["balanced"]))
