"""Decide whether to speak given only the current drawing and prior guesses."""
from dataclasses import dataclass, field

TICK_MS = 500
DEFAULT_SCORE = 0.80


@dataclass
class Guesser:
    threshold: float = DEFAULT_SCORE
    limit: int = 20
    guesses: list = field(default_factory=list, init=False)
    pending: str = field(default="", init=False)
    since: int = field(default=0, init=False)
    last_image: bytes = field(default=b"", init=False, repr=False)
    stopped: bool = field(default=False, init=False)

    def reset_evidence(self):
        # Clear or erase can invalidate the current idea. Keep spent guesses.
        self.pending = ""

    @property
    def floor(self):
        return self.threshold if len(self.guesses) < 2 else max(self.threshold, 0.95)

    def observe(self, ms, image, word, score):
        """One observation per tick. The caller stops the round after success."""
        count = len(self.guesses)
        if (self.stopped or count >= min(20, self.limit) or not image or
                score < self.floor or image == self.last_image or
                any(old["word"] == word for old in self.guesses)):
            self.reset_evidence()
            return None
        if word != self.pending:
            self.pending, self.since = word, ms
            return None
        if ms < 1000 or ms - self.since < TICK_MS:
            return None
        if count and ms - self.guesses[-1]["ms"] < 1500:
            return None
        self.guesses.append(dict(ms=ms, word=word, score=round(score, 4)))
        self.last_image = image
        self.reset_evidence()
        return word
