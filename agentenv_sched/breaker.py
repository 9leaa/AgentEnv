from collections import deque
from time import monotonic


class Breaker:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.history = deque(maxlen=20)
        self.streak = 0
        self.open_until = None

    def available(self):
        return self.open_until is None or self.clock() >= self.open_until

    def record(self, failed):
        if self.open_until is not None:
            if failed:
                self.open_until = self.clock() + 5
                self.streak = 0
            elif self.available():
                self.streak += 1
                if self.streak >= 3:
                    self.history.clear()
                    self.open_until = None
                    self.streak = 0
            return
        self.history.append(failed)
        self.streak = self.streak + 1 if failed else 0
        if self.streak >= 5 or (len(self.history) == 20 and sum(self.history) >= 10):
            self.open_until = self.clock() + 5
            self.streak = 0
