#!/usr/bin/env python3
"""Order-k Markov chain for text modeling, with training, sampling, and JSON persistence."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


class MarkovChain:
    def __init__(self, order=2, unit="word"):
        if order < 1:
            raise ValueError("order must be >= 1")
        if unit not in ("word", "char"):
            raise ValueError("unit must be 'word' or 'char'")
        self.order = order
        self.unit = unit
        self.transitions = defaultdict(lambda: defaultdict(int))
        self.starts = []

    def tokenize(self, text):
        if self.unit == "char":
            return list(text)
        return text.split()

    def train(self, text):
        tokens = self.tokenize(text)
        k = self.order
        if len(tokens) < k + 1:
            raise ValueError(
                f"corpus has {len(tokens)} tokens, need at least {k + 1} for order-{k}"
            )
        self.starts.append(tuple(tokens[:k]))
        for i in range(len(tokens) - k):
            state = tuple(tokens[i : i + k])
            self.transitions[state][tokens[i + k]] += 1

    def _pick(self, counts, temperature, rng):
        items = sorted(counts.items())
        if temperature <= 0:
            return max(items, key=lambda kv: kv[1])[0]
        weights = [count ** (1.0 / temperature) for _, count in items]
        return rng.choices([token for token, _ in items], weights=weights, k=1)[0]

    def generate(self, length=100, temperature=1.0, seed=None):
        if not self.transitions:
            raise ValueError("chain has no training data")
        rng = random.Random(seed)
        k = self.order
        state = rng.choice(self.starts) if self.starts else None
        if state is None or state not in self.transitions:
            state = rng.choice(sorted(self.transitions.keys()))
        out = list(state)
        emitted = 0
        while emitted < length:
            counts = self.transitions.get(state)
            if not counts:
                state = rng.choice(self.starts) if self.starts else rng.choice(sorted(self.transitions.keys()))
                out.extend(state)
                emitted += k
                state = tuple(out[-k:])
                continue
            token = self._pick(counts, temperature, rng)
            out.append(token)
            emitted += 1
            state = tuple(out[-k:])
        if self.unit == "word":
            return " ".join(out)
        return "".join(out)

    def to_dict(self):
        return {
            "order": self.order,
            "unit": self.unit,
            "starts": [list(state) for state in self.starts],
            "transitions": {
                (" ".join(state) if self.unit == "word" else "".join(state)): dict(nexts)
                for state, nexts in self.transitions.items()
            },
        }

    @classmethod
    def from_dict(cls, data):
        chain = cls(order=data["order"], unit=data["unit"])
        chain.starts = [tuple(state) for state in data["starts"]]
        for state_str, nexts in data["transitions"].items():
            state = tuple(state_str.split()) if chain.unit == "word" else tuple(state_str)
            chain.transitions[state] = defaultdict(int, nexts)
        return chain

    def save(self, path):
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and sample from a Markov chain")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="train a chain on a text file and save it")
    train_p.add_argument("corpus")
    train_p.add_argument("--order", type=int, default=2)
    train_p.add_argument("--unit", choices=("word", "char"), default="word")
    train_p.add_argument("--save", default="model.json")

    gen_p = sub.add_parser("generate", help="generate text from a saved model")
    gen_p.add_argument("model")
    gen_p.add_argument("--length", type=int, default=100)
    gen_p.add_argument("--temperature", type=float, default=1.0)
    gen_p.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(argv)

    if args.command == "train":
        text = Path(args.corpus).read_text(encoding="utf-8")
        chain = MarkovChain(order=args.order, unit=args.unit)
        chain.train(text)
        chain.save(args.save)
        print(f"trained order-{args.order} {args.unit}-level chain, saved to {args.save}")
    else:
        chain = MarkovChain.load(args.model)
        print(chain.generate(length=args.length, temperature=args.temperature, seed=args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
