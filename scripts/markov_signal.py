#!/usr/bin/env python3
"""Markov-chain trading signal indicator: discretize price returns into states and emit directional signals."""

import argparse
import csv
import json
import sys
from pathlib import Path

from markov_chain import MarkovChain

SIGN_LABELS = ("down", "flat", "up")


def read_prices(path, column="close"):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        headers = {(h or "").strip().lower(): h for h in (reader.fieldnames or [])}
        if column.lower() not in headers:
            raise ValueError(f"column '{column}' not found, available: {sorted(headers)}")
        key = headers[column.lower()]
        prices = [float(row[key]) for row in reader if (row.get(key) or "").strip()]
    if len(prices) < 2:
        raise ValueError("need at least 2 price rows")
    return prices


def returns(prices):
    return [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))]


class MarkovSignal:
    def __init__(self, order=2, method="sign", eps=0.0, buckets=5):
        if method not in ("sign", "quantile"):
            raise ValueError("method must be 'sign' or 'quantile'")
        if method == "quantile" and buckets < 3:
            raise ValueError("quantile method needs buckets >= 3")
        self.order = order
        self.method = method
        self.eps = abs(eps)
        self.buckets = buckets
        self.labels = list(SIGN_LABELS) if method == "sign" else [f"q{i}" for i in range(buckets)]
        self.edges = None
        self.last_state = []
        self.chain = MarkovChain(order=order, unit="word")

    def label(self, r):
        if self.method == "sign":
            if r < -self.eps:
                return "down"
            if r > self.eps:
                return "up"
            return "flat"
        for i, edge in enumerate(self.edges):
            if r <= edge:
                return f"q{i}"
        return f"q{self.buckets - 1}"

    def fit(self, prices):
        rs = returns(prices)
        if len(rs) < self.order + 1:
            raise ValueError(f"need at least {self.order + 2} prices for order-{self.order}")
        if self.method == "quantile":
            ordered = sorted(rs)
            self.edges = [
                ordered[min(len(ordered) - 1, (k + 1) * len(ordered) // self.buckets)]
                for k in range(self.buckets - 1)
            ]
        tokens = [self.label(r) for r in rs]
        self.last_state = tokens[-self.order:]
        self.chain = MarkovChain(order=self.order, unit="word")
        self.chain.train(" ".join(tokens))

    def next_distribution(self, state=None):
        state = tuple(state if state is not None else self.last_state)
        counts = self.chain.transitions.get(state)
        if not counts:
            return None
        total = sum(counts.values())
        return {label: counts.get(label, 0) / total for label in self.labels}

    def signal(self, prices=None, threshold=0.05):
        if prices is not None:
            rs = returns(prices)
            if len(rs) < self.order:
                raise ValueError(f"need at least {self.order + 1} prices for order-{self.order}")
            self.last_state = [self.label(r) for r in rs[-self.order:]]
        dist = self.next_distribution()
        if dist is None:
            return {
                "direction": "flat",
                "score": 0.0,
                "confidence": 0.0,
                "probabilities": None,
                "state": list(self.last_state),
                "threshold": threshold,
                "note": "unseen state, no historical continuation",
            }
        if self.method == "sign":
            score = dist["up"] - dist["down"]
        else:
            score = sum(
                (2 * i / (self.buckets - 1) - 1) * dist[f"q{i}"]
                for i in range(self.buckets)
            )
        if score >= threshold:
            direction = "long"
        elif score <= -threshold:
            direction = "short"
        else:
            direction = "flat"
        return {
            "direction": direction,
            "score": round(score, 6),
            "confidence": round(max(dist.values()), 6),
            "probabilities": {label: round(dist[label], 6) for label in self.labels},
            "state": list(self.last_state),
            "threshold": threshold,
        }

    def evaluate(self, prices):
        rs = returns(prices)
        tokens = [self.label(r) for r in rs]
        k = self.order
        hits = 0
        total = 0
        for i in range(len(tokens) - k):
            dist = self.next_distribution(tokens[i : i + k])
            if dist is None:
                continue
            predicted = max(self.labels, key=lambda label: dist[label])
            hits += predicted == tokens[i + k]
            total += 1
        accuracy = hits / total if total else 0.0
        return {"samples": total, "hits": hits, "accuracy": round(accuracy, 6)}

    def to_dict(self):
        return {
            "kind": "markov-signal",
            "order": self.order,
            "method": self.method,
            "eps": self.eps,
            "buckets": self.buckets,
            "edges": self.edges,
            "last_state": self.last_state,
            "chain": self.chain.to_dict(),
        }

    @classmethod
    def from_dict(cls, data):
        signal = cls(
            order=data["order"], method=data["method"], eps=data["eps"], buckets=data["buckets"]
        )
        signal.edges = data["edges"]
        signal.last_state = data["last_state"]
        signal.chain = MarkovChain.from_dict(data["chain"])
        return signal

    def save(self, path):
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "markov-signal":
            raise ValueError(f"{path} is not a markov-signal model")
        return cls.from_dict(data)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Markov-chain trading signal indicator over price returns"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="train a signal model on a price CSV")
    train_p.add_argument("data")
    train_p.add_argument("--column", default="close")
    train_p.add_argument("--order", type=int, default=2)
    train_p.add_argument("--method", choices=("sign", "quantile"), default="sign")
    train_p.add_argument("--eps", type=float, default=0.0)
    train_p.add_argument("--buckets", type=int, default=5)
    train_p.add_argument("--save", default="signal_model.json")

    sig_p = sub.add_parser("signal", help="emit a signal from a trained model")
    sig_p.add_argument("model")
    sig_p.add_argument("--prices", default=None, help="optional CSV to refresh the state")
    sig_p.add_argument("--column", default="close")
    sig_p.add_argument("--threshold", type=float, default=0.05)

    eval_p = sub.add_parser("evaluate", help="in-sample state-prediction accuracy")
    eval_p.add_argument("model")
    eval_p.add_argument("data")
    eval_p.add_argument("--column", default="close")

    args = parser.parse_args(argv)

    if args.command == "train":
        prices = read_prices(args.data, args.column)
        model = MarkovSignal(
            order=args.order, method=args.method, eps=args.eps, buckets=args.buckets
        )
        model.fit(prices)
        model.save(args.save)
        print(f"trained order-{args.order} {args.method} signal model, saved to {args.save}")
    elif args.command == "signal":
        model = MarkovSignal.load(args.model)
        prices = read_prices(args.prices, args.column) if args.prices else None
        print(json.dumps(model.signal(prices, threshold=args.threshold), indent=2))
    else:
        model = MarkovSignal.load(args.model)
        prices = read_prices(args.data, args.column)
        print(json.dumps(model.evaluate(prices), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
