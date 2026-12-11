#!/usr/bin/env python3
"""Markov regime model: label bull/bear/sideways regimes from trailing returns and emit regime-probability signals."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from markov_signal import read_prices

STATES = ("bear", "sideways", "bull")
STATE_INDEX = {state: i for i, state in enumerate(STATES)}
KIND = "markov-regime-model"


def window_returns(prices, window):
    if window < 2:
        raise ValueError("window must be >= 2")
    return [(i, prices[i] / prices[i - window] - 1.0) for i in range(window, len(prices))]


def state_labels(prices, window, bull_threshold, bear_threshold):
    labels = []
    for i, r in window_returns(prices, window):
        if r >= bull_threshold:
            labels.append((i, "bull"))
        elif r <= bear_threshold:
            labels.append((i, "bear"))
        else:
            labels.append((i, "sideways"))
    return labels


def mat_mul(a, b):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def matrix_power(matrix, n):
    result = [[1.0 if i == j else 0.0 for j in range(len(matrix))] for i in range(len(matrix))]
    base = [row[:] for row in matrix]
    while n > 0:
        if n & 1:
            result = mat_mul(result, base)
        base = mat_mul(base, base)
        n >>= 1
    return result


def stationary_distribution(matrix, tol=1e-13, max_iter=200000):
    current = [row[:] for row in matrix]
    for _ in range(max_iter):
        nxt = mat_mul(current, matrix)
        converged = all(abs(nxt[i][j] - current[i][j]) < tol for i in range(len(matrix)) for j in range(len(matrix)))
        current = nxt
        if converged:
            break
    return current[0]


class MarkovRegime:
    def __init__(self, window=20, bull_threshold=0.05, bear_threshold=-0.05, stride=None, alpha=0.0, confirm=1, horizon=1):
        if window < 2:
            raise ValueError("window must be >= 2")
        if bull_threshold <= bear_threshold:
            raise ValueError("bull_threshold must be greater than bear_threshold")
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if confirm < 1:
            raise ValueError("confirm must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.window = window
        self.bull_threshold = bull_threshold
        self.bear_threshold = bear_threshold
        self.stride = window if stride is None else max(1, int(stride))
        self.alpha = alpha
        self.confirm = confirm
        self.horizon = horizon
        self.labels = []
        self.observed = set()
        self.matrix = {a: {b: 0.0 for b in STATES} for a in STATES}

    def _label_series(self, prices):
        return state_labels(prices, self.window, self.bull_threshold, self.bear_threshold)

    def fit(self, prices):
        labels = self._label_series(prices)
        if len(labels) < 2:
            raise ValueError(f"need at least {self.window + 2} prices")
        self.labels = labels
        self._fit_matrix()

    def _fit_matrix(self):
        counts = {a: {b: self.alpha for b in STATES} for a in STATES}
        for k in range(0, len(self.labels) - 1, self.stride):
            counts[self.labels[k][1]][self.labels[k + 1][1]] += 1.0
        for a in STATES:
            total = sum(counts[a].values())
            if total > 0:
                self.observed.add(a)
            for b in STATES:
                self.matrix[a][b] = counts[a][b] / total if total > 0 else 1.0 / len(STATES)

    def _index_matrix(self):
        return [[self.matrix[a][b] for b in STATES] for a in STATES]

    def next_distribution(self, state=None, horizon=None):
        if state is None:
            state = self.labels[-1][1] if self.labels else None
        if state is None or state not in STATE_INDEX or state not in self.observed:
            return None
        h = self.horizon if horizon is None else horizon
        if h < 1:
            raise ValueError("horizon must be >= 1")
        powered = matrix_power(self._index_matrix(), h)
        row = powered[STATE_INDEX[state]]
        return {s: row[STATE_INDEX[s]] for s in STATES}

    def stationary(self):
        row = stationary_distribution(self._index_matrix())
        return {s: row[STATE_INDEX[s]] for s in STATES}

    def _run_length(self):
        regime = self.labels[-1][1]
        run = 1
        for i in range(len(self.labels) - 2, -1, -1):
            if self.labels[i][1] != regime:
                break
            run += 1
        return run

    def signal(self, prices=None, threshold=0.1, refit=False):
        if prices is not None:
            if refit:
                self.fit(prices)
            else:
                labels = self._label_series(prices)
                if len(labels) < 2:
                    raise ValueError(f"need at least {self.window + 2} prices")
                self.labels = labels
        if not self.labels:
            raise ValueError("model has no labels; fit it or pass prices")
        regime = self.labels[-1][1]
        dist = self.next_distribution(regime, self.horizon)
        result = {
            "direction": "flat",
            "score": 0.0,
            "confidence": 0.0,
            "probabilities": dist,
            "horizon": self.horizon,
            "regime": regime,
            "threshold": threshold,
            "confirm": self.confirm,
        }
        if dist is None:
            result["note"] = "unseen state; no transition data"
            return result
        score = dist["bull"] - dist["bear"]
        direction = "flat"
        if abs(score) >= threshold:
            direction = "long" if score > 0 else "short"
        if direction != "flat" and self.confirm > 1:
            run = self._run_length()
            if run < self.confirm:
                direction = "flat"
                result["note"] = f"regime unconfirmed ({run} bars < confirm {self.confirm})"
        result["direction"] = direction
        result["score"] = score
        result["confidence"] = max(dist.values())
        return result

    def walk_forward(self, prices, train_window=None, refit=20, threshold=0.1):
        labels = self._label_series(prices)
        if len(labels) < 10:
            raise ValueError("need more history for walk-forward evaluation")
        actual_of = {"bull": "long", "bear": "short", "sideways": "flat"}
        samples = hits = baseline_hits = 0
        ret_sums = {"long": 0.0, "short": 0.0, "flat": 0.0}
        ret_counts = {"long": 0, "short": 0, "flat": 0}
        model = None
        last_fit = None
        for k in range(len(labels) - 1):
            i_cur, lab_cur = labels[k]
            i_next, lab_next = labels[k + 1]
            if model is None or k - last_fit >= refit:
                end = i_cur + 1
                start = max(0, end - train_window) if train_window is not None else 0
                if end - start < self.window + 2:
                    continue
                model = MarkovRegime(
                    window=self.window,
                    bull_threshold=self.bull_threshold,
                    bear_threshold=self.bear_threshold,
                    stride=self.stride,
                    alpha=self.alpha,
                    confirm=1,
                    horizon=self.horizon,
                )
                model.fit(prices[start:end])
                last_fit = k
            dist = model.next_distribution(lab_cur)
            if dist is None:
                continue
            score = dist["bull"] - dist["bear"]
            direction = "flat"
            if abs(score) >= threshold:
                direction = "long" if score > 0 else "short"
            samples += 1
            if direction == actual_of[lab_next]:
                hits += 1
            if lab_cur == lab_next:
                baseline_hits += 1
            fwd = prices[i_next] / prices[i_next - 1] - 1.0
            ret_sums[direction] += fwd
            ret_counts[direction] += 1
        if samples == 0:
            raise ValueError("walk-forward produced no samples")
        return {
            "samples": samples,
            "accuracy": hits / samples,
            "baseline_accuracy": baseline_hits / samples,
            "mean_forward_return": {
                d: (ret_sums[d] / ret_counts[d] if ret_counts[d] else None) for d in ret_sums
            },
        }

    def save(self, path):
        payload = {
            "kind": KIND,
            "window": self.window,
            "bull_threshold": self.bull_threshold,
            "bear_threshold": self.bear_threshold,
            "stride": self.stride,
            "alpha": self.alpha,
            "confirm": self.confirm,
            "horizon": self.horizon,
            "matrix": self.matrix,
            "observed": sorted(self.observed),
            "labels": [[i, lab] for i, lab in self.labels],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("kind") != KIND:
            raise ValueError(f"not a {KIND} file: kind={payload.get('kind')!r}")
        model = cls(
            window=payload["window"],
            bull_threshold=payload["bull_threshold"],
            bear_threshold=payload["bear_threshold"],
            stride=payload["stride"],
            alpha=payload["alpha"],
            confirm=payload["confirm"],
            horizon=payload["horizon"],
        )
        model.matrix = payload["matrix"]
        model.observed = set(payload["observed"])
        model.labels = [(int(i), lab) for i, lab in payload["labels"]]
        return model


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="fit the regime model on a price CSV")
    p_train.add_argument("csv")
    p_train.add_argument("--column", default="close")
    p_train.add_argument("--window", type=int, default=20)
    p_train.add_argument("--bull-threshold", type=float, default=0.05)
    p_train.add_argument("--bear-threshold", type=float, default=-0.05)
    p_train.add_argument("--stride", type=int, default=None, help="transition sampling stride; defaults to the window so trailing windows never overlap")
    p_train.add_argument("--alpha", type=float, default=0.0, help="Laplace smoothing added to every transition count")
    p_train.add_argument("--confirm", type=int, default=1, help="bars a new regime must hold before signals fire")
    p_train.add_argument("--horizon", type=int, default=1, help="forecast horizon in bars")
    p_train.add_argument("--save")

    p_signal = sub.add_parser("signal", help="emit a signal from a saved model")
    p_signal.add_argument("model")
    p_signal.add_argument("--prices", help="optional CSV of latest prices; without it the stored labels are used")
    p_signal.add_argument("--column", default="close")
    p_signal.add_argument("--threshold", type=float, default=0.1)
    p_signal.add_argument("--refit", action="store_true", help="retrain the matrix on --prices instead of only refreshing labels")

    p_stat = sub.add_parser("stationary", help="print the stationary regime distribution of a saved model")
    p_stat.add_argument("model")

    p_back = sub.add_parser("backtest", help="walk-forward evaluation on a price CSV")
    p_back.add_argument("csv")
    p_back.add_argument("--column", default="close")
    p_back.add_argument("--window", type=int, default=20)
    p_back.add_argument("--bull-threshold", type=float, default=0.05)
    p_back.add_argument("--bear-threshold", type=float, default=-0.05)
    p_back.add_argument("--stride", type=int, default=None)
    p_back.add_argument("--alpha", type=float, default=0.0)
    p_back.add_argument("--horizon", type=int, default=1)
    p_back.add_argument("--train-window", type=int, default=None, help="rolling training window in bars; default is all prior history")
    p_back.add_argument("--refit", type=int, default=20, help="refit every N label steps")
    p_back.add_argument("--threshold", type=float, default=0.1)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "train":
        prices = read_prices(args.csv, args.column)
        model = MarkovRegime(
            window=args.window,
            bull_threshold=args.bull_threshold,
            bear_threshold=args.bear_threshold,
            stride=args.stride,
            alpha=args.alpha,
            confirm=args.confirm,
            horizon=args.horizon,
        )
        model.fit(prices)
        if args.save:
            model.save(args.save)
        print(json.dumps({
            "labels": len(model.labels),
            "regime": model.labels[-1][1],
            "matrix": model.matrix,
            "saved": args.save,
        }))
    elif args.command == "signal":
        model = MarkovRegime.load(args.model)
        prices = read_prices(args.prices, args.column) if args.prices else None
        print(json.dumps(model.signal(prices, threshold=args.threshold, refit=args.refit)))
    elif args.command == "stationary":
        model = MarkovRegime.load(args.model)
        print(json.dumps(model.stationary()))
    elif args.command == "backtest":
        prices = read_prices(args.csv, args.column)
        model = MarkovRegime(
            window=args.window,
            bull_threshold=args.bull_threshold,
            bear_threshold=args.bear_threshold,
            stride=args.stride,
            alpha=args.alpha,
            horizon=args.horizon,
        )
        print(json.dumps(model.walk_forward(prices, train_window=args.train_window, refit=args.refit, threshold=args.threshold)))


if __name__ == "__main__":
    main()
