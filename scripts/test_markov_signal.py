import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from markov_signal import MarkovSignal, read_prices, returns


def write_csv(path, prices):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "Close"])
        for i, price in enumerate(prices):
            writer.writerow([i, price])


def prices_from_returns(rets, start=100.0):
    prices = [start]
    for r in rets:
        prices.append(prices[-1] * (1 + r))
    return prices


STEP = 0.01
BIASED_UP = [STEP, STEP, STEP, STEP, -STEP, STEP, STEP, STEP, STEP]
tmp = Path(__file__).parent

prices = prices_from_returns(BIASED_UP)
csv_path = tmp / "_tmp_prices.csv"
write_csv(csv_path, prices)

loaded_prices = read_prices(str(csv_path), "Close")
assert loaded_prices == prices, loaded_prices
assert len(returns(loaded_prices)) == len(BIASED_UP)

model = MarkovSignal(order=2, method="sign")
model.fit(prices)
dist = model.next_distribution()
assert dist is not None
assert abs(sum(dist.values()) - 1.0) < 1e-9, dist
assert set(dist) == {"down", "flat", "up"}

sig = model.signal()
assert sig["probabilities"]["up"] > sig["probabilities"]["down"], sig
assert sig["direction"] == "long", sig
assert sig["state"] == ["up", "up"], sig
assert -1.0 <= sig["score"] <= 1.0 and 0.0 <= sig["confidence"] <= 1.0

neutral = model.signal(threshold=0.99)
assert neutral["direction"] == "flat", neutral

model.save(str(tmp / "_tmp_signal_model.json"))
reloaded = MarkovSignal.load(str(tmp / "_tmp_signal_model.json"))
assert reloaded.signal(threshold=0.05) == sig, "signal model must round-trip"

unseen = model.signal(prices=[100.0, 99.0, 98.0])
assert unseen["direction"] == "flat" and unseen["probabilities"] is None, unseen
assert "unseen" in unseen["note"]
assert unseen["state"] == ["down", "down"], unseen

eps_model = MarkovSignal(order=1, method="sign", eps=0.005)
eps_model.fit(prices_from_returns([0.001, 0.02, -0.001, -0.02, 0.001]))
assert eps_model.label(0.001) == "flat"
assert eps_model.label(0.02) == "up"
assert eps_model.label(-0.02) == "down"
assert eps_model.signal(prices=[100.0, 100.1])["state"] == ["flat"]

wrong_kind = tmp / "_tmp_wrong.json"
wrong_kind.write_text(json.dumps({"kind": "something-else"}), encoding="utf-8")
try:
    MarkovSignal.load(str(wrong_kind))
    raise AssertionError("expected ValueError for wrong model kind")
except ValueError:
    pass

quant = MarkovSignal(order=2, method="quantile", buckets=3)
quant.fit(prices)
assert quant.edges == sorted(quant.edges)
assert len(quant.edges) == 2
qdist = quant.next_distribution()
assert qdist is not None and abs(sum(qdist.values()) - 1.0) < 1e-9
assert set(qdist) == {"q0", "q1", "q2"}
qsig = quant.signal()
assert qsig["direction"] in ("long", "short", "flat")
assert -1.0 <= qsig["score"] <= 1.0

evals = model.evaluate(prices)
assert evals["samples"] > 0 and 0.0 <= evals["accuracy"] <= 1.0, evals

try:
    MarkovSignal(order=2).fit([100.0, 101.0])
    raise AssertionError("expected ValueError for too few prices")
except ValueError:
    pass

try:
    read_prices(str(csv_path), "volume")
    raise AssertionError("expected ValueError for missing column")
except ValueError:
    pass

for path in tmp.glob("_tmp_*"):
    path.unlink()
print("all signal tests passed")
print("signal:", json.dumps(sig))
print("evaluate:", json.dumps(evals))
