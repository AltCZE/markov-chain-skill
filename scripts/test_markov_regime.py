import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from markov_regime import MarkovRegime, STATES, matrix_power, stationary_distribution, state_labels, window_returns

tmp = Path(__file__).parent


def growing(rate, days, start=100.0):
    return [start * (1 + rate) ** i for i in range(days)]


UP = growing(0.005, 120)
SIDEWAYS = growing(0.001, 60)

rets = window_returns(UP, 20)
assert len(rets) == 100 and rets[0][0] == 20
assert all(r > 0.05 for _, r in rets)

labels = state_labels(UP, 20, 0.05, -0.05)
assert all(lab == "bull" for _, lab in labels), labels

side_labels = state_labels(SIDEWAYS, 20, 0.05, -0.05)
assert all(lab == "sideways" for _, lab in side_labels), side_labels

model = MarkovRegime()
model.fit(UP)
assert len(model.labels) == 100
assert model.stride == 20
dist = model.next_distribution()
assert dist is not None and abs(sum(dist.values()) - 1.0) < 1e-9, dist
assert set(dist) == set(STATES)
assert dist["bull"] > dist["bear"] + 0.5, dist

sig = model.signal(threshold=0.1)
assert sig["direction"] == "long", sig
assert sig["regime"] == "bull"
assert sig["score"] > 0.1 and 0.0 <= sig["confidence"] <= 1.0
assert sig["probabilities"]["bull"] == sig["confidence"]
assert sig["horizon"] == 1 and sig["confirm"] == 1

assert model.signal(threshold=1.01)["direction"] == "flat"

multi = model.next_distribution(horizon=5)
assert abs(sum(multi.values()) - 1.0) < 1e-9

stationary = model.stationary()
assert abs(sum(stationary.values()) - 1.0) < 1e-6, stationary

model.save(str(tmp / "_tmp_regime_model.json"))
reloaded = MarkovRegime.load(str(tmp / "_tmp_regime_model.json"))
assert reloaded.signal(threshold=0.1) == sig, "regime model must round-trip"

unseen = model.signal(prices=growing(-0.01, 25))
assert unseen["direction"] == "flat" and unseen["probabilities"] is None, unseen
assert "unseen" in unseen["note"]
assert unseen["regime"] == "bear"

confirm_model = MarkovRegime(confirm=10)
confirm_prices = growing(0.01, 40)
confirm_prices += growing(0.001, 40, start=confirm_prices[-1])
confirm_model.fit(confirm_prices + growing(0.01, 8, start=confirm_prices[-1]))
confirmed = confirm_model.signal(threshold=0.1)
assert confirmed["regime"] == "bull", confirmed
assert confirmed["direction"] == "flat" and "unconfirmed" in confirmed["note"], confirmed
assert confirmed["score"] > 0.1

refresh = MarkovRegime()
refresh.fit(UP)
before = refresh.matrix["bull"]["bull"]
refresh.signal(prices=SIDEWAYS)
assert refresh.labels[-1][1] == "sideways"
assert refresh.matrix["bull"]["bull"] == before, "label refresh must not retrain the matrix"

refit = MarkovRegime()
refit.fit(UP)
refit.signal(prices=SIDEWAYS, refit=True)
assert refit.matrix["sideways"]["sideways"] > 0.9, refit.matrix

alpha_model = MarkovRegime(alpha=1.0)
alpha_model.fit(UP)
assert all(v > 0 for row in alpha_model.matrix.values() for v in row.values())

wf_prices = growing(0.005, 80) + growing(-0.005, 80, start=growing(0.005, 80)[-1]) + growing(0.001, 80, start=growing(-0.005, 80)[-1])
wf = MarkovRegime().walk_forward(wf_prices, train_window=200, refit=10)
assert wf["samples"] > 0 and 0.0 <= wf["accuracy"] <= 1.0, wf
assert 0.0 <= wf["baseline_accuracy"] <= 1.0, wf
assert set(wf["mean_forward_return"]) == {"long", "short", "flat"}, wf

wrong_kind = tmp / "_tmp_wrong_regime.json"
wrong_kind.write_text(json.dumps({"kind": "something-else"}), encoding="utf-8")
try:
    MarkovRegime.load(str(wrong_kind))
    raise AssertionError("expected ValueError for wrong model kind")
except ValueError:
    pass

try:
    MarkovRegime(bull_threshold=-0.05, bear_threshold=-0.05)
    raise AssertionError("expected ValueError for inverted thresholds")
except ValueError:
    pass

try:
    MarkovRegime().fit([100.0, 101.0, 102.0])
    raise AssertionError("expected ValueError for too few prices")
except ValueError:
    pass

for path in tmp.glob("_tmp_*"):
    path.unlink()
print("all regime tests passed")
print("signal:", json.dumps(sig))
print("walk_forward:", json.dumps(wf))
