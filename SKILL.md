---
name: markov-chain
description: Train and sample from Markov chain models, and generate trading signals from price data. Use when the user asks to build, train, or generate text with a Markov chain, needs a Markov-chain trading signal indicator (long/short/flat with probabilities), or wants a bull/bear/sideways market regime model with transition-matrix probabilities and walk-forward backtesting for integration into a trading system.
---

# Markov Chain Skill

Train an order-k Markov chain on text and generate new text from it. No third-party dependencies.

## Train and generate in one step

```bash
python scripts/markov_chain.py train corpus.txt --order 2 --save model.json
python scripts/markov_chain.py generate model.json --length 200 --temperature 0.8
```

## Use as a library

```python
import sys
sys.path.insert(0, "scripts")
from markov_chain import MarkovChain

chain = MarkovChain(order=2)
chain.train("the quick brown fox jumps over the lazy dog")
print(chain.generate(length=50, temperature=0.9))
chain.save("model.json")

loaded = MarkovChain.load("model.json")
```

## Parameters

- `--order k`: context length of the chain (default 2). Higher order means output closer to the training text; order 1 gives more variety.
- `--temperature t`: sampling sharpness (default 1.0). Below 1 favors likely continuations, above 1 increases randomness, 0 picks the most likely token deterministically.
- `--seed n`: fix the RNG seed for reproducible output.
- Tokenization is word-based by default; pass `--unit char` for character-level models, which need smaller orders (1-3).

## Notes

- Models serialize to plain JSON (states, transitions, counts) and round-trip losslessly.
- Generation stops gracefully at end-of-sequence when the training corpus ends sentences; otherwise it emits exactly `--length` tokens.
- Deterministic given the same `--seed`, `--order`, and corpus.

# Trading Signal Indicator

`scripts/markov_signal.py` adapts the chain into a trading signal indicator over price returns. It discretizes returns into states, learns the transition distribution, and emits a directional signal as JSON — a stable contract for a wider trading system. No third-party dependencies.

## How it works

1. Compute returns `r_t = (p_t - p_{t-1}) / p_{t-1}` from close prices.
2. Map each return to a state:
   - `--method sign` (default): `up` / `flat` / `down`, with `--eps` as the dead band (e.g. `--eps 0.001` treats moves within 0.1% as `flat`).
   - `--method quantile --buckets N`: return magnitude buckets `q0..q{N-1}`, edges learned from the data (bucket 0 = biggest down moves).
3. Train an order-k chain on the state sequence; the last k states form the current market regime.
4. The signal scores the next-state distribution: `p(up) - p(down)` for the sign method, or the expectation of the bucket direction for quantiles, giving `score` in [-1, 1].

## CLI

```bash
python scripts/markov_signal.py train ohlc.csv --column close --order 2 --method sign --eps 0.001 --save signal_model.json
python scripts/markov_signal.py signal signal_model.json --prices latest.csv --threshold 0.1
python scripts/markov_signal.py evaluate signal_model.json ohlc.csv
```

- `--column` selects the price column (case-insensitive; defaults to `close`). CSV must have a header row.
- `--threshold t`: `|score| >= t` yields `long`/`short`, anything between is `flat`. Tune it to control how often the indicator abstains.
- `evaluate` reports in-sample state-prediction accuracy; use it as a sanity check, not a performance forecast.

## Signal output (integration contract)

`signal` prints exactly one JSON object:

```json
{
  "direction": "long",
  "score": 0.6,
  "confidence": 0.8,
  "probabilities": {"down": 0.2, "flat": 0.0, "up": 0.8},
  "state": ["up", "up"],
  "threshold": 0.05
}
```

- `direction`: `long`, `short`, or `flat` — the system-facing decision field.
- `score`: directional edge in [-1, 1]; usable as a continuous sizing weight.
- `confidence`: max next-state probability; use to gate entries (e.g. require >= 0.6).
- `probabilities`: full next-state distribution for downstream risk logic.
- `state`: the current regime (last k labels), for logging and regime filters.
- On an unseen state the signal is `flat` with `"probabilities": null` and a `note` field — always handle this branch downstream.

## Library use

```python
import sys
sys.path.insert(0, "scripts")
from markov_signal import MarkovSignal

model = MarkovSignal(order=2, method="sign", eps=0.001)
model.fit(historical_prices)          # list of floats, oldest first
sig = model.signal(latest_prices, threshold=0.1)
if sig["direction"] == "long" and sig["confidence"] >= 0.6:
    ...
model.save("signal_model.json")
```

Calling `signal(prices=...)` refreshes the model's stored state, so a saved model tracks the latest regime across invocations.

## Limitations

- The model is memoryless beyond order k, and in-sample `evaluate` accuracy overstates out-of-sample performance; retrain on a rolling window and validate out of sample before risking capital.
- Signals are probabilistic indicators, not advice; position sizing, stops, and risk management belong to the surrounding system.

# Markov Regime Model (Bull / Bear / Sideways)

`scripts/markov_regime.py` implements the quant regime-model workflow: classify every bar into a market regime from its trailing return, learn a regime transition matrix, and emit regime-probability signals. No third-party dependencies.

## How it works

1. Label every bar by its trailing `--window`-day return: `>= --bull-threshold` (default 5%) → `bull`, `<= --bear-threshold` (default -5%) → `bear`, else `sideways`.
2. Count regime transitions into a 3x3 probability matrix, `P(next regime | current regime)`. Transitions are sampled every `--stride` bars, defaulting to the window so trailing windows never overlap — counting every bar (stride 1) measures window autocorrelation, not regime persistence, and inflates the diagonal.
3. Powers of the matrix give multi-day forecasts (`--horizon`); the stationary distribution shows the long-run regime mix, which is where long-horizon forecasts collapse to and stop being informative.
4. Signal: `score = P(bull) - P(bear)` at the horizon. `|score| >= threshold` → `long`/`short`, else `flat`. With `--confirm N`, a signal only fires after the current regime has held N bars, damping whipsaw in choppy zones.

## CLI

```bash
python scripts/markov_regime.py train ohlc.csv --column close --window 20 --save regime_model.json
python scripts/markov_regime.py signal regime_model.json --threshold 0.1
python scripts/markov_regime.py signal regime_model.json --prices latest.csv --confirm 5
python scripts/markov_regime.py stationary regime_model.json
python scripts/markov_regime.py backtest ohlc.csv --train-window 750 --refit 20
```

- `train` fits the matrix and (with `--save`) stores it as JSON; `signal --prices csv` refreshes the current regime from new prices without retraining, and `--refit` retrains on them instead.
- `backtest` runs a causal walk-forward evaluation: refit on a rolling `--train-window` every `--refit` steps, predict the next regime, and report accuracy against a persistence baseline plus mean forward return per direction. Accuracy near the baseline means the matrix adds nothing over "regime continues".

## Signal output (integration contract)

```json
{
  "direction": "long",
  "score": 0.35,
  "confidence": 0.8,
  "probabilities": {"bear": 0.05, "sideways": 0.15, "bull": 0.8},
  "horizon": 1,
  "regime": "bull",
  "threshold": 0.1,
  "confirm": 1
}
```

- `direction`: `long`, `short`, or `flat` — the system-facing decision field.
- `score`: `P(bull) - P(bear)` in [-1, 1]; usable as a continuous sizing weight.
- `confidence`: max regime probability; gate entries on it (e.g. require >= 0.6).
- `regime`: the current raw label; on an unseen regime `probabilities` is `null` and a `note` field explains — always handle that branch downstream.
- With `--confirm`, an unconfirmed regime forces `direction` to `flat` and adds a `note` while `score` still reflects the raw distribution.

## Limitations

- A 3-state price-only transition matrix is a toy regime model, not a hedge-fund system; validate out of sample after fees, spread, and slippage before risking capital.
- Trailing-window labels react with delay: a regime change is only visible after roughly `--window` bars of the new trend, and `--confirm` adds further lag by design.
- Feed the model returns-derived labels (as implemented), not raw prices, or it will confuse scale changes with regime shifts.
