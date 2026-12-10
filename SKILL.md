---
name: markov-chain
description: Train and sample from Markov chain text models. Use when the user asks to build, train, or generate text with a Markov chain, or needs probabilistic sequence modeling over tokens or characters.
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
