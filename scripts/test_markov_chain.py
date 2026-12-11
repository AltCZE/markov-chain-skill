import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from markov_chain import MarkovChain

CORPUS = "the cat sat on the mat the cat sat on the rug the cat sat on the mat"

chain = MarkovChain(order=2)
chain.train(CORPUS)
out = chain.generate(length=10, seed=42)
vocab = set(CORPUS.split())
assert all(t in vocab for t in out.split()), out
assert len(out.split()) == 12, out

dead_end = MarkovChain(order=2)
dead_end.train("the quick brown fox jumps over the lazy dog the quick brown fox again")
dead_out = dead_end.generate(length=10, seed=42)
assert len(dead_out.split()) >= 12, dead_out
assert all(t in set(CORPUS.split()) | {"quick", "brown", "fox", "jumps", "over", "lazy", "dog", "again"} for t in dead_out.split()), dead_out

a = chain.generate(length=10, seed=42)
assert a == out, "same seed must reproduce output"

chain.save(str(Path(__file__).parent / "_tmp_model.json"))
loaded = MarkovChain.load(str(Path(__file__).parent / "_tmp_model.json"))
assert loaded.generate(length=10, seed=42) == out, "save/load must round-trip"

char_chain = MarkovChain(order=3, unit="char")
char_chain.train("abababab abababab")
char_chain.save(str(Path(__file__).parent / "_tmp_char_model.json"))
char_loaded = MarkovChain.load(str(Path(__file__).parent / "_tmp_char_model.json"))
char_out = char_loaded.generate(length=20, seed=7)
assert char_out[:2] == "ab", char_out
assert all(c in "ab " for c in char_out), char_out

low = chain.generate(length=5, temperature=0.0, seed=1)
high = chain.generate(length=5, temperature=5.0, seed=1)

try:
    MarkovChain(order=2).train("too short")
    raise AssertionError("expected ValueError for short corpus")
except ValueError:
    pass

Path.unlink(Path(__file__).parent / "_tmp_model.json")
Path.unlink(Path(__file__).parent / "_tmp_char_model.json")
print("all tests passed")
print("sample:", out)
print("low-temp sample:", low)
