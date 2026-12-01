## Count repeated terms in short maintenance notes

An inbox search can benefit from knowing which words recur across incident descriptions. Here each observation is a short string. RegexpTokenizer keeps contiguous letters as tokens and discards punctuation. FreqDist counts repeated tokens. The result preserves frequency but loses word order, so it is useful for a term summary and insufficient for phrase matching. This example uses no downloaded language models or corpora.

```python
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer

notes = ["Pump noisy; pump warm.", "Valve warm, pipe cold."]
tokenizer = RegexpTokenizer(r"[A-Za-z]+")
terms = [word for note in notes for word in tokenizer.tokenize(note.casefold())]
counts = FreqDist(terms)
assert counts["pump"] == 2
assert counts["warm"] == 2
```

## Find ordered pairs without crossing document boundaries

A bigram preserves adjacent words. Tokenize each maintenance note separately before forming pairs: concatenating the notes would create a spurious transition from the last word of one note to the first word of the next. The resulting frequency table distinguishes a repeated term from a repeated phrase.

```python
from nltk import FreqDist, bigrams
from nltk.tokenize import wordpunct_tokenize

lines = ["valve stuck open", "valve stuck closed"]
pairs = FreqDist(pair for line in lines for pair in bigrams(wordpunct_tokenize(line)))
assert pairs[("valve", "stuck")] == 2
assert pairs[("open", "valve")] == 0
```

These examples count surface forms. They do not assign an entity type to a token, resolve synonyms, or tag parts of speech. Those tasks require separate processing decisions and, for some NLTK components, additional data.
