"""Extend an English morphology TSV using only attested alternatives and training text."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re

if __package__:
    from .english import KEEP, relations
else:
    from english import KEEP, relations


def word_counts(files):
    """Use the same case and spelling filter as the original lexicon builder."""
    counts = Counter()
    for path in files:
        with path.open(encoding="utf-8") as source:
            for line in source:
                counts.update(w.lower() for w in re.findall(r"[^\W\d_]+", line) if w.isascii())
    return counts


def read_lexicon(path):
    lexicon = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        word, analysis = line.split("\t")
        if (word in lexicon or not re.fullmatch(r"[a-z]+(?:\|[a-z]+)*", analysis)
                or analysis.replace("|", "") != word):
            raise ValueError(f"Invalid or duplicate morphology for {word!r}")
        lexicon[word] = tuple(analysis.split("|"))
    return lexicon


def choose(scores):
    """Require five observations and at least 80% of all support, including other rivals."""
    winner = max(scores, key=scores.get)
    best = scores[winner]
    if best < 5:
        return None, "too_few"
    if 5 * best < 4 * sum(scores.values()):
        return None, "insufficient_share"
    return winner, "resolved"


def resolve(existing, counts, records):
    # Deduplicate lemma evidence across inflections, POS tags and source tables.
    choices = defaultdict(lambda: defaultdict(set))
    for word, split, lemma in records:
        if word in counts and word not in existing and word not in KEEP:
            choices[word][split].add(lemma.lower())

    added = {}
    audit = []
    for word, options in sorted(choices.items()):
        if len(options) < 2:
            continue
        scores = {pair: sum(counts[lemma] for lemma in lemmas)
                  for pair, lemmas in options.items()}
        winner, reason = choose(scores)
        if winner:
            added[word] = winner
        for split, lemmas in sorted(options.items()):
            audit.append((word, counts[word], "|".join(split), " ".join(sorted(lemmas)),
                          scores[split], sum(scores.values()), int(split == winner), reason))

    # Reuse the frozen analyses of known pieces. Each recursive step shortens the spelling.
    def parts(word):
        if word in existing:
            return existing[word]
        if word not in added:
            return (word,)
        left, right = added[word]
        return parts(left) + parts(right)

    return {**existing, **{w: parts(w) for w in added}}, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("morphynet", type=Path, help="Directory with the pinned MorphyNet tables")
    parser.add_argument("lexicon", type=Path, help="Existing English surface-form TSV")
    parser.add_argument("training", nargs="+", type=Path, help="Training text files")
    parser.add_argument("--decisions", type=Path, help="Write candidate counts to a new CSV")
    args = parser.parse_args()
    existing = read_lexicon(args.lexicon)
    counts = word_counts(args.training)
    result, audit = resolve(existing, counts, relations(args.morphynet, counts))
    if args.decisions:
        with args.decisions.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("word", "hits", "split", "lemmas", "support", "total",
                             "chosen", "decision"))
            writer.writerows(audit)
    for line in args.lexicon.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            print(line)
    print("# Ambiguous MorphyNet splits resolved by training lemma counts (>=5 and >=80%).")
    for word, pieces in sorted(result.items()):
        assert "".join(pieces) == word
        print(word, "|".join(pieces), sep="\t")


if __name__ == "__main__":
    main()
