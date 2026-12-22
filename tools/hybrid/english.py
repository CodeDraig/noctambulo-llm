"""Build the English surface lexicon from local MorphyNet tables and fit text.

Usage: python3 tools/hybrid/english.py MORPHYNET_ENG_DIR BOOK.txt [...] > lexicon.tsv
Only the training books belong on this command line.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys


HASHES = {
    "eng.inflectional.v1.tsv": "6295cd9a0e72e260298d8d80dc1e512e5d37ea44617dd2df6fbeef02f50bcc3f",
    "eng.derivational.v1.tsv": "5920edacc1888b14464fc5cd96beea0a721221d56d1dc0e49de22f4c7c537c50",
}

# Conservative, productive English affixes. A suffix match alone never
# licenses a split. There must also be a corresponding lexical relation.
PREFIXES = set("anti dis im in ir mis non over pre re sub un under".split())
SUFFIXES = set("able al ed en er est ful hood ing ish ism ist ity less like ly ment ness s ship".split())

# Editorial decisions, made before recursively expanding stems. Prefer intact
# evidence for lexicalized compounds, misleading splits and ambiguous forms.
KEEP = set("""
axes bases business butter butterfly corner depart department indeed instead
leaves lives mean means morning evening number only rather understand until
remember remark return immediate master river letter supper summer happen offer
bitter former resolution refuse inside linen tender flower prayer copper reed
recover recollect recollection recommend report stranger hard hardly news
clothes sometimes towards always besides does seen given driven taken written
eaten forgotten spoken broken chosen grown known fallen shaken hidden
""".split())


def surface_pair(lemma, word, affix, side):
    if side == "prefix":
        if affix in PREFIXES and word == affix + lemma:
            return affix, lemma
    elif side == "suffix" and affix in SUFFIXES and word.endswith(affix):
        stem = word[:-len(affix)]
        # Keep the spelling in the book, even for smiled, happier and running.
        if lemma.endswith("e") and word == lemma + affix[1:] and affix.startswith("e"):
            return lemma, affix[1:]
        if stem == lemma or (lemma.endswith("e") and stem == lemma[:-1]):
            return stem, affix
        if lemma.endswith("y") and stem == lemma[:-1] + "i":
            return stem, affix
        if stem == lemma + lemma[-1] and lemma[-1] not in "aeiou":
            return stem, affix
        if affix == "s" and stem == lemma + "e":
            return lemma, "es"
        if affix == "s" and lemma.endswith("y") and stem == lemma[:-1] + "ie":
            return lemma[:-1], "ies"
    return None


def relations(directory, words):
    """Yield eligible (spelling, surface split, lemma) records, including repeated tags."""
    for name, digest in HASHES.items():
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected MorphyNet revision for {name}")
        for line in data.decode().splitlines():
            row = line.split("\t")
            if len(row) == 4 and "|" in row[3]:
                lemma, word = row[:2]
                affix, side = row[3].split("|")[-1], "suffix"
            elif len(row) == 6:
                lemma, word, _, _, affix, side = row
            else:
                continue
            if len(lemma) < 3 or word not in words or not lemma.isalpha():
                continue
            pair = surface_pair(lemma, word, affix, side)
            if pair and min(map(len, pair)) > 0:
                yield word, pair, lemma


def build(directory, files):
    words = set()
    for path in files:
        words.update(w.lower() for w in re.findall(r"[^\W\d_]+", path.read_text()) if w.isascii())
    choices = defaultdict(set)
    for word, pair, _ in relations(directory, words):
        choices[word].add(pair)

    # Multiple incompatible analyses need a decision in the exception list.
    def parts(word):
        if word in KEEP or len(choices.get(word, ())) != 1:
            return [word]
        left, right = next(iter(choices[word]))
        return parts(left) + parts(right)

    print("# English surface forms derived from MorphyNet (Batsuren et al.)")
    print("# https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng")
    print("# Adapted under CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/")
    for word in sorted(choices.keys() | (KEEP & words)):
        segments = parts(word)
        if len(segments) > 1 or word in KEEP:
            assert "".join(segments) == word
            print(word, "|".join(segments), sep="\t")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    build(Path(sys.argv[1]), map(Path, sys.argv[2:]))
