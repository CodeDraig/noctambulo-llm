# English hybrid, 8,192 entries

Copy [custom_tokenizer.json](custom_tokenizer.json) to a fresh working
directory before preparing datasets and training a new model. The JSON
is self-contained. See the [training and evaluation report](../../doc/training/hybrid-tokenizer.md)
for the eight training books, 16 reconstruction checks and verb-pair results.

## Optional Gutenberg dictionaries

Both hybrid trainers accept a surface dictionary through `--lexicon`.
The [Gutenberg dictionary](morphology-gutenberg.tsv) preserves the original
analyses and covers additional training spellings. The
[frequency version](morphology-gutenberg-frequency.tsv) keeps all 34,528
entries and adds 506 spellings for which MorphyNet supplied competing
analyses. The default embedded dictionary and existing tokeniser JSON
files stay unchanged.

See the [Gutenberg experiments](../../doc/training/gutenberg-morphology/README.md)
for both dictionary comparisons, the 2,056 verb pairs and reconstruction
checks at all four vocabulary sizes.

To repeat the frequency pass, run the following from the repository root
with the pinned MorphyNet English tables and the same training text.
Choose fresh output paths.

```sh
python3 tools/hybrid/resolve.py "$MORPHYNET_ENG_DIR" \
  tokenizers/english-hybrid/morphology-gutenberg.tsv "$SAMPLE" \
  --decisions decisions.csv > resolved.tsv
```

The resolver counts ASCII letter words case-insensitively in the supplied
training files. For each ambiguous word it adds up the counts of distinct
base spellings supporting each split. Repeated tags for the same base and
split count once. A split needs at least five observations and at least
80% of total support. For example, the training sample contained 9,734
instances of `look` and 13 of `looke`, giving `look|ed`. Weak or close
choices stay unlisted. The rule applies to a spelling across all contexts.

The 5,910-book sample contained 352,079 paragraphs, each followed by a
line feed. Its SHA-256 was
`0bef56ee641532874baa1a70a6d200d0d0aa3d047a7a833475db6dada181b934`.
The optional dictionaries use the same MorphyNet sources and licence
as the original. UniMorph is reserved for evaluation.

## Data credits

The dictionaries and verb-pair data are adaptations under
[Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

* [morphology.tsv](morphology.tsv) filters and aligns
  [MorphyNet English](https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng)
  by Khuyagbaatar Batsuren, Gábor Bella and Fausto Giunchiglia, with
  whole-word exceptions added. The Rust trainer embeds this file.
* [verb-pairs.csv](verb-pairs.csv) selects past and present participle
  spellings from [UniMorph English](https://github.com/unimorph/eng/tree/66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b)
  and adds book counts, BPE and hybrid segmentations, and length comparisons.
  It is used only for evaluation.
