# English selective hybrid, 16,384 entries

Use [custom_tokenizer.json](custom_tokenizer.json) in a fresh Noctámbulo run
directory. Prepare new datasets for this vocabulary. Keep existing models and
binary datasets paired with their original tokenisers. The packaged JSON is
self-contained and uses Noctámbulo’s `NoctambuloBoundaryV1` pre-tokeniser.

The starting point is the **frequency-resolved Gutenberg Boundary 8K** fit in
[the size sweep](../../doc/training/gutenberg-morphology/frequency/summary.csv).
The separately packaged 8K boundary tokeniser was fitted on the earlier eight
books and has a different vocabulary.

## Fit

Run from the repository root. The sample directory must contain the
`fit/0000` through `fit/5909` files specified in the
[manifest](../../doc/training/gutenberg-morphology/sample.csv).
The [sample notes](../../doc/training/gutenberg-morphology/README.md)
describe the paragraph selection. The wrapper checks each file, supplies
the original per-book author labels, and requires a fresh output path.

```sh
cargo build --release --locked --bin noctambulo-llm
python3 tools/hybrid/fit_selective.py target/release/noctambulo-llm "$SAMPLE_DIRECTORY" "$NEW_JSON"
cmp "$NEW_JSON" tokenizers/english-hybrid-selective/custom_tokenizer.json
```

For a different corpus, use `train-tokenizer --algorithm hybrid-selective`
with separate source paths in `--file` and matching labels in `--authors`.
The size is fixed at 16,384. An alternate `--lexicon` is rejected.
An insufficient number of repeated pairs causes an error before the output
is saved.

The [initial merge table](base-merges.tsv) encodes the two input IDs of
each original merge in rank order. Starting after the two special tokens
and the 256 byte symbols, row 1 produces ID 258 and row 7,934 produces
ID 8,191. Only the second half is fitted. The
[algorithm and measurements](../../doc/training/gutenberg-morphology/selective/README.md)
describe the scoring and the checks against Boundary 16K.

## Data credits

The embedded cuts are the segmented rows of the
[frequency-resolved dictionary](../english-hybrid/morphology-gutenberg-frequency.tsv).
They adapt [MorphyNet English](https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng)
by Khuyagbaatar Batsuren, Gábor Bella and Fausto Giunchiglia through
surface alignment, exceptions and frequency decisions. The
[verb-pair table](verb-pairs.csv) uses the previous audit’s
[UniMorph English](https://github.com/unimorph/eng/tree/66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b)
forms with corpus counts and the two 16K segmentations. Those forms were
used for evaluation only. These adaptations retain
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
