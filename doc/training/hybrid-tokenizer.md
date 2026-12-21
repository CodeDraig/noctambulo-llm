# English hybrid tokenizer at 8,192 entries

## Problem Framing

Does giving English stems and endings more influence over BPE merges make
past and *-ing* forms more consistent while preserving every byte?

The [hybrid tokenizer](../../tokenizers/english-hybrid/custom_tokenizer.json)
reconstructed **16 of 16 works**. It used **3.22% more tokens** than ordinary
8,192-entry BPE. For verbs with unchanged stems, four times as many pairs
had exactly the same stem token followed by `ed` or `ing`. Across the full
verb list, fewer pairs had equal token counts.

The [boundary-only follow-up](boundary-hybrid.md) reuses this exact
vocabulary and merge order, enforcing surface cuts during encoding.

## Data and Feature Contracts

Both tokenizers saw the same 6,186,954 bytes. The training books, in order,
were *Great Expectations* (1400), *Jane Eyre* (1260), *The Picture of Dorian
Gray* (174), *Adventures of Huckleberry Finn* (76), *Emma* (158), *Dracula*
(345), *Crime and Punishment* (2554) and *The Wonderful Wizard of Oz* (55).
The IDs refer to Project Gutenberg editions. Each book has a different
author, so file and author coverage coincide in this run. No genre labels
were supplied. All 16 evaluation texts were kept out of training and
lexicon construction.

The [lexicon builder](../../tools/hybrid/english.py) uses two English
[MorphyNet tables](https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng)
by Khuyagbaatar Batsuren, Gábor Bella and Fausto Giunchiglia, derived from
Wiktionary. It filters by training spelling and productive affixes, aligns
each analysis to the actual letters, and skips conflicting analyses.
The [adapted lexicon](../../tokenizers/english-hybrid/morphology.tsv) contains
10,504 segmented forms and 72 manually selected whole forms, including
`business`, `morning` and `leaves`. The adaptations are shared under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

The [Rust trainer](../../src/data/hybrid.rs) uses the same byte pre-tokenizer
as standard BPE. Its additional rules act only while learning merges.

1. Count each distinct span, preserving case and literal leading spaces.
   For each dimension (files and optionally authors and genres), group hits
   into counts `cᵢ`. Divide the effective number of groups by the available
   groups using `(Σcᵢ)² / (N × Σcᵢ²)`. Average the dimensions to get `D`.
   Each span gets `max(1, round(total × (0.2 + 0.8 × D)))` votes.
2. Look up the lowercase ASCII spelling. Keep the original bytes and
   assign the votes to each surface piece, e.g. `walk|ed`, `smile|d`,
   `tri|ed`. Keep any leading space on the first piece. Unlisted spans
   retain their original spelling. An explicit whole form gets an extra
   half of its vote count, rounded down.
3. Pool identical pieces and add one vote per additional distinct span
   that contributed that piece. Learn byte-level BPE merges with minimum
   frequency two. Both models reserve all 256 byte symbols and two special
   IDs, leaving 7,934 learned merges.

The weights and exception list are experimental choices. An optional
`--lexicon` file extends or overrides the embedded table. Use one row per
lowercase ASCII spelling, a tab, then a segmentation whose pieces concatenate
to the spelling. Repeat the spelling unchanged in column two for a whole
form. Blank lines and lines starting with `#` are ignored.

## Training and Evaluation

### Exact reconstruction

All 16 selected texts passed direct and incremental decoding for both models.
For each text, `prepare-dataset --max-tokens 0` wrote a binary dataset.
The check reloaded it with the tokenizer's vocabulary fingerprint, verified
one end-of-text marker per paragraph and restored each LF. Every byte
matched, and prepared counts equaled direct counts. Both models also
reconstructed all 16 unmodified downloads including their original line
endings and wrappers.

| Work | BPE tokens | Hybrid tokens | Change |
| --- | ---: | ---: | ---: |
| [The Raven](https://www.gutenberg.org/ebooks/17192) | 1,796 | 1,834 | +2.12% |
| [The Tell-Tale Heart](https://www.gutenberg.org/ebooks/2148) | 2,829 | 3,011 | +6.43% |
| [The Yellow Wallpaper](https://www.gutenberg.org/ebooks/1952) | 8,255 | 8,554 | +3.62% |
| [A Christmas Carol](https://www.gutenberg.org/ebooks/46) | 43,709 | 45,150 | +3.30% |
| [Strange Case of Dr Jekyll and Mr Hyde](https://www.gutenberg.org/ebooks/43) | 35,660 | 37,044 | +3.88% |
| [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | 39,372 | 41,008 | +4.16% |
| [Hamlet](https://www.gutenberg.org/ebooks/1524) | 57,089 | 56,598 | -0.86% |
| [The Great Gatsby](https://www.gutenberg.org/ebooks/64317) | 73,214 | 76,474 | +4.45% |
| [Frankenstein](https://www.gutenberg.org/ebooks/84) | 100,093 | 105,938 | +5.84% |
| [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661) | 145,568 | 151,257 | +3.91% |
| [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342) | 166,278 | 175,632 | +5.63% |
| [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98) | 198,090 | 205,999 | +3.99% |
| [Moby-Dick](https://www.gutenberg.org/ebooks/2701) | 335,030 | 345,818 | +3.22% |
| [Les Misérables](https://www.gutenberg.org/ebooks/135) | 870,177 | 898,242 | +3.23% |
| [War and Peace](https://www.gutenberg.org/ebooks/2600) | 844,835 | 884,729 | +4.72% |
| [King James Bible](https://www.gutenberg.org/ebooks/10) | 1,171,246 | 1,187,908 | +1.42% |
| **16 selected texts, 15,238,273 bytes** | **4,093,241** | **4,225,196** | **+3.22%** |
| Complete downloads, 16,888,189 bytes | 5,311,740 | 5,418,989 | +2.02% |

### Verb pairs

The [pair-level CSV](../../tokenizers/english-hybrid/verb-pairs.csv)
adapts [UniMorph English](https://github.com/unimorph/eng/tree/66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b)
with filtering, corpus counts and both segmentations. It is shared under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
UniMorph supplied evaluation forms only. The data file `eng` had SHA-256
`20a191cefdc7cad6fa74b00f49d6f658684f17b14541aae372e5a3d5a8c15c67`.

The original audit kept lowercase ASCII lemmas and forms matching `[a-z]+`,
with exactly one distinct `V;PST` and one distinct `V;V.PTCP;PRS` form.
Of 23,755 candidates, 2,056 had both spellings in the evaluation texts
using the Python pattern ` ([a-z]+)(?![^\W\d_])`. Each lemma gets one vote.
Counts are spelling hits, so a hit on *left* can include adjectives and
nouns. Both forms were encoded with a literal leading space and decoded
back to the input bytes. The CSV uses `␣` for that space and `|` between
tokens. All rows of the earlier 1,024 and 8,192 BPE audit reproduced,
including the hit counts.

| Selection | Tokenizer | Past shorter | Same count | *-ing* shorter |
| --- | --- | ---: | ---: | ---: |
| All 2,056 | BPE 1,024 (reference) | 799 | 1,225 | 32 |
| All 2,056 | BPE 8,192 | 491 | 1,497 | 68 |
| All 2,056 | Hybrid 8,192 | 530 | 1,405 | 121 |
| 744 literal `lemma + ed` and `lemma + ing` | BPE 8,192 | 181 | 526 | 37 |
| Same 744 | Hybrid 8,192 | 111 | 577 | 56 |
| Other 1,312 | BPE 8,192 | 310 | 971 | 31 |
| Other 1,312 | Hybrid 8,192 | 419 | 828 | 65 |

Equal length alone can hide mismatched boundaries. In the 744 simple pairs,
**74 BPE pairs** and **296 hybrid pairs** had exactly two tokens in both
forms with the full space-prefixed lemma first and the ending second.
Across all 2,056 pairs, BPE represented both forms with one token in 188
cases. The hybrid did so in two.

| Lemma | BPE past / *-ing* | Hybrid past / *-ing* |
| --- | --- | --- |
| hunt | `␣hunted` / `␣hun\|ting` | `␣hunt\|ed` / `␣hunt\|ing` |
| walk | `␣walked` / `␣walking` | `␣walk\|ed` / `␣walk\|ing` |
| think | `␣thought` / `␣thinking` | `␣thought` / `␣think\|ing` |
| climb | `␣clim\|bed` / `␣clim\|bing` | `␣cl\|im\|bed` / `␣climb\|ing` |
| borrow | `␣borrow\|ed` / `␣borrow\|ing` | `␣borrowed` / `␣borrow\|ing` |

MorphyNet gives both `borrow` and `borrowe` as lemmas for *borrowed*.
The conflicting surface cuts left that form to BPE. Even unambiguous
training cuts are suggestions. The encoder uses global merges, and a
merge learned elsewhere can cross a suggested boundary as in *climbed*.

### Repetition penalty with fixed scores

The [Rust sampler](../../src/generate.rs) received synthetic logits of
4 for `ed`, 3 for `ing` and −30 elsewhere. Temperature was 0.9, top-k 60,
top-p 0.9 and min-p 0.1. The percentages normalize between the two endings.
A separate top-k 1 call checked the greedy choice.

| History | Tokenizer | Penalty 1.0 | Penalty 1.6 |
| --- | --- | --- | --- |
| He smiled. She borrow | BPE | 75.2% `ed`, picks `ed` | 75.2% `ed`, picks `ed` |
| He frowned. She borrow | BPE | 75.2% `ed`, picks `ed` | 36.5% `ed`, picks `ing` |
| He smiled. She borrow | Hybrid | 75.2% `ed`, picks `ed` | 36.5% `ed`, picks `ing` |
| He frowned. She borrow | Hybrid | 75.2% `ed`, picks `ed` | 36.5% `ed`, picks `ing` |

The hybrid exposes `ed` in both histories. The penalty divides the positive
score by 1.6, yielding 2.5. The prefix ends after `␣borrow`, and both
suffixes decode correctly when appended. Encoding the complete hybrid word
*borrowed* in one pass uses a single token. This probe measures only the
next step at that fixed prefix. It cannot establish grammatical preferences
in a trained language model.

## Inference Contract

Use the packaged JSON in a new run directory. With the executable built,
the following commands create an isolated directory for a new model.

```sh
run=$(mktemp -d)
cp tokenizers/english-hybrid/custom_tokenizer.json "$run/"
printf 'New run directory %s\n' "$run"
```

From that directory, run the usual dataset preparation and training
commands. The standard loader, batching, streaming and GGUF paths use the
saved merges directly. No dictionary, labels or Python are needed at
inference. Exact case, Unicode spelling and whitespace are preserved.
The existing [reserved-token rules](train-tokenizer.md)
apply to literal `<|endoftext|>` and `<|padding|>` strings.

## Integration Risks

The two 8,192-entry vocabularies assign different meanings to IDs. Keep
existing checkpoints and binary datasets with their original tokenizer.
Prepare new binaries for the hybrid. A fixed token budget covers less
text on most of these works. Only *Hamlet* became shorter. No throughput
or downstream language quality measurement is implied.

## Recommended Next Step

For a language-model comparison, use matched seeds and text order,
measure bits per byte on fresh works, and compare full continuations
with the penalty disabled and enabled. Track bytes and tokens seen.

## Open Questions

Would a trained model use tenses differently? How much of the result
comes from source weighting versus surface segmentation? This experiment
changes both at once. The 1,312 other pairs combine irregular verbs and
regular verbs with spelling changes.

## Validation Notes

The [original corpus report](tokenizer-coverage.md) records the byte hashes.
To reproduce the experiment, put the 24 original UTF-8 downloads in a
directory named `raw` under a working directory, each named by Gutenberg
ID, e.g. `1400.txt`. Set `RAW` to that directory's absolute path.
[books.py](../../tools/hybrid/books.py) checks the training file and both
evaluation hashes before writing anything. A changed Gutenberg edition
can fail the hash check.

Run the following from the repository root with Bash.

```bash
cargo build --release --locked
cli="$PWD/target/release/noctambulo-llm"
work=$(mktemp -d)
python3 tools/hybrid/books.py "$RAW" "$work/input"
mkdir "$work/bpe" "$work/hybrid"
books=$(printf "$work/input/books/%s.txt," 1400 1260 174 76 158 345 2554 55)
"$cli" train-tokenizer --file "$work/input/fit.txt" --vocab-size 8192 \
  --output "$work/bpe/custom_tokenizer.json"
"$cli" train-tokenizer --algorithm hybrid --vocab-size 8192 \
  --file "${books%,}" --authors Dickens,Brontë,Wilde,Twain,Austen,Stoker,Dostoyevsky,Baum \
  --output "$work/hybrid/custom_tokenizer.json"
cmp "$work/hybrid/custom_tokenizer.json" tokenizers/english-hybrid/custom_tokenizer.json
for model in bpe hybrid; do
  (cd "$work/$model" && for path in "$work/input/text/"*.txt; do
    "$cli" prepare-dataset --file "$path" --output "$(basename "$path" .txt).bin" --max-tokens 0
  done)
done
cargo test --release --locked data::hybrid
cargo test --release --locked gguf_roundtrip_preserves_hybrid
```

The optional lexicon rebuild requires the pinned MorphyNet
`eng.inflectional.v1.tsv` and `eng.derivational.v1.tsv` in `$MORPHYNET`.
The script checks both source hashes.

```bash
python3 tools/hybrid/english.py "$MORPHYNET" "$work/input/fit.txt" > "$work/morphology.tsv"
cmp "$work/morphology.tsv" tokenizers/english-hybrid/morphology.tsv
```

The Rust tests exercise the trainer, check every hybrid segmentation in
the CSV and verify GGUF export and import with a small Flex model.
The full book checks used the application encoder, incremental decoder
and binary reader on the external texts. The release suite passed all
149 tests with `cargo test --release --locked -- --include-ignored --test-threads=1`.

## Handoffs

The default trainer reproduced the original English BPE JSON byte for
byte. The hybrid reproduced identical JSON with 2, 3 and 5 Rayon threads.
Both training runs used the locked Rust `tokenizers` 0.23.2 package.

| Artifact | SHA-256 |
| --- | --- |
| English BPE 8,192 | `3328ea1d4f98422ec82186347329a2505281281e5d1d9dc45c35a61898ad7489` |
| [Hybrid 8,192](../../tokenizers/english-hybrid/custom_tokenizer.json) | `17187bca270eaf88e3a6f957c78af98ffb32c7279675c61339811caad87c53c1` |
| [English lexicon](../../tokenizers/english-hybrid/morphology.tsv) | `c81f175244209b34887e4d5b54cd940ad3c82850630f150db6cfb6418de6b2f3` |
| [Verb audit](../../tokenizers/english-hybrid/verb-pairs.csv) | `165a1e28ce4ba3de50199b70ff5de495b664a29b24482e81a4dbaa3fc5161d01` |
