# English boundary-only hybrid at 8,192 entries

Enforcing the lexicon’s morpheme boundaries raised the share of verb pairs
with identical stem tokens before `ed` and `ing` from **467/744 (62.8%)**
to **651/744 (87.5%)** among verbs with unchanged stems. All 16 works
reconstructed byte for byte. The
boundary-only version used 0.33% fewer tokens than the original hybrid
and 2.88% more than ordinary BPE on the selected texts.

## What changed

The [packaged tokenizer](../../tokenizers/english-hybrid-boundary/custom_tokenizer.json)
uses the [original hybrid's](hybrid-tokenizer.md) eight training books,
6,186,954 input bytes, author labels and English surface analyses. The
eight books and all 16 test works passed the [original hash checks](../../tools/hybrid/books.py).
The two hybrid JSON files are identical outside `pre_tokenizer`. That
includes all 8,192 IDs, all 7,934 ranked merges, the 256 byte symbols,
end-of-text ID 0, padding ID 1 and the byte decoder.

The [encoder](../../src/data/hybrid/boundary.rs) first splits text into
ordinary byte-level spans. For each recognized English spelling it runs
BPE separately on either side of every recorded cut. The lookup ignores
ASCII case and leaves the original text intact. Any real leading space
stays with the first piece. The JSON stores all 10,504 segmented spellings.
The 72 whole-form exceptions still affect training. Those exceptions and
unlisted spellings use ordinary hybrid merges at encoding time. A piece
may still take several tokens.

For example, the old hybrid encodes ` climbed` as `␣cl | im | bed`.
The cut before `ed` prevents the merge into `bed`, allowing the existing
`␣climb` token to form. That gives `␣climb | ed` in two tokens. The same
mechanism can increase counts elsewhere. Across the 10,504 segmented
spellings tested with a leading space, 4,050 encodings changed. The number
with exactly one token per recorded piece rose from 3,782 to 5,757.

## Verb-pair audit

The [2,056-row CSV](../../tokenizers/english-hybrid-boundary/verb-pairs.csv)
contains all three segmentations and the original occurrence counts.
Reapplying the [UniMorph and spelling filters](hybrid-tokenizer.md#verb-pairs)
yielded 23,755 candidate lemmas and exactly the previous 2,056 pairs, with
every earlier count and segmentation reproduced. Each form was encoded
with one literal leading space and decoded back to the original bytes.
Each lemma has equal weight. The CSV uses `␣` for a space and `|` between tokens.

### Unchanged stems

These 744 pairs spell the forms as the literal lemma plus `ed` or `ing`.
The three columns impose increasingly strict conditions.

| Tokenizer | Separate endings in both | Identical stem sequence plus endings | Exactly one stem token plus each ending |
| --- | ---: | ---: | ---: |
| BPE | 150 | 150 | 74 |
| Hybrid | 467 | 467 | 296 |
| Boundary-only hybrid | 655 | 651 | 418 |

Four pairs expose both endings but divide the stem differently. The
lemmas are *butcher*, *repress*, *shower* and *unfold*. The lexicon covers
`un|fold|ing` but lacks *unfolded*, which still encodes as `␣unf | old | ed`.
The boundary rule applies only to listed surface forms.

### Token counts by form

| Selection | Tokenizer | Past shorter | Equal | Participle shorter |
| --- | --- | ---: | ---: | ---: |
| All 2,056 | BPE | 491 | 1,497 | 68 |
| | Hybrid | 530 | 1,405 | 121 |
| | Boundary-only hybrid | 593 | 1,393 | 70 |
| Unchanged stem, 744 | BPE | 181 | 526 | 37 |
| | Hybrid | 111 | 577 | 56 |
| | Boundary-only hybrid | 52 | 687 | 5 |
| Other 1,312 | BPE | 310 | 971 | 31 |
| | Hybrid | 419 | 828 | 65 |
| | Boundary-only hybrid | 541 | 706 | 65 |

The gain of 110 equal-length pairs in the unchanged-stem group was
outweighed by a loss of 122 in the group containing spelling changes and
irregular verbs. For example, *achieved* became `␣achieve | d` while
*achieving* stayed `␣ach | iev | ing`. These measurements describe how
words are encoded. A separate language-model experiment would be needed
to measure grammatical preferences, repetition or bits per byte.

## Reconstruction

All three encoders reproduced each selected work and each complete
download, including wrappers and original line endings, through both
direct and incremental decoding. For each selected text, the application
also prepared and reloaded a binary dataset with fingerprint validation.
The check restored one LF per end-of-text marker and compared every byte.
For these paragraph files a single LF and a single end marker cost the
same number of tokens. All 48 prepared counts matched the direct counts.

| Gutenberg work | BPE | Hybrid | Boundary-only hybrid | Change from hybrid |
| --- | ---: | ---: | ---: | ---: |
| [The Raven](https://www.gutenberg.org/ebooks/17192) | 1,796 | 1,834 | 1,837 | +3 |
| [The Tell-Tale Heart](https://www.gutenberg.org/ebooks/2148) | 2,829 | 3,011 | 2,982 | -29 |
| [The Yellow Wallpaper](https://www.gutenberg.org/ebooks/1952) | 8,255 | 8,554 | 8,537 | -17 |
| [A Christmas Carol](https://www.gutenberg.org/ebooks/46) | 43,709 | 45,150 | 44,981 | -169 |
| [Strange Case of Dr Jekyll and Mr Hyde](https://www.gutenberg.org/ebooks/43) | 35,660 | 37,044 | 36,868 | -176 |
| [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | 39,372 | 41,008 | 40,964 | -44 |
| [Hamlet](https://www.gutenberg.org/ebooks/1524) | 57,089 | 56,598 | 56,606 | +8 |
| [The Great Gatsby](https://www.gutenberg.org/ebooks/64317) | 73,214 | 76,474 | 76,223 | -251 |
| [Frankenstein](https://www.gutenberg.org/ebooks/84) | 100,093 | 105,938 | 105,038 | -900 |
| [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661) | 145,568 | 151,257 | 150,696 | -561 |
| [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342) | 166,278 | 175,632 | 174,625 | -1,007 |
| [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98) | 198,090 | 205,999 | 205,333 | -666 |
| [Moby-Dick](https://www.gutenberg.org/ebooks/2701) | 335,030 | 345,818 | 345,451 | -367 |
| [Les Misérables](https://www.gutenberg.org/ebooks/135) | 870,177 | 898,242 | 894,726 | -3,516 |
| [War and Peace](https://www.gutenberg.org/ebooks/2600) | 844,835 | 884,729 | 881,004 | -3,725 |
| [King James Bible](https://www.gutenberg.org/ebooks/10) | 1,171,246 | 1,187,908 | 1,185,278 | -2,630 |
| **Selected texts, 15,238,273 bytes** | **4,093,241** | **4,225,196** | **4,211,149** | **-14,047** |
| Complete downloads, 16,888,189 bytes | 5,311,740 | 5,418,989 | 5,408,355 | -10,634 |

## Use and compatibility

Copy the [packaged JSON](../../tokenizers/english-hybrid-boundary/custom_tokenizer.json)
into a fresh working directory before running `prepare-dataset` and
`train`. Keep each checkpoint with its original tokenizer. The two hybrids
assign the same IDs to vocabulary entries but may encode the same passage
differently. The boundary variant incorporates its version and sorted
cuts into the v2 dataset fingerprint. Earlier fingerprints remain unchanged.
The loader rejects mismatches in either direction. Legacy v1 datasets lack
a fingerprint. Rebuild them from text before switching tokenizers.

`NoctambuloBoundaryV1` is a Noctámbulo extension. It needs no external
dictionary at runtime. Stock Hugging Face Tokenizers 0.23.1 loaded both
earlier files and rejected this pre-tokenizer. A Noctámbulo GGUF round trip
preserved the cut list, fingerprint, text and token IDs. External GGUF
readers would need to implement the same rule. The existing
[reserved-token behavior](train-tokenizer.md#-special-tokens) still applies.

## Reproduction

From the repository root, set `RAW` to the absolute path of the directory
containing the same 24 Gutenberg downloads, named by numeric ID with a
`.txt` extension. The [original report](hybrid-tokenizer.md#validation-notes)
lists the sources and the commands to rebuild both baselines. These Bash
commands use the same source order and labels.

```bash
set -euo pipefail
cargo build --release --locked
work=$(mktemp -d)
python3 tools/hybrid/books.py "$RAW" "$work/inputs"
ln -s "$RAW" "$work/inputs/raw"
books=$(printf "$work/inputs/books/%s.txt," 1400 1260 174 76 158 345 2554 55)
target/release/noctambulo-llm train-tokenizer --algorithm hybrid-boundary \
  --vocab-size 8192 --file "${books%,}" \
  --authors Dickens,Brontë,Wilde,Twain,Austen,Stoker,Dostoyevsky,Baum \
  --output "$work/custom_tokenizer.json"
cmp "$work/custom_tokenizer.json" tokenizers/english-hybrid-boundary/custom_tokenizer.json
NOCTAMBULO_BOUNDARY_BOOKS="$work/inputs" \
  cargo test --release --locked data::hybrid -- --nocapture --test-threads=1
cargo test --release --locked gguf_roundtrip
```

Without `NOCTAMBULO_BOUNDARY_BOOKS` the tests still check a paragraph
fixture, every packaged surface analysis and both hybrid audit columns.
Supplying the books additionally verifies all 16 original and selected
texts and compares the reloaded IDs of each paragraph with direct encoding.
The full default-feature suite, run with that variable and
`cargo test --release --locked -- --include-ignored --test-threads=1`,
passed all 157 tests. Rebuilding the two earlier tokenizers reproduced
their original SHA-256 hashes. The boundary artifact was identical with
two and six Rayon workers.

| Artifact | SHA-256 |
| --- | --- |
| [Boundary-only JSON](../../tokenizers/english-hybrid-boundary/custom_tokenizer.json) | `d72f54aaabaa25c5e912ab3bf41117cd5df3ed3f8531286db33cd9379d2fa4e7` |
| [Verb audit](../../tokenizers/english-hybrid-boundary/verb-pairs.csv) | `d8b6ed8efaef3e921cbeb27a11e16ef3fd67ca809d917b13c09912b7c33dcbe4` |

[Source versions, adaptations and licenses](../../tokenizers/english-hybrid-boundary/README.md#data-credits)
apply to the embedded MorphyNet data and the UniMorph audit.
