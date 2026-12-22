# Selective 16K compared with Boundary 16K

22 December 2026 · [Packaged tokeniser](../../../../tokenizers/english-hybrid-selective/README.md) · [Corpus counts](summary.csv) · [Vocabulary](per-id.csv) · [Verb pairs](../../../../tokenizers/english-hybrid-selective/verb-pairs.csv) · [16 works](reconstruction.csv)

**Selective increased the share of added-token uses that cover a complete
word, stem or other recognised piece from 61.60% to 79.66%.** The cost on
the same 5,910 books was 2,252,552 additional tokens (+0.48%). Both
tokenisers aligned the same 734 regular verb pairs. The new one put 54
more of those stems into a single token, on balance. Across the wider verb
list, more past forms became shorter than their `-ing` partners.

This experiment fitted tokenisers only. It measures segmentation, compression
and reconstruction. Model quality and tense preferences in generated prose
remain untested.

## What was fixed and what changed

We reused the [original sample](../sample.csv), its per-book checksums,
source order and author labels. The fit used 352,079 paragraphs, or
90,633,191 bytes including line feeds. The 158 validation books, 16 reference
works, verb lists and auxiliary segmentation tables did not enter the new
merge scoring. The inherited [dictionary](../../../../tokenizers/english-hybrid/morphology-gutenberg-frequency.tsv)
already incorporates the original eight books and the Gutenberg sample.

The [trainer](../../../../src/data/hybrid/selective.rs) replays the
frequency-resolved Boundary 8K special tokens, byte alphabet and 7,934
merges. All IDs 0 through 8,191, their order, all 34,961 cuts and the rest
of the encoding configuration matched. The 73 protected spellings have
no forced cuts. BPE can still split them. We also refitted both boundary controls and reproduced
their previous JSONs exactly.

The second half starts from the actual 8K segmentation of each piece.
Each adjacent pair earns the existing frequency weight adjusted for book
and author diversity. The following multipliers were chosen for this run.
They apply per occurrence only when a merge completes that unit.

| Evidence in the fit sample | Weight |
| --- | ---: |
| Complete ASCII word with a byte-level spelling seen in at least two books | 4× |
| Exact dictionary piece shared by at least two distinct lowercased source spellings, including stems and productive affixes | 6× |
| Exact constituent of a closed compound also seen with a single unambiguous hyphen, with both parts independently attested | 6× |
| Other pairs, including intermediate fragments, numbers and punctuation | 1× |

Compound evidence requires ASCII parts of at least two letters and cannot
override a dictionary entry. It adds no runtime cuts. Case and actual
leading spaces are preserved in the tokens. Bonuses do not stack. A pair
needs a combined frequency weight of at least two before bonuses.
At each step the highest score wins, with ties broken by the lower pair
of IDs. Occurrences merge left to right without overlap, then affected
scores are recomputed. The bonuses favour units already close to completion.
An uncommon stem requiring several intermediate merges may lose out.

Three runs with 2, 4 and 6 Rayon threads produced byte-identical JSON.
The [fingerprints and token counts](summary.csv) identify all five
configurations. The initial 8K is the Gutenberg fit, distinct from the
earlier eight-book model’s 8K.

## Where the 8,192 additional entries went

Each occurrence was classified in its surrounding word. The percentages
use only occurrences of IDs 8,192–16,383. A majority ID has **more than
half** its occurrences in that role.

| Role in training text | Boundary majority IDs | Selective majority IDs | Boundary uses | Selective uses | Selective occurrences |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete word | 2,854 | 4,553 | 42.32% | 56.39% | 12,198,565 |
| Stem | 1,084 | 1,729 | 18.46% | 22.48% | 4,862,186 |
| Other morpheme or compound element | 31 | 23 | 0.82% | 0.79% | 171,253 |
| Joined component | 60 | 130 | 2.65% | 3.61% | 780,545 |
| Fragment in a word with a reference analysis | 1,522 | 398 | 15.34% | 6.42% | 1,387,824 |
| Partial word with no usable analysis | 1,732 | 600 | 16.90% | 8.74% | 1,891,371 |
| Number, symbol or byte piece | 260 | 76 | 3.51% | 1.57% | 340,148 |
| No single majority | 649 | 683 | — | — | — |
| **Total** | **8,192** | **8,192** | **100%** | **100%** | **21,631,892** |

- Pooling the first three roles **before** assigning a majority gives
  6,662 Selective IDs versus 4,246 Boundary IDs. An entry can serve both
  as a word and as a stem. Pooling both kinds of partial use gives 1,224
  versus 3,555 majority IDs. Only 262 Selective IDs were always partial,
  down from 1,246. [Combined roles](role-groups.csv)
- Added IDs accounted for 21,631,892 of 472,354,488 Selective training
  tokens (4.58%) versus 23,498,697 of 470,101,936 Boundary tokens (5.00%).
  The first three roles increased in absolute uses from 14,474,874 to
  17,232,004. All added IDs occurred in training. Validation used 8,136
  of 8,192. Its corresponding share rose from 59.85% to 78.76%.
- The two upper halves share 5,232 token spellings. Only two retained
  their upper-half ID. Among the 2,960 entries unique to each choice,
  89.69% of Selective uses and 19.32% of Boundary uses matched the first
  three roles. Validation gave 89.46% and 17.66%. [Membership](membership.csv)

The [per-ID table](per-id.csv) maps matching strings to their other ID.
The [role totals](roles.csv) count individual occurrences, while
[majorities](majorities.csv) groups all uses of each ID under its most
frequent role if it has a majority. [All ID counts](token-counts.csv)
retain the original byte-level spellings.

We reused the Boundary audit’s letter runs, including combining marks
U+0300–U+036F. Runs touching an apostrophe or hyphen linking two letter
runs, or an adjacent number, count separately as joined components.
Names, foreign words and abbreviations can count as whole words.
For a partial run we required the piece to match the exact offset and
length in the word, checking the project dictionary, unambiguous MorphyNet
analyses and the existing literal segmentation reference in that order.
The last table, `eng.word.train.tsv`, had SHA-256
`c8affc34852fd83dd8ab8f9ada076b6e66db9e294fc1970555515ced730d2cc1`.

These are surface analyses. A spelling such as `memorie` can count as a
stem in `memorie|s`. A partial spelling with insufficient evidence may
still be meaningful. The dictionary used in scoring also participates
in the audit, so validation tests transfer to other books using the same
linguistic criteria.

## Verb pairs

Every test form includes one leading space, shown as `␣`. The 744
unchanged-spelling pairs are the subset for which the two strings are
literally the same base plus `ed` and `ing`. Alignment requires separate
endings and identical preceding tokens. One stem token is stricter.

| Tokeniser | Past shorter | Equal | `-ing` shorter | Aligned / 744 | One stem token / 744 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boundary 8K | 482 | 1,517 | 57 | 735 | 408 |
| BPE 16K | 569 | 1,431 | 56 | 89 | 65 |
| Hybrid 16K | 354 | 1,569 | 133 | 500 | 408 |
| Boundary 16K | 500 | 1,507 | 49 | 734 | 581 |
| Selective 16K | 576 | 1,428 | 52 | 734 | 635 |

The three length columns cover all 2,056 pairs. See the [group results](verb-summary.csv).
Of the 147 pairs moving from equal to shorter past, 134 have a base ending
in `e`. For instance, `␣ab|ate|d` became `␣abate|d` while `␣ab|at|ing`
stayed the same. Seventy pairs moved the opposite way.
[All length transitions](verb-length-shifts.csv)

On the unchanged-spelling subset, 62 stems gained a single token and
eight lost it. For example, `␣g|ird|ed` became `␣gird|ed`, while
`␣vanquish|ing` became `␣v|anqu|ish|ing`. The [70 changes](verb-changes.csv)
leave the same [10 exceptions](verb-exceptions.csv) to alignment.
Five lack a separate ending and five have different stem sequences.
For 632 of the 635 single-token stems, the isolated base also used that
same token.

We checked the expected IDs against each lowercase occurrence preceded by
a literal space in running text. Counts include both forms regardless
of their part of speech in context.

| Text | Occurrences | Aligned in both | One stem token, Boundary | One stem token, Selective |
| --- | ---: | ---: | ---: | ---: |
| 16 works | 50,605 | 50,213 | 48,312 (95.47%) | 48,670 (96.18%) |
| 158 validation books | 111,441 | 110,777 | 107,176 (96.17%) | 107,913 (96.83%) |

[All configurations in context](in-context.csv) · [Selective counts by book](in-context-books.csv)

## Reconstruction and checks

All [16 works](reconstruction.csv) passed direct and incremental decoding
on the prepared text (15,238,273 bytes) and original downloads (16,888,189
bytes). The prepared binary datasets passed paragraph-by-paragraph ID
and byte checks. Selective used 3,963,927 tokens on prepared text and
5,081,995 on original downloads. The full training and validation streams
also reconstructed all 5,910 and 158 books respectively, with their original
normalised SHA-256 hashes and paragraph counts. Validation required
9,356,651 tokens versus 9,302,416 (+0.58%).

The [fit instructions and data credits](../../../../tokenizers/english-hybrid-selective/README.md)
cover the exact inputs. To include the book tests, set
`NOCTAMBULO_BOUNDARY_BOOKS` to a directory containing the `text/` and
`raw/` files from [books.py](../../../../tools/hybrid/books.py).
Run from the repository root.

```sh
cargo test --release --locked --bin noctambulo-llm -- data::hybrid tests::boundary_hybrid_defaults
python3 -m unittest discover -s tools/hybrid -v
sha256sum --check --quiet doc/training/gutenberg-morphology/selective/RESULTS.sha256
```
