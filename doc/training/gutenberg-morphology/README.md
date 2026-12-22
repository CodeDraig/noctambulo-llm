# English morphology on the Gutenberg sample

On 21 December 2026 we compared BPE, hybrid and boundary-only tokenisers
at four vocabulary sizes. With 32,768 entries, the boundary-only tokeniser
**improved from 75.01% to 99.19% alignment** across the audited spellings
in the 16 reference works. The change added 0.34% to the token count on the same
5,910 books. These experiments measured tokenisation. They did not train
or evaluate language models.

Open either interactive report locally after cloning. The CSVs also work
directly on GitHub.

| Comparison | Results | Verb pairs | Reconstruction |
| --- | --- | --- | --- |
| Original dictionary → Gutenberg expansion | [HTML](expanded/comparison.html) · [CSV](expanded/comparison.csv) | [2,056 pairs](expanded/verb-pairs.csv) | [16 works](expanded/reconstruction.csv) |
| Gutenberg expansion → frequency resolution | [HTML](frequency/comparison.html) · [CSV](frequency/comparison.csv) | [2,056 pairs](frequency/verb-pairs.csv) | [16 works](frequency/reconstruction.csv) |

## What changed

For each of the 744 pairs with unchanged spelling, alignment requires
separate `ed` and `ing` tokens and the same sequence of tokens before
them. The stricter one-token measure requires exactly one shared stem
token. Each form starts with one literal space, shown as `␣` in the CSVs.
The full audit also records the relative lengths of all 2,056 pairs.

| Entries | BPE aligned | Hybrid expanded → frequency | Boundary-only original → expanded → frequency | Boundary-only one stem token, expanded → frequency |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 164 | 495 → 512 | 658 → 708 → 735 | 382 → 408 |
| 12,288 | 117 | 477 → 501 | 633 → 700 → 734 | 489 → 521 |
| 16,384 | 89 | 474 → 500 | 615 → 698 → 734 | 544 → 581 |
| 32,768 | 35 | 459 → 491 | 570 → 693 → 733 | 645 → 683 |

At 32,768 entries the boundary-only tokeniser gained 40 aligned pairs
and lost none. Frequently occurring words account for much of the
difference. For example, the earlier tokeniser emitted `␣looked` and
`␣look|ing`. The new one emits `␣look|ed` and `␣look|ing`.
The [pair changes](frequency/verb-shifts.csv) include the individual
gains and losses at the smaller sizes.

| Boundary-only entries | Aligned occurrences in 16 works | Aligned occurrences in 158 validation books | Full training targets after resolution |
| ---: | ---: | ---: | ---: |
| 8,192 | 76.80% → 99.24% | 75.54% → 99.41% | 496,188,666 |
| 12,288 | 75.78% → 99.23% | 74.58% → 99.40% | 479,466,140 |
| 16,384 | 75.29% → 99.23% | 74.49% → 99.40% | 470,101,936 |
| 32,768 | 75.01% → 99.19% | 74.25% → 99.38% | 454,437,638 |

The [weighted audit](frequency/in-context.csv) counts 50,605 lowercase
occurrences preceded by a space in the 16 works and 111,441 in validation.
We checked the token IDs at the matching offsets. Each spelling inherits
the alignment score of its pair. Homographs count too. The results
cannot establish whether a model uses a tense appropriately.

## Inputs and controls

The [edition list](editions.csv) records Project Gutenberg IDs, author
credits, links and normalised book hashes. The 5,910 training books,
158 validation books, [16 reference works and eight original fitting
books](../../../tools/hybrid/books.py) have disjoint IDs.

The [sample manifest](sample.csv) records the book order, author labels,
zero-based starting paragraphs and per-book sample hashes. We took every
twentieth paragraph from that starting point and appended a line feed
after each. The 352,079 paragraphs contain 90,281,112 UTF-8 bytes before
the line feeds. The concatenated sample has SHA-256
`0bef56ee641532874baa1a70a6d200d0d0aa3d047a7a833475db6dada181b934`.
The [genre breakdown](genre.csv) describes the sample. No genre weighting
was applied.

1. The [builder](../../../tools/hybrid/english.py) processed the eight
   original books together with the sample. We kept all 10,576 original
   analyses and added 23,952 new spellings from the sample. The
   [expansion audit](expanded/dictionary.csv) records the joint candidates
   and the 200 earlier analyses retained when candidates differed.
2. The [resolver](../../../tools/hybrid/resolve.py) used only the sample
   to count distinct supporting base spellings for each competing split.
   We required at least five hits and 80% of combined support. Of
   [657 candidates](frequency/candidates.csv), 506 passed, 53 had too
   few hits and 98 fell below 80%. [All votes](frequency/decisions.csv)
   are available. The resulting 35,034 entries include 73 protected forms.
3. At application revision `e594f71e92d576484fb7979fe1ab21411078d45c`,
   each fit used the same sample. BPE received the concatenation. Both
   hybrids received per-title files with 3,925 author labels and the
   corresponding dictionary via `--lexicon`. At each size the two hybrids
   shared merge ranks and IDs. Boundary-only also enforced the surface
   cuts when encoding. Both experiments reproduced the same BPE controls.

The [expanded](expanded/summary.csv) and [frequency](frequency/summary.csv)
summaries include tokeniser SHA-256 digests, vocabulary fingerprints and
corpus totals. Totals include one end target per paragraph. In each
comparison, `before` or `prior` means the earlier dictionary and `after`
or `expanded` means the later one. Deltas subtract the earlier result.
The [per-ID counts](token-counts/) share identical BPE files across runs.
Keep existing checkpoints paired with their original tokenisers.

## Checks and limitations

Each comparison passed 960 checks across 12 configurations and
16 works. We decoded the selected and untouched texts both directly and
incrementally, then reloaded each prepared dataset and restored line
feeds. All bytes matched the [reference hashes](frequency/reference-hashes.csv).
Each comparison also passed 72,816 per-book hash checks on the training
and validation splits.

* The resolver chooses once per spelling. The counts for `route` and
  `rout` were 426 and 74. The resulting `route|d` can be wrong for an army
  defeated in battle. [Internal cuts](frequency/inconsistent-rules.csv)
  in eight previously recorded pairs also differ between forms.
* In both hybrids at 32,768 entries, the token for a space followed
  by `enab` had zero training hits but appeared three times in validation
  in the spelling `enabld`. It decoded correctly in both runs.
  See the [earlier probes](expanded/rare-probes.csv) and
  [later locations](frequency/validation-unseen-locations.csv).

Run these checks from the repository root.

```sh
python3 -m unittest discover -s tools/hybrid -v
sha256sum --check --quiet doc/training/gutenberg-morphology/RESULTS.sha256
```

The manifest covers the published reports, measurements, input manifests,
dictionaries and resolver sources. The original books, per-book sample
shards, generated tokeniser JSONs and prepared binaries remain local.
The [dictionary instructions](../../../tokenizers/english-hybrid/README.md)
describe how to repeat the frequency pass with the pinned lexical tables
and sample.

The dictionaries adapt [MorphyNet English](https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng)
by Khuyagbaatar Batsuren, Gábor Bella and Fausto Giunchiglia through
selection, surface alignment, exceptions and frequency decisions. The
verb tables adapt [UniMorph English](https://github.com/unimorph/eng/tree/66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b)
through pair selection, counts and tokenisations. These adaptations
retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
