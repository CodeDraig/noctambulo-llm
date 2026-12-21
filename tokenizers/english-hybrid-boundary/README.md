# English boundary-only hybrid, 8,192 entries

Copy [custom_tokenizer.json](custom_tokenizer.json) into a fresh run
directory before preparing datasets. Noctámbulo reads the cuts from the
JSON. The [original hybrid](../english-hybrid/) has the same token IDs and
merges, but can produce different sequences. Keep each checkpoint and its
prepared data with the tokenizer used for training.

The [comparison and reproduction steps](../../doc/training/boundary-hybrid.md)
cover the eight training books, all 16 reconstruction checks and the verb
audit. This variant uses the Noctámbulo pre-tokenizer `NoctambuloBoundaryV1`.
An unmodified Hugging Face Tokenizers loader cannot apply that rule.

## Data credits

* The embedded surface cuts are a compact copy of the segmented entries
  in [morphology.tsv](../english-hybrid/morphology.tsv), adapted from
  [MorphyNet English](https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng)
  by Khuyagbaatar Batsuren, Gábor Bella and Fausto Giunchiglia. The cuts
  retain the spelling and remove the redundant first column.
* [verb-pairs.csv](verb-pairs.csv) extends the [earlier verb audit](../english-hybrid/verb-pairs.csv)
  with the boundary-only encodings and length comparisons. The spellings
  come from [UniMorph English](https://github.com/unimorph/eng/tree/66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b).
  The corpus frequencies count spellings. UniMorph supplies evaluation
  forms only.

The embedded surface data and the CSV are adaptations shared under
[Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
