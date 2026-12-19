# English hybrid, 8,192 entries

Copy [custom_tokenizer.json](custom_tokenizer.json) to a fresh working
directory before preparing datasets and training a new model. The JSON
is self-contained. See the [training and evaluation report](../../doc/training/hybrid-tokenizer.md)
for the eight training books, 16 reconstruction checks and verb-pair results.

Two data files here are adaptations under
[Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

* [morphology.tsv](morphology.tsv) filters and aligns
  [MorphyNet English](https://github.com/kbatsuren/MorphyNet/tree/378144f64df58c78db5245af19d16a511ccecf3a/eng)
  by Khuyagbaatar Batsuren, Gábor Bella and Fausto Giunchiglia, with
  whole-word exceptions added. The Rust trainer embeds this file.
* [verb-pairs.csv](verb-pairs.csv) selects past and present participle
  spellings from [UniMorph English](https://github.com/unimorph/eng/tree/66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b)
  and adds book counts, BPE and hybrid segmentations, and length comparisons.
  It is used only for evaluation.
