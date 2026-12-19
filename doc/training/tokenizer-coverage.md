# Byte-level tokenizer verification

All 16 literary works decoded byte for byte with each of three newly trained
tokenizers. The same check passed on the 16 complete Project Gutenberg
downloads, including their original whitespace and line endings.

The previous 1,024-entry benchmark tokenizer contained only 95 of 256 byte
symbols. Training on a limited corpus left gaps in the alphabet, and BPE
silently skipped unrecognized bytes. A tokenizer trained on lowercase ASCII
decoded an unseen `Z` as a space. Two other changes affected reconstruction
even when all bytes were available. The pre-tokenizer inserted a leading
space, and NFKC replaced characters such as `ﬀ` with `ff`.

## Counts for the selected texts

The first column of token counts uses the Rust source corpus from the
[BF16 benchmark](../bf16-convergence.md#reproduction). The last two use
the same eight English books, so those columns isolate the vocabulary size.
The 8,192-entry English tokenizer used 28.5% fewer tokens on this sample.
None of the 16 works appeared in either training corpus.

| Work and edition | UTF-8 bytes | Rust 1,024 | English 1,024 | English 8,192 |
| --- | ---: | ---: | ---: | ---: |
| [The Raven](https://www.gutenberg.org/ebooks/17192) | 6,270 | 3,328 | 2,548 | 1,796 |
| [The Tell-Tale Heart](https://www.gutenberg.org/ebooks/2148) | 11,312 | 6,008 | 4,129 | 2,829 |
| [The Yellow Wallpaper](https://www.gutenberg.org/ebooks/1952) | 31,586 | 16,690 | 11,335 | 8,255 |
| [A Christmas Carol](https://www.gutenberg.org/ebooks/46) | 157,042 | 82,894 | 60,232 | 43,709 |
| [Strange Case of Dr Jekyll and Mr Hyde](https://www.gutenberg.org/ebooks/43) | 140,354 | 73,551 | 51,314 | 35,660 |
| [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | 149,089 | 82,971 | 53,181 | 39,372 |
| [Hamlet](https://www.gutenberg.org/ebooks/1524) | 176,975 | 103,760 | 76,408 | 57,089 |
| [The Great Gatsby](https://www.gutenberg.org/ebooks/64317) | 277,458 | 154,149 | 103,656 | 73,214 |
| [Frankenstein](https://www.gutenberg.org/ebooks/84) | 420,105 | 213,080 | 153,871 | 100,093 |
| [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661) | 572,332 | 306,114 | 206,218 | 145,568 |
| [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342) | 692,415 | 361,468 | 244,881 | 166,278 |
| [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98) | 766,033 | 403,714 | 279,357 | 198,090 |
| [Moby-Dick](https://www.gutenberg.org/ebooks/2701) | 1,225,791 | 641,914 | 473,499 | 335,030 |
| [Les Misérables](https://www.gutenberg.org/ebooks/135) | 3,214,708 | 1,695,678 | 1,235,507 | 870,177 |
| [War and Peace](https://www.gutenberg.org/ebooks/2600) | 3,252,909 | 1,720,659 | 1,212,686 | 844,835 |
| [King James Bible](https://www.gutenberg.org/ebooks/10) | 4,143,894 | 2,127,246 | 1,554,537 | 1,171,246 |
| **All 16** | **15,238,273** | **7,993,224** | **5,723,359** | **4,093,241** |

## Checks

The selected texts are the original inputs to the book-length comparison.
They use one paragraph per line, with a final LF. The selection excludes
Gutenberg notices, removes illustration labels and strips verse numbers
from the Bible. The raw files include those materials and, for works taken
from collections, the rest of the collection.

For each tokenizer, all four checks passed on all 16 inputs.

1. Encode the selected text with `LlmTokenizer::encode` and compare the
   bytes from `decode` directly with the input. No trimming, added spaces
   or Unicode normalization was allowed during comparison.
2. Feed the same IDs individually to `decode_stream(true)` and compare the
   concatenated output with the input.
3. Run `prepare-dataset --max-tokens 0`, read the binary with its tokenizer
   fingerprint, then decode each document and restore one LF per end marker.
   Check both the paragraph count and the bytes. For these files, the
   prepared and direct token counts agreed.
4. Encode and decode each unmodified UTF-8 download, totaling 16,888,189
   bytes, without splitting it into documents.

The original benchmark tokenizer failed direct byte comparison on every
work. Reusing that same JSON with the new loader produced identical binary
datasets to the old release for all 16. Existing checkpoints still need
their original tokenizer. See [training a new tokenizer](train-tokenizer.md)
for migration and reserved token handling.

## Inputs and regression checks

The English training corpus used Project Gutenberg IDs 1400, 1260, 174,
76, 158, 345, 2554 and 55 in that order. Remove the Gutenberg wrappers,
collapse whitespace within each paragraph to a single space and terminate
each paragraph with LF. Both English tokenizers used this file directly.
The trainer supplied the byte alphabet for all three runs.

The following SHA-256 values identify the inputs. For each set of 16 files,
concatenate the files in lexicographic order of the Gutenberg ID filenames
(`10.txt`, `11.txt`, `1342.txt`, `135.txt`, …) without adding separators.

| Input | SHA-256 |
| --- | --- |
| Rust training corpus | `b37fb7a0841a28e84630501f3760be4c049163fdbca9459a414c9ab0443d578f` |
| English training corpus | `74666d3cbfa3f0d0bc01c904f1a21da1479fbc88b10b6a3544a4c0fe975854e2` |
| Selected texts | `66afbad770c835aeff19c50bedc7b1fbcf74f91c097086af8ed651e863170d2f` |
| Complete downloads | `fe4830f8d63e854e41556e8dde86a4e98fd20d648511725ed114524bea03b108` |

The regression tests run without downloading the books. The GGUF test uses
a small Flex model to check that exporting and reimporting a new tokenizer
preserves the token IDs and exact text, including a ligature, a full-width
letter and a decomposed accent. A separate test checks the legacy defaults.

```sh
cargo test --release --locked custom_tokenizer_
cargo test --release --locked gguf_legacy_tokenizer_defaults
```
