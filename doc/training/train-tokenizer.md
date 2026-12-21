# 🔤 Noctámbulo — Tokenizer Training (`train-tokenizer`)

> Part of the [Noctámbulo documentation](../README.md) · Training.

The `train-tokenizer` subcommand allows training a **Byte-Level Byte-Pair Encoding (BPE)** tokenizer adapted to the specific vocabulary and domain of your training dataset.

The default algorithm is ordinary BPE. The [English hybrid trainer](hybrid-tokenizer.md)
also uses morphology and source diversity when learning merges. The
[boundary-only hybrid](boundary-hybrid.md) applies the same cuts when encoding
text with Noctámbulo. All three write
`custom_tokenizer.json` by default. Use `--output` to keep vocabularies separate.
The [trained English hybrid](../../tokenizers/english-hybrid/custom_tokenizer.json)
has 8,192 entries and works with the existing tokenizer loader.

---

## ⚙️ Full CLI Parameter Table

| Flag | Type | Default Value | Detailed Description |
| :--- | :--- | :--- | :--- |
| `--dataset <repo>` | `Vec<String>` (comma-separated) | `[]` | Hugging Face repository identifier(s) (e.g. `roneneldan/TinyStories`). Multiple repositories can be combined to build the corpus. |
| `--file <paths>` | Comma-separated paths | Omitted | Local text files in source order. Hybrid counts each file separately. |
| `--algorithm` | `bpe`, `hybrid`, `hybrid-boundary` | `bpe` | Select training and encoding rules. |
| `--output` | Path | `custom_tokenizer.json` | Where to write the tokenizer. The parent directory must exist. |
| `--authors`, `--genres` | Comma-separated labels | Omitted | Both hybrids accept one label per source for each supplied list, datasets first and then local files. |
| `--lexicon` | Path | Omitted | Both hybrids accept TSV overrides for the English lexicon. The boundary variant stores the resulting cuts in its JSON. |
| `--weights`, `--max-chars` | Weights and limit | No mixing limit | Standard BPE only. Mix sources with the given weights and optional character limit. |
| `--dataset-file <filename>` | `String` | `TinyStories-train.txt` | Name of the target file to download from the Hugging Face repository. |
| `--vocab-size <n>` | `usize` | `8192` for `hybrid-boundary`, otherwise `8000` | Target vocabulary size, including all 256 bytes and two special tokens. Minimum 258. |

---

## 🧩 What Is Byte-Level BPE Tokenization?

The trainer reserves a symbol for each possible byte before learning merges.
It then combines frequent adjacent symbols into longer tokens. At the minimum
size of 258, the vocabulary contains only the byte alphabet and the two
special tokens. A larger vocabulary can encode common words in fewer tokens.
Even a tokenizer trained only on ASCII can represent unseen UTF-8 text.

---

## 🔠 Text reconstruction and existing checkpoints

New custom tokenizers preserve whitespace and Unicode spelling. They add no
leading space and apply no Unicode normalization. For example, `ﬀ` and `ff`
remain distinct, as do a precomposed accent and its decomposed spelling.
The [16-work coverage check](tokenizer-coverage.md) compares decoded bytes
with both the selected texts and the unmodified downloads.

**Keep each existing checkpoint with its original tokenizer.** Older files
can lack byte symbols, insert a space or apply NFKC. Noctámbulo warns when it
loads an incomplete custom byte alphabet and leaves the IDs unchanged.
For a new model, run `train-tokenizer` in a separate directory and prepare
the binary datasets again. Even at the same vocabulary size, the new token
IDs can refer to different text. Recover missing characters from the original
source text before preparing the data.

---

## 🏷️ Special Tokens

The trained tokenizer includes and reserves two special tokens fundamental to sequence management in language models:

| Special Token | Function |
| :--- | :--- |
| `<|endoftext|>` | Indicates the end-of-document or end-of-sequence boundary. Used during training to separate independent stories or documents and during inference to stop autoregressive generation. |
| `<|padding|>` | Token used to pad (*pad*) batches of odd-length sequences when processed on the GPU. |

These two literal strings are reserved. The default decoder skips their IDs.
Dataset preparation also separates documents with end-of-text markers, so
reconstructing a file from a dataset requires knowing its document boundaries.

---

## 💾 Output File: `custom_tokenizer.json`

Noctámbulo looks for `custom_tokenizer.json` in the working directory during dataset preparation. If you trained with a different output name, copy it into a new run directory under that name before preparing data. The JSON includes the following settings.

- The BPE merge map (*merges*).
- The token-to-ID and ID-to-token vocabulary table.
- The pre-tokenization rules, including the English cuts for `hybrid-boundary`.
- The decoder, normalization settings and special token configuration.

---

## 💻 Usage Examples

### Example 1: Train Tokenizer from a Hugging Face Repository
Trains an 8,000-token tokenizer on the `roneneldan/TinyStories` dataset:
```bash
cargo run --release -- train-tokenizer --dataset roneneldan/TinyStories --vocab-size 8000
```

### Example 2: Train Tokenizer on a Local File
Trains a more compact tokenizer (vocabulary of 4,096 tokens) from a local file:
```bash
cargo run --release -- train-tokenizer --file ./my_local_corpus.txt --vocab-size 4096
```

### Example 3: Train Large-Vocabulary Tokenizer for a Combined Corpus
Trains a large tokenizer (vocabulary of 16,384 tokens) by combining multiple datasets:
```bash
cargo run --release -- train-tokenizer \
  --dataset roneneldan/TinyStories,wikitext \
  --vocab-size 16384
```
