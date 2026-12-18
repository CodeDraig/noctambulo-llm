# BF16 training with dropout and cross-device inference

On December 17, 2026, all 27 completed runs reduced training and held-out
cross-entropy. The longest run on each backend used 896 AdamW updates.
The comparison covers an Intel Arc B580 on Vulkan/SPIR-V, the integrated
gfx1036 in an AMD Ryzen 9 7900 on ROCm/HIP, and Flex on the CPU. See
[BF16 execution](gpu-verification.md#what-runs-in-bf16) for the precision
of each operation. The original release build used `--features rocm` and
explicitly selected each device. The original runs used no architecture
or SDMA overrides. See [ROCm process overlap](#rocm-process-overlap) for
the subsequent change to the copy path.

## Training

Each size started from one shared Flex checkpoint containing only weights
and configuration. The tokenizer, data order and learning rate schedule
were held fixed within a comparison. All runs used a 1,024-token vocabulary,
two KV heads, AdamW, peak learning rate 0.0003, gradient accumulation 1,
256 predicted tokens per update and a 12.5% validation split. We evaluated
the final weights on 4,096 next-token predictions from separate source files.
These files were excluded from both tokenizer training and model training.

| Parameters | Layers × width | Heads | Context | Dropout | Batch | Train / validation windows | Epochs × updates | Runs per backend |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,116,288 | 4 × 128 | 4 | 64 | 10% | 4 | 224 / 32 | 8 × 56 | 3 native + 1 paired |
| 4,789,760 | 6 × 256 | 8 | 128 | 20% | 2 | 112 / 16 | 6 × 56 | 3 native + 1 paired |
| 4,789,760 | 6 × 256 | 8 | 128 | 20% | 2 | 448 / 64 | 4 × 224 | 1 native |

The 12,096 completed updates include the paired controls. The final model
weights and both AdamW moments were finite for every run. Every parameter
tensor changed. The 50 or 74 per-parameter step counts, epoch counts,
saved shuffle state and best validation loss agreed with the training logs
or the corresponding Flex run. The training banner had always displayed
`WGPU (auto)`, even on Flex and HIP. It now reports Burn's active runtime.
Device identity was checked independently of the banner.

### Native dropout

Held-out loss is in nats per token. The first two rows give the mean and
sample standard deviation over three independent dropout runs per device.
The last row uses the expanded corpus and one run per device.

| Model and updates | Initial loss | Flex | Arc | ROCm |
| --- | ---: | ---: | ---: | ---: |
| 1.12M, 448 | 6.9764 (Arc 6.9763) | 5.3354 ± 0.0054 | 5.3451 ± 0.0036 | 5.3396 ± 0.0020 |
| 4.79M, 336 | 6.9819 | 5.4776 ± 0.0237 | 5.4746 ± 0.0189 | 5.4847 ± 0.0218 |
| 4.79M, 896 | 6.9819 | 5.0127 | 5.0085 | 5.0073 |

On the smaller corpus, validation and held-out loss rose temporarily on
all three backends before falling again. The final epoch had the lowest
held-out loss in **all 27 runs**. Only the three expanded runs improved
at every held-out checkpoint. The table shows validation loss on the
expanded corpus.

| Updates | Flex validation | Arc validation | ROCm validation |
| ---: | ---: | ---: | ---: |
| 224 | 5.4035 | 5.3950 | 5.3992 |
| 448 | 4.6899 | 4.7347 | 4.7344 |
| 672 | 4.2930 | 4.3142 | 4.3098 |
| 896 | 4.1283 | 4.1335 | 4.1387 |

### Separating dropout randomness from numerical differences

The [dropout tests](../src/model/bf16_tests.rs) check attention, residual
and MLP dropout, inverted scaling, changing training outputs, and identical
validation outputs on devices with and without autodiff. The larger models
also passed repeated inference checks. A separate seeded mask probe dropped
9.973% to 10.013% and 19.953% to 20.021% of values. The two GPU random
streams agreed in this probe. Flex produced different masks with the same
seed. Independently trained models can therefore generate different text.

An isolated diagnostic build generated each Bernoulli mask on Flex with
seed 78491 plus its zero-based call index, then applied it on the selected
device. Mask sizes, zero counts and hashes agreed for all 5,376 calls at
10% and 6,048 at 20%. Measured drop rates were 10.0017% and 20.0009%.
The normal CLI continues to use each backend's native dropout.

| Shared masks | Flex held-out | Arc held-out | ROCm held-out | Arc update error | ROCm update error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.12M | 5.3483 | 5.3483 | 5.3483 | 0.260% | 0.264% |
| 4.79M | 5.4848 | 5.4849 | 5.4851 | 0.472% | 0.617% |

Update error measures the L2 distance between the two final weight vectors
divided by the L2 norm of Flex's change from the shared initialization.
Across the paired runs, the largest absolute epoch loss differences from
Flex were 0.0007 in training and 0.0005 in validation.

## Inference

All three backends loaded each of the 27 final checkpoints. Each comparison
used identical weights and input IDs. All 113,246,208 full-forward logits
per device were finite and on the BF16 grid. Cross-entropy was recomputed
from those logits in f64. The largest absolute difference from Flex was
0.00006470 on Arc and 0.00008688 on ROCm for the final checkpoints.

Re-evaluating **all 180 epoch checkpoints** on all three devices gave the
following absolute differences in mean held-out loss per checkpoint.
This includes the final epoch of every run. The largest Arc difference
occurred at update 280 of the 1.12M Flex run with paired masks.

| Device | Mean absolute difference from Flex | Maximum |
| --- | ---: | ---: |
| Arc | 0.00002678 | 0.00010011 |
| ROCm | 0.00002126 | 0.00008687 |

For the 27 final models, the table gives the worst relative L2 error against Flex and
counts positions where the first maximum changed. The cache rows use the
first half of one context as prefill and feed the true next tokens singly
through the second half. Each cache format is compared with itself on Flex.

| Operation | Positions | Arc relative L2 | ROCm relative L2 | Arc top-1 changes | ROCm top-1 changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full forward | 110,592 | 0.1504% | 0.1412% | 124 | 94 |
| f32 KV | 2,688 | 0.1717% | 0.1509% | 5 | 4 |
| f16 KV | 2,688 | 0.1616% | 0.1556% | 6 | 9 |
| int8 KV | 2,688 | 0.1938% | 0.1505% | 6 | 1 |
| q4 KV | 2,688 | 0.2325% | 0.1920% | 6 | 2 |

All cache differences in the selected token involved a tie on at least
one backend. On full forwards this accounted for all 94 ROCm differences
and 122 of 124 Arc differences. The other two reversed by one BF16 step
on each side. Replaying those rows and three more boundary cases reproduced
the original scores on each device three times. Computing the two final
dot products in higher precision from each device's captured BF16 operands
confirmed correct nearest-even rounding in all 30 cases. The hidden vectors
already differed going into the tied output projection.

### Greedy generation

Four 16-token prefixes at offsets 0, 256, 1024 and 3072 in the held-out
token stream were continued for 32 steps per checkpoint with an f32 cache.
This probe runs through EOS to compare the same number of decisions.
After a divergence, subsequent logits condition on different histories.
The path counts below require all 32 IDs to agree. Each row compares the
same selection rule on Flex and the indicated GPU.

| Selection at the maximum | Arc paths matching Flex | ROCm paths matching Flex | Flex paths changed vs original sampler |
| --- | ---: | ---: | ---: |
| Original top-k 1, unstable sort | 102/108 | 106/108 | 0 |
| First maximum, as in Flex argmax | 107/108 | 108/108 | 8 |
| Last maximum | 105/108 | 106/108 | 13 |
| Recompute tied BF16 products with an f32 reduction | 107/108 | 108/108 | 14 |

The original sampler sometimes picked different IDs even with exactly
the same set of tied maxima. Changing scores below the winners changed
the order returned by the unstable sort. For example, with 48 logits
`(i + shift) % 48` and the logits at indices 0 and 13 both set to 2048,
shifts of 0 and 5 selected 13 and 0 respectively on the tested build.

A separate CLI test used six text prompts on three Flex checkpoints,
with normal EOS handling. All 18 generations per GPU matched the original
Flex results, including 310 token IDs extracted before detokenization.

### Original Arc boundary case

One saved 1.12M Flex checkpoint illustrates the limit of exact agreement.
Its first held-out prefix includes an EOS token between two lines of code.
The CLI input reproducing those 16 IDs was
`use crate::config::EvictionGeometry;<|endoftext|>use crate::d`.
Flex and ROCm emitted five `s` characters followed by a period. Arc emitted
four and a period. The first differing decision was token five.

| Device | Token 79 before BF16 rounding | Token 13 before BF16 rounding | Rounded pair |
| --- | ---: | ---: | --- |
| Flex and ROCm | 2.8856421 | 2.8809621 | 2.890625, 2.875000 |
| Arc | 2.8885394 | 2.8839574 | 2.890625, 2.890625 |

The unrounded columns use sums of the captured BF16 products in higher
precision. Tracing the prefill and four cached steps located the first
difference in the first block's attention output projection. With identical
operands the dot product was −0.00003255344927. Arc returned −0.000032663345
and Flex and ROCm returned −0.000032424927. Arc was closer in this case.
In the second block's MLP, an up-projection value of −0.4599609077 rounded
to −0.458984375 on Arc and −0.4609375 on Flex. The next product had one
differing input. The differences propagated into the KV cache. At the
fifth decision, 36 of 128 BF16 hidden inputs to the output head differed.
The embedding weights were identical. The results are consistent with
different accumulation orders near rounding boundaries. A tie rule cannot
guarantee identical continuations when the sets of maxima differ.

### Greedy and Arc follow-up

The sampler now uses the lowest token ID for an exact greedy tie
(`--top-k 1`). It leaves other sampling modes unchanged. This alone
resolved all 108 ROCm continuations. On Arc the fifth decision above
still differed because only Arc had a tie.

Changing attention products alone left that tie intact. Changing just
the SwiGLU up-projection during prefill restored Flex's rounded pair
`2.890625, 2.875` and the five `s` characters. The
[model](../src/model/layers.rs) now mirrors Flex's BF16 matmul for
this projection on the B580 SPIR-V device (PCI `8086:e20b`). It rounds
both inputs to BF16, widens them exactly for an f32 GPU matmul and rounds
the result back to BF16 before the usual f32 residual path. This can cost
extra GPU memory and time. All other projections and the training pass
keep their original kernels.

The change applies to inference and validation sequences longer than
two rows. Noctámbulo pads one-token decoding to two rows. Applying the
change there too broke the `let x = Tensor` CLI case at token 31. It
lowered ID 94 from 4.71875 to 4.6875 while ID 435 stayed at 4.71875.
Keeping short products native preserved the Flex tie and choice of 94.
The [hardware regression](../src/model/bf16_tests.rs) also checks a
synthetic midpoint. Before the change Arc returned −0.462890625. It
now returns Flex's −0.46484375.

Replaying 336 updates of the 4.79M model on Arc reproduced the hashes
of all 6,048 dropout masks. The final f32 weights and AdamW moment
tensors were byte-identical to the original Arc run. Held-out loss
remained 5.4849. The new validation path changed the recorded best
validation loss from 5.751521 to 5.751591.

With these changes all **108 of 108** 32-token paths agreed with Flex
on each GPU. All **310 token IDs** from the 18 CLI generations per GPU
also matched. The table below counts different first maxima when
feeding the same input tokens on each backend. All differences now
involve a tied maximum on at least one side. On the two formerly
reversed full-forward rows Arc now ties, so the lower ID still differs
from Flex's unique winner. The maximum absolute difference in mean
held-out loss across the 27 final checkpoints was 0.00010653 on Arc
and 0.00008688 on ROCm (rounded up).

| Operation | Positions | Arc different | ROCm different |
| --- | ---: | ---: | ---: |
| Greedy | 3,456 | 0 | 0 |
| Full forward | 110,592 | 120 | 94 |
| f32 KV | 2,688 | 6 | 4 |
| f16 KV | 2,688 | 6 | 9 |
| int8 KV | 2,688 | 4 | 1 |
| q4 KV | 2,688 | 3 | 2 |

## ROCm process overlap

One evaluation process started while an independent ROCm training process
was at step 320 of 336. Both stalled. The kernel attributed a gfxhub read
permission fault to the evaluation process. A later attempt to start a
third HIP process logged exhaustion of the two SDMA queues. This occurred
54 seconds after the fault and does not establish its cause.

Only the two stalled test processes were terminated. The interrupted runs
were excluded and restarted from the original weights. With one HIP process
at a time, the replacements, extended run, cross-device comparisons and
release tests completed without another logged GPU fault.

### Concurrent replay and fix

Three overlapping evaluations on the previous binary reproduced the
kernel's `No more SDMA queue to allocate (2 total queues)` and
`DQM create queue type 1 failed. ret -12`. The same failure occurred
when two evaluations overlapped a 336-update training run. All three
evaluations could still return correct losses, so checking just their
exit codes or output missed the failure.

On Linux, [ROCm startup](../src/rocm.rs) checks the KFD topology before
opening HIP. When the only KFD GPU is an integrated gfx1036 with one
SDMA engine and two queues, the application defaults to compute copies
(`HSA_ENABLE_SDMA=0`). It re-executes once with that process environment
and the original arguments. An explicit setting takes precedence. Mixed
GPU topologies, unavailable properties and commands that cannot use HIP
retain their previous behavior. No system setting or driver was changed.

The follow-up monitored KFD queue types for each PID, checked the kernel
log for AMD GPU errors and checked every process result. Separate working
directories kept tokenizer, checkpoint and output paths independent.

| Simultaneous work on `rocm:0` | Result |
| --- | --- |
| Three evaluations | All passed, losses 6.9819, 6.9764 and 6.9764 |
| Two trainers, 1.12M and 4.79M | Both completed 56 updates |
| 4.79M, native dropout, 336 updates and 36 evaluations | Held-out loss 5.4930 |
| 4.79M, paired dropout, 336 updates and 36 evaluations | Held-out loss 5.4851 |

Each of the 72 evaluations of the initial 1.12M weights returned 6.9764.
All 72 had active compute queues at the same time as their trainer.
Both long runs launched an evaluation at update 320. With at most three
simultaneous processes, there were no observed SDMA queues, new AMD
kernel warnings, faults or stalls. In a separate run with
`HSA_ENABLE_SDMA=1`, a type 1 queue appeared again. The paired run
reproduced all 6,048 dropout mask hashes, final f32 weights and AdamW
moments byte for byte against the earlier single-process ROCm run.

The original command-processor read fault did not recur even on the
previous binary. Its cause remains unconfirmed. This verifies removal
of the queue allocation failure and successful concurrent execution on
the tested APU. A separate burst with more processes produced a compute
queue oversubscription warning. Throughput under heavy contention and
other drivers remain unverified.

## Reproduction

Use a release build with the same explicit selectors. With the follow-up
fixes, the default release suite passed 134 tests and the ROCm release
suite passed 139, including the opt-in hardware checks.

```sh
cargo build --release --locked --features rocm
target/release/noctambulo-llm devices --json
cargo test --release --locked --features rocm bf16_tests -- --include-ignored --nocapture --test-threads=1
cargo test --release --locked -- --include-ignored --test-threads=1
cargo test --release --locked --features rocm -- --include-ignored --test-threads=1
```

The native training runs used source text from `49935729e3`. Each list
below was concatenated in order, using the indicated files under `src/`
with the `.rs` suffix.

- Tokenizer training used `serve/runner`, `serve/api/train`, `serve/api/models`,
  `serve/ops`, `backend`, `storage` and `config`.
- The first corpus used `model/layers`, `model/llm`, `train/loop_runner`,
  `train/dataset`, `model/cache`, `train/loss` and `train/state`.
- The held-out corpus used `generate`, `train/eval` and `model/quant`.
- The expanded corpus used tracked Rust files under the `src/` trees of
  `burn-tensor`, `burn-nn`, `cubecl-core` and `cubek-matmul`. Sort by SHA-256
  of the repository-relative path, keep files of 800 to 10,500 bytes
  inclusive, and stop when the total exceeds 440,000 bytes. Join those
  110 files with two newlines. The resulting SHA-256 was
  `1b43469bb46ef73e622404598139f7eb7fd6851c6c495294f7b725777e9076bb`.

Train one tokenizer with `train-tokenizer --file vocab.txt --vocab-size 1024`.
Initialize each size once on Flex with `train --epochs 0 --dtype bf16` and
the dimensions in the table. Copy only `config.json` and `model_weights.bpk`
from that output into the shared initial directory. The tests used
`RAYON_NUM_THREADS=8` and `OPENBLAS_NUM_THREADS=1`. Run each trial in a
fresh directory with the common `custom_tokenizer.json`. The example uses
absolute paths for the binary, datasets and starting weights.

```sh
# Repeat in turn with flex, 'vulkan:discrete(0)' and rocm:0.
device=flex
mkdir checkpoints
"$bin" --device "$device" eval --dtype bf16 --model-dir "$initial" \
  --file "$heldout" --max-tokens 4097 --eval-batch-size 2
"$bin" --device "$device" train --dtype bf16 --resume "$initial" \
  --file "$expanded" --max-tokens 65538 --val-split 0.125 --epochs 4 \
  --batch-size 2 --grad-accum 1 --lr 0.0003 --save-dir checkpoints
"$bin" --device "$device" eval --dtype bf16 --file "$heldout" \
  --max-tokens 4097 --eval-batch-size 2
"$bin" --device "$device" generate 'pub fn ' --dtype bf16 \
  --model-dir "$shared_checkpoint" --max-tokens 32 --rep-penalty 1.0 \
  --top-k 1 --temp 0 --seed 43
```

Use 16,386 tokens and the corresponding epoch and batch counts for the
first corpus. Reuse the same checkpoint across devices for inference.
New initializations and native dropout draws will vary. The paired-mask
and per-product captures required an isolated diagnostic build. These
measurements cover small Rust-source corpora and up to 4.79M parameters.
They do not measure full-scale pretraining or establish statistical
equivalence across backends.

For a short concurrent check, run the following in Bash from the directory
with the tokenizer. Use the large initial weights for `initial` and leave
`HSA_ENABLE_SDMA` unset to test the default. Check the three losses and
the kernel log. While the workers are live, the files under
`/sys/class/kfd/kfd/proc/<pid>/queues/*/type` should show compute queues
(`0`) without SDMA queues (`1`) on this APU.

```bash
out=$(mktemp -d)
start=$(date +%s)
pids=()
for worker in 1 2 3; do
  "$bin" --device rocm:0 eval --dtype bf16 --model-dir "$initial" \
    --file "$heldout" --max-tokens 4097 --eval-batch-size 2 \
    > "$out/$worker.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || echo "Worker $pid failed"; done
grep 'Cross-Entropy Loss' "$out"/*.log
journalctl -q -k --since "@$start" --no-pager | awk '/amdgpu|kfd/'
```
