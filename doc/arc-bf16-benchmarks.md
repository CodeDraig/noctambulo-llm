# Arc B580 and Flex BF16 benchmarks

In the December 17–18, 2026 runs, the Arc B580 finished all three sizes without a
fallback to CPU or a device failure. The 350M run reached 858 training
tokens/s and 32.4 cached decode tokens/s. It peaked at 7.46 GiB of
process-resident VRAM while training and 2.26 GiB during inference.
The models were trained from scratch for **84 updates**. These numbers
describe early convergence and the specific workloads below.

The [350M follow-up](arc-350m-convergence.md) compares 448 updates
per run across three seeds on Arc and Flex, with both native and
identical dropout masks.

## Training

![Training loss over 84 updates. Arc and Flex track closely on 25M and 100M. The 350M run has brief loss spikes in epoch three.](arc-bf16-training.svg)

Rates count next-token predictions per second. The training rate divides
14,336 predictions by the sum of the last two epoch times. The CLI rounds
each time to 0.1 s, so the small-model numbers are approximate. These
intervals exclude validation, sample generation and checkpoint writes.
End-to-end throughput divides 21,504 predictions by the elapsed time of
the whole CLI process, including loading and saving. All memory figures
in the tables are peak MiB.

| Model | Arc train | Flex train | Arc end to end | Flex end to end | Arc VRAM | Arc RSS | Flex RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25M | 2,704.9 | 679.4 | 457.9 | 551.1 | 655.8 | 127.3 | 553.6 |
| 100M | 2,108.2 | 220.6 | 561.7 | 162.7 | 2,208.8 | 150.0 | 2,062.7 |
| 350M | 858.4 | 62.3 | 193.6 | 49.4 | 7,638.6 | 194.2 | 7,105.8 |

The first corrected 25M trial spent about 30 seconds getting to its first
update. A second run with the same starting weights and a warm
executable took 15.0 seconds overall (1,433 tokens/s), reached 2,867 tokens/s in
the last two epochs, used 655.8 MiB of VRAM and finished at 5.7009 validation
loss. The primary row retains the first trial. There was no process swap
observed in the six primary runs.

| Run | Training loss by epoch | Validation loss by epoch | Wall time (s) |
| --- | ---: | ---: | ---: |
| 25M Arc | 6.4700 → 5.6810 → 5.4857 | 5.9134 → 5.7246 → 5.7039 | 47.0 |
| 25M Flex | 6.4659 → 5.6826 → 5.4874 | 5.9162 → 5.7266 → 5.7050 | 39.0 |
| 100M Arc | 6.1956 → 5.4367 → 5.2770 | 5.8081 → 5.6821 → 5.6868 | 38.3 |
| 100M Flex | 6.1952 → 5.4393 → 5.2702 | 5.8064 → 5.6838 → 5.6887 | 132.2 |
| 350M Arc | 6.1180 → 5.4395 → 5.3654 | 5.7357 → 5.7169 → 5.7457 | 111.1 |
| 350M Flex | 6.1241 → 5.4365 → 5.4907 | 5.7528 → 5.7210 → 5.7861 | 435.1 |

## What changed in gradient clipping

The original Arc training rates were 523, 134 and 36 tokens/s. The BF16
trainer clips each parameter tensor separately using an f32 L2 norm.
The original [clipping code](../stack/burn/crates/burn-optim/src/grad_clipping/base.rs)
flattened a matrix into one long sum of squares. This loses precision for
large gradients on the B580. A controlled 1,408 × 3,840 input reproduced
the error. The measured norm of the result after clipping to 1.0 was
1.00024940 on Arc and 1.00000116 on Flex. In the isolated reduction,
the f64 reference norm was 4.02885196, Arc computed 4.02784729 and
the two-pass computation gave 4.02885389.

On B580 SPIR-V only, the BF16 trainer's matrix norm now sums the squares
within rows and then sums those row totals. Both reductions retain a
fixed order. The threshold, the single coefficient applied to the whole
matrix, the AdamW update rule and the model are unchanged. This does not affect
Flex, ROCm, vector gradients or the standard f32 training mode. The
[hardware regression](../src/model/bf16_tests.rs) checks the resulting
norm in f64 to within 0.00001 of the limit and repeats the Arc calculation.

An isolated release build synchronized the device between stages of five
updates from the original weights. The table gives mean milliseconds over
updates 2–5. Forward includes input construction and loss. Backward includes
collecting gradients. The last column for each build includes clipping and
AdamW. These short profiles isolate where the time went. The throughput
table above uses the regular CLI over full epochs.

| Arc model | Before forward | Before backward | Before optimizer | After forward | After backward | After optimizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25M | 16.6 | 17.8 | 438.7 | 13.8 | 16.3 | 20.5 |
| 100M | 21.1 | 26.6 | 1,832.9 | 19.8 | 27.3 | 52.1 |
| 350M | 50.0 | 64.6 | 6,979.1 | 51.3 | 68.1 | 168.0 |

For the 350M-sized matrix alone, the two norm calculations averaged
108.88 ms and 0.446 ms across four warmed repetitions with identical
inputs. The primary training tables use the corrected Arc build and the
unchanged Flex reference.

## Convergence against Flex

The first name in each column identifies where the weights were trained.
The second names the device evaluating those weights. All losses are in
nats per token. The last column subtracts the Flex-trained loss from the
Arc-trained loss with **both evaluated on Flex**. The independent held-out
set uses different source files from the training and validation sets.
Cross-entropy was recomputed from the raw BF16 logits in f64.

| Model | Initial on Flex | Arc on Flex | Flex on Flex | Arc on Arc | Flex on Arc | Training gap on Flex |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25M | 7.06023 | 5.84773 | 5.84810 | 5.84776 | 5.84803 | -0.00037 |
| 100M | 7.14597 | 5.89506 | 5.88731 | 5.89503 | 5.88738 | +0.00775 |
| 350M | 7.19511 | 5.97439 | 5.96809 | 5.97443 | 5.96806 | +0.00630 |

The six primary runs used the normal CLI and independent dropout masks.
The native 350M Arc run rose to 6.11 for the two updates ending at 78.
Flex rose to 6.54 at 60 and 6.55 at 78. Both ended at 5.22 for updates
83–84. Both had their lowest validation loss in epoch two. The held-out
comparison uses the final checkpoint every time.

Each native pair had identical saved shuffle state. All 98, 110 and 206
parameter tensors respectively changed from initialization in both runs.
Each saved weight and both AdamW moments were finite. Every parameter
counter reached 84. The final training state recorded each run's lowest
validation loss.

### Controlling for dropout

A separate release probe supplied the same Bernoulli masks to the
training routine on both devices. Flex generated each mask with seed
78,491 plus the zero-based call number. The probe checked each call
number, element count, zero count and mask hash across devices. The same
model, batch order, dropout scaling, backward pass and optimizer ran on the
selected backend. These runs are excluded from all throughput tables.

The table reports the largest absolute difference in the mean training
loss over consecutive non-overlapping pairs of updates, the final
validation losses, and the final held-out losses with both sets of weights
evaluated on Flex. Paired values list Arc first. The last column compares
the two vectors of weight changes since initialization by cosine similarity.

| Model | Peak learning rate | Masks | Max gap | Validation | Held out | Update cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25M | 0.0001 | 2,016 | 0.000382 | 5.7037 / 5.7038 | 5.84831 / 5.84835 | 0.999980 |
| 100M | 0.0001 | 2,268 | 0.000597 | 5.7012 / 5.7015 | 5.89229 / 5.89243 | 0.999971 |
| 350M | 0.0001 | 4,284 | 0.206770 | 5.6972 / 5.7165 | 5.99621 / 6.05615 | 0.999367 |
| 350M | 0.00005 | 4,284 | 0.011683 | 5.6878 / 5.6877 | 6.11122 / 6.10990 | 0.999964 |

At the higher rate, the largest matched-mask 350M gap occurred at
updates 73–74. Both runs had spikes at 67–70 and 77–78. Their last pair
of training losses averaged 5.17779 on Arc and 5.17778 on Flex. Even with
the same masks, the held-out gap was 0.05995 nats per token. The small
gap in the primary run therefore does not bound every run.

Repeating 350M from the same starting weights and reusing all 4,284 masks
at half the peak rate reduced the largest training gap by a factor of
17.7 and the held-out gap to 0.00132. Both held-out losses increased.
The smaller rate made the two runs agree more closely at the expense of
held-out performance. This is evidence of sensitivity to training
settings. The application defaults are unchanged.

All four pairs passed the same checkpoint, parameter, optimizer and
shuffle-state checks as the primary runs. No mask differed between
backends. These results do not establish a loss distribution across
seeds or exact training equivalence.

## Inference

The throughput comparison holds the **Flex-trained checkpoint** fixed at
each size. Rates pool two executions by summing tokens and dividing
by total measured seconds. One execution preceded the clipping fix
and one followed it. Inference never invokes gradient clipping. Each
execution first warmed the respective path. Rates are tokens per second. Memory is peak MiB across
the two processes measured separately.

| Run | Batched forward | Prefill | Cached decode | VRAM | Host RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25M Arc | 17,105.1 | 4,477.1 | 87.98 | 208.3 | 125.2 |
| 25M Flex | 1,939.7 | 1,549.4 | 70.32 | — | 157.2 |
| 100M Arc | 10,733.5 | 3,474.7 | 66.44 | 735.7 | 141.9 |
| 100M Flex | 959.7 | 469.5 | 12.77 | — | 461.4 |
| 350M Arc | 5,055.6 | 1,484.0 | 32.44 | 2,313.3 | 141.4 |
| 350M Flex | 350.4 | 164.3 | 4.36 | — | 1,444.6 |

- Batched forward used eight batches of two 128-token sequences, including
  input upload and copying all 2,048 × 1,024 scores to the host. It excludes
  tokenization, model loading and computing the loss from those scores.
- Prefill used three 64-token prompts at held-out offsets 0, 512 and 1,024.
  Decode used 32 single-token steps per prompt with an f32 KV cache. Both
  timers include score readback and greedy sampling. Cache allocation
  preceded timing.
- The first decision came from prefill. Each path therefore includes
  33 decisions. The probe used top-k 1, no repetition penalty and Flex's
  lowest-ID rule for tied maxima. It continued past EOS for fixed work.

All 18 measured continuations agreed, covering **594 decisions** across
six final checkpoints. The outputs consisted of repeated IDs 111 and 0.
ID 0 is the end-of-text token. This is a weak test of text diversity and
gives no evidence that the short runs produced useful language models.

### Numerical checks on the same weights

For each of the six trained checkpoints, the probe evaluated both
devices on the same 2,048 inputs. All 12,582,912 full-forward scores per
device were finite and on the BF16 grid. The largest absolute difference
in held-out loss was 0.00007054 nats per token, rounded up. The worst
relative L2 error in full logits was 0.1831%. All three Flex-trained
checkpoints gave byte-identical scores on each respective device before
and after the optimizer fix.

One of 12,288 full-forward positions changed its first maximum. It was
zero-based row 74 on the corrected 25M Arc checkpoint. Replaying the
same batch reproduced its scores. The embedding weights agreed exactly,
but 179 of the 512 BF16 hidden inputs differed. The table recomputes the
final products from the captured BF16 operands in f64.

| Device | ID 0 dot product | ID 111 dot product | Rounded scores | Chosen ID |
| --- | ---: | ---: | --- | ---: |
| Flex | 3.971183 | 3.976402 | 3.96875, 3.96875 | 0 |
| Arc | 3.971792 | 3.977217 | 3.96875, 3.984375 | 111 |

ID 111 crosses the BF16 midpoint of 3.9765625. Flex takes the lower ID
on a tie. Arc has one winner here. Both outcomes respect the greedy rule.
Introducing a tolerance would turn distinct scores into ties.

The three untrained checkpoints showed 75 different first maxima across
6,144 positions. Of those, 72 involved a tie and three reversed the order
of two distinct scores. A separate replay covered all 75, the three
changed rows on the original Arc-trained checkpoints and the one row
above. Both candidates on both devices rounded to the nearest BF16 value
in all 316 checks. The result locates the differences upstream of the
output head. It does not establish bitwise equivalence across backends.

### Locating the first difference

A second replay captured the first three projection matrices and their
inputs for that 25M batch. The BF16 operands were identical. The two
backends disagreed on 30 of 196,608 output elements. Two accumulation
orders reproduced **every element** of those three projections on the
respective backends, including all 30 differences.

- The Flex replay added each product to an f32 accumulator in order
  within each block of up to 512 products. It added the block results
  in f32. The 25M projection fit in one block.
- The Arc replay summed each consecutive group of 16 products in f64,
  added it to the accumulator and rounded the result to f32 after each
  group.

Both replays rounded the final sum to BF16. This explains the observed
differences with finite-precision accumulation. It does not prove the
internal instruction sequence.

Applying the same check at 100M and 350M reproduced 327,680 and 425,984
outputs per backend. Flex used two blocks of 512 for width 1,024 in
the replay and blocks of 470, 470 and 468 for width 1,408. At 100M the
inputs agreed and 39 output values differed. At 350M the first RMS
normalization already yielded seven different BF16 inputs among 360,448.
Both replays used the operands actually read from their backend. Feeding
both orders the Flex operands reduced the 350M difference from 1,418
projection outputs to 90.

The 350M embedding values and normalization weights matched exactly.
Before casting to BF16, the maximum absolute difference from an f64 RMS
normalization was below 0.00000121 for Arc and 0.00000049 for Flex. Each of
the seven differences occurred at a BF16 rounding boundary. Rounding
the actual f32 results to nearest even reproduced all 360,448 BF16
inputs on each backend. These experiments explain the first forward
differences. They do not reconstruct the entire backward pass or the
later training trajectory.

### Cached inference with real tokens

To exercise more than repeated tokens, a separate replay fed the true
continuations of the same three prompts through the KV cache. The 96
targets per model included 64 distinct IDs. Within each backend, cached
and full-forward choices agreed at all 576 positions across six checkpoints.
Between backends they agreed at 575. The only exception was the same
25M row 74, ten positions after the 64-token prefix. Its cached output
head received 170 different hidden values out of 512. Recomputing the
products in f64 and rounding to BF16 reproduced all 1,024 cached scores
on each device, including the two scores in contention.

The regular release CLI also evaluated the three Flex-trained checkpoints
on each device. All six cross-entropies agreed with the results from saved
logits to the four decimal places the CLI prints.

## Workload

The machine ran Linux 7.3.6 and Mesa 26.3.2 with an Intel Arc B580
(8086:e20b, Xe, Vulkan/SPIR-V) and a Ryzen 9 7900 CPU (Flex). The build
used rustc 1.96.1, the default release features, the locked local stack at
`5df50ee110` and the VRAM and clipping fixes. Training and inference used
explicit device selectors. The primary measurements ran in sequence on a
shared desktop. Background applications remained active.

| Target | Parameters | Layers | Width | Query / KV heads | FFN width |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25M | 24,656,384 | 8 | 512 | 8 / 2 | 1,536 |
| 100M | 100,169,984 | 9 | 1,024 | 16 / 2 | 2,816 |
| 350M | 350,793,472 | 17 | 1,408 | 22 / 2 | 3,840 |

Each pair started from the same Flex-initialized f32 weights. Each run used
the same 1,024-token vocabulary, tied embeddings, 128-token context,
batch size 2, 10% dropout, one batch per update and AdamW with weight decay
0.1. The peak learning rate was 0.0001 with eight warmup steps and cosine
decay. The [mixed precision implementation](gpu-verification.md#what-runs-in-bf16)
uses BF16 matrix inputs and outputs. Parameters, optimizer state and
residuals stay in f32. The existing [Arc prefill adjustment](bf16-convergence.md#greedy-and-arc-follow-up)
also applies to validation.

The first 8,194 tokens of the [expanded Rust corpus](bf16-convergence.md#reproduction)
yielded 56 training and eight validation windows. Three passes gave
21,504 next-token predictions per run. An independent corpus supplied
2,048 held-out predictions. This measures early learning on a small repeated
dataset. It cannot establish final model quality or convergence over a
full training budget.

## Memory accounting

`devices --json` and `/api/devices` used to report 268,435,456 bytes on this
card. That value came from a logical device's single-buffer limit. Summing
device-local Vulkan heaps on the discrete adapter gives 12,809,404,416 bytes
(11.93 GiB), matching both `vulkaninfo` and the Xe driver. This is usable
capacity. The free budget varies with other activity. An unknown dedicated
capacity is reported as null.

Linux `/api/telemetry` now queries Xe memory regions through the render
node, summing used and total bytes for VRAM only. The server and a separate
C program using the system's `drm/xe_drm.h` both reported 9,316,782,080
bytes in use across the card during the original 350M run. This includes other
processes.

For the tables, a separate monitor sampled each benchmark process at
roughly 50 ms intervals, deduplicating DRM file descriptors by client ID
for PCI device 0000:03:00.0 and summing resident VRAM on its Xe clients.
Host memory uses the process RSS high-water mark from /proc. Peaks cover
the whole process, including initialization, validation and any saving or
readback. The samples can miss brief peaks. Host RSS and GPU residency are
reported separately.

After that process exited, both device-wide readings fell to
1,330,159,616 bytes. The drop was 7,986,622,464 bytes, within 56 KiB of
the independently sampled 7,986,565,120-byte process peak.

## Verification and limits

- The locked release build passed. The regular build and the isolated
  benchmark build produced identical executables. The full application
  test suite passed all 137 tests, including ignored hardware tests,
  with the default features and one test thread.
- All 132 Burn optimizer library tests passed with Flex enabled. An
  initial invocation with no execution backend failed. The new Arc
  clipping regression failed on the old reduction and passed on the fix.
- Clippy completed with warnings in the integrated stack. The stack
  verification script checked all workspaces. Cargo metadata reported 79
  local packages for the application and the active dependency tree
  contained no external copies of those packages.
- A 350M Flex inference process was interrupted. Its partial results were
  excluded. The complete rerun agreed byte for byte on the saved logits
  available from the interrupted run.
- This comparison covers one B580, one CPU and a single training run for
  each primary configuration. Rates are observations on this machine.
  The tests do not cover other drivers, other GPUs, multi-GPU training
  or longer contexts.

## Reproducing the measurements

The application and library checks used these commands.

```sh
cargo build --release --locked
target/release/noctambulo-llm devices --json
cargo test --release --locked -- --include-ignored --test-threads=1
cargo test --manifest-path stack/burn/Cargo.toml --release --locked \
  -p burn-optim --features burn-core/flex --lib -- --test-threads=1
cargo clippy --release --locked --no-deps --tests
bash tools/verify-stack.sh --workspaces
```

Check `devices --json` for the local selector. Set `RAYON_NUM_THREADS=8`
and `OPENBLAS_NUM_THREADS=1`.
The [previous corpus recipe](bf16-convergence.md#reproduction) specifies the
source revision, file order and tokenizer training. SHA-256 digests for
this trial are below.

| File | SHA-256 |
| --- | --- |
| Tokenizer | `a3122399b25d2454d483dd9617116c0cba6422c5a02e6b9aae697fad493f8372` |
| Expanded training data | `1b43469bb46ef73e622404598139f7eb7fd6851c6c495294f7b725777e9076bb` |
| Held-out text | `b5e7ef2395496fde03f15a1f1f7514940a07c883d41af575a13b54976604c46f` |
| 25M starting weights | `05846c2371030414227aabce333c83b19dc27a676bf862b513de854079d5bcb9` |
| 100M starting weights | `449241425247040d2a07e28b5caaaad5bfcfce40ce55ffbbca625b9e7aa57378` |
| 350M starting weights | `0565f8c7433e695988643d2d5007394b2412ee413e1ad51dfec3e6d5b8526ede` |

In separate working directories with the common `custom_tokenizer.json`,
initialize once per size, then train once on each device. Use absolute
paths for `CLI`, `DATA`, `INITIAL` and `MODEL`. The example shows 25M.
Set width, query heads and depth from the workload table for the other
sizes. Copy only `model_output/config.json` and `model_output/model_weights.bpk`
to the shared initial directory. A fresh initialization and native dropout
will introduce variation.

```sh
"$CLI" --device flex train --dtype bf16 --epochs 0 \
  --file "$DATA/expanded.txt" --max-tokens 8194 --val-split 0.125 \
  --batch-size 2 --n-ctx 128 --n-embd 512 --n-head 8 --n-kv-head 2 \
  --n-layer 8 --dropout 0.1

# Run the following commands with DEVICE='vulkan:discrete(0)' and DEVICE=flex.
"$CLI" --device "$DEVICE" train --dtype bf16 --resume "$INITIAL" \
  --file "$DATA/expanded.txt" --max-tokens 8194 --val-split 0.125 \
  --epochs 3 --batch-size 2 --grad-accum 1 --lr 0.0001

"$CLI" --device "$DEVICE" eval --dtype bf16 --model-dir "$MODEL" \
  --file "$DATA/heldout.txt" --max-tokens 2049 --eval-batch-size 2
```

The CLI runs reproduce the workload and give aggregate losses. Fine-grained
timings, mask controls and full logit comparisons used a separate release
probe. None of the instrumentation changes the shipped model or training
loop.
