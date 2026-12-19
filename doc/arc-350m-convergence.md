# 350M BF16 training on Arc B580 and Flex with dropout

The [longer single-pass comparison on fresh text](arc-350m-fresh.md)
records four completed 2,240-update Arc runs and the partial Flex reference.

On December 18, 2026, **epoch-average training and validation losses fell
in every epoch of all nine runs**. With native dropout, the Arc-trained
checkpoints averaged **5.42441** nats per token on independent text. Flex
averaged **5.42478**. The mean difference was small because individual
seeds moved in opposite directions. With the same dropout masks on both
devices, Arc averaged **5.44984**, or **0.02506 higher** than Flex.

This verifies sustained learning over four passes through a small corpus.
Three seeds cannot establish statistical equivalence or convergence to a
final model. The runs do show where losses differ, how much is attributable
to evaluation, and how sensitive the trajectory is to a single rounded value.

![Training loss, periodic held-out loss and per-update differences with identical masks for the three seeds. All runs improve across epochs. The largest spikes occur in epoch two.](arc-350m-convergence.svg)

[Download every training loss and learning rate](arc-350m-losses.csv).
The plotted training lines average 14 updates. The bottom row uses
individual updates. The vertical grid lines mark epoch boundaries.

## Final checkpoints on a common evaluator

The holdout and validation scores use **Flex for evaluation** with dropout
disabled. Lower cross-entropy is better. Differences subtract the
corresponding Flex-trained score before rounding. “Native” uses Arc's own
dropout generator. “Matched” uses Flex's masks on Arc, with all model
computations and updates on Arc.

| Seed | Initial | Flex | Arc native | Native − Flex | Arc matched | Matched − Flex |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 | 7.17610 | 5.49235 | 5.44516 | −0.04719 | 5.51816 | +0.02581 |
| 137 | 7.14028 | 5.41366 | 5.42138 | +0.00772 | 5.41093 | −0.00273 |
| 811 | 7.17542 | 5.36832 | 5.40668 | +0.03836 | 5.42042 | +0.05210 |
| Mean | 7.16393 | 5.42478 | 5.42441 | −0.00037 | 5.44984 | +0.02506 |

The 12,288-position holdout includes the 2,048 predictions used for
periodic scoring. On just the **10,240 additional positions**, Flex
averaged 5.43997, native Arc 5.44153 and matched Arc 5.46593. The mean
absolute paired difference over the full holdout was 0.03109 for native
Arc and 0.02688 with matching masks. Each number uses the last checkpoint,
without selecting the most favorable epoch.

| Seed | Validation on Flex, Flex / native / matched | Epoch 4 training, Flex / native / matched |
| ---: | ---: | ---: |
| 47 | 4.8790 / 4.7181 / 4.9457 | 4.3651 / 4.2083 / 4.4801 |
| 137 | 4.6382 / 4.6791 / 4.6419 | 4.1180 / 4.1429 / 4.1273 |
| 811 | 4.6966 / 4.7636 / 4.7949 | 4.1821 / 4.2915 / 4.2656 |
| Mean | 4.7379 / 4.7203 / 4.7942 | 4.2217 / 4.2142 / 4.2910 |

Validation used the separate 4,096 predictions at the end of the input
split. Reloading the same checkpoint on both devices changed this CLI
score by at most 0.0002 at the displayed precision. The maximum difference
on the full 12,288-position holdout was 0.0002113 nats across all 12
initial and trained checkpoints.

The predictions still differ occasionally. Of 110,592 teacher-forced
positions across the nine trained checkpoints, 243 changed top token
between devices under lowest-ID argmax. The two candidates tied for the
maximum on one backend in 239 cases. In the other four, both margins
were exactly 0.03125, one BF16 step at those logits. The winning scores
swapped order. These are comparisons of saved logits with identical input
tokens. They do not measure free-running generation.

## Why the curves separate

Within each seed, both devices used the same initialization, minibatch
order and learning rate. All 68,544 paired dropout calls matched in
sequence number, element count, zero count and mask hash. Each update
used 17 attention masks of 720,896 elements and 34 residual or MLP masks
of 360,448 elements. The measured dropout fractions ranged from 9.9995%
to 10.0002%. A separate four-update check per seed measured 9.9967% to
10.0042% dropout in 612 native Arc masks. Logging the masks reproduced
the corresponding uninstrumented dropout losses.

| Seed | Median absolute matched gap | Largest gap | Update | Flex loss | Matched Arc loss | Cosine of weight changes, native / matched |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 | 0.03292 | 1.07703 | 177 | 5.29121 | 6.36824 | 0.59468 / 0.82650 |
| 137 | 0.01534 | 1.83972 | 169 | 7.25210 | 5.41238 | 0.65556 / 0.87552 |
| 811 | 0.02214 | 2.14981 | 140 | 5.87920 | 8.02901 | 0.66921 / 0.81786 |

The cosine compares the vectors of parameter changes since initialization
against Flex. In every main run all 206 parameter tensors changed and
all 350,793,472 weights and both corresponding AdamW moments were finite.
All second moments were nonnegative and all 206 optimizer counters
reached 448. The saved shuffle state matched within every seed.

### Replaying the spikes

For seed 47, the probe saved both sets of weights **before** updates 64,
137, 138, 149, 177 and 190, plus the two input windows and all 51 masks
for each update. The two repeat runs reproduced the same masks byte for
byte at these steps. Replaying a checkpoint on its original device
reproduced every training logit. Evaluating both checkpoints on both
devices separates the effect of the weights from the evaluator.

| Update | Flex weights on Flex | Flex weights on Arc | Matched Arc weights on Flex | Matched Arc weights on Arc |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 5.73563 | 5.73556 | 5.73530 | 5.73523 |
| 137 | 7.74179 | 7.74261 | 7.64970 | 7.65011 |
| 138 | 5.59930 | 5.59893 | 6.04128 | 6.03893 |
| 149 | 7.23358 | 7.23379 | 6.54411 | 6.54431 |
| 177 | 5.29121 | 5.29079 | 6.36814 | 6.36824 |
| 190 | 5.45344 | 5.45332 | 5.45221 | 5.45216 |

The largest difference for identical weights and the original masks was
0.00235. Across all 120 pairs, including eight fresh sets of masks and
a dropout-disabled pass per checkpoint, the largest was 0.00709. At
update 177 the gap of 1.077 followed the trained weights between devices.
Disabling dropout for that batch still gave 5.28247 versus 6.31208 on
Flex. At update 137 the original Flex spike split into losses of 5.585
and 9.899 for the two windows.

To check whether the selected examples were representative, Arc also
scored all 224 training windows at each of those 12 checkpoints with
dropout off. Using 7 nats as a descriptive cutoff, no window exceeded
it before update 64. Before update 137, **51 windows** exceeded it with
Flex weights and **43** with matched Arc weights. By update 177 the
counts were two and five, and by 190 both were zero. The high losses
affected many windows during a short part of training on both devices.

### How much can one BF16 step change?

On the first training batch of each seed, Flex and the matched Arc
control had identical input embeddings and masks. The first measured
difference was already present in the
f32 mean of squares in [RMS normalization](../src/model/layers.rs).
The largest absolute difference was 2.04 × 10⁻¹⁰. Against an independent
f64 calculation the maximum relative error in that mean was below
4.42 × 10⁻⁷ on both devices. The normalized values differed by at most
9.54 × 10⁻⁷. Rounding to BF16 then produced adjacent representable
values at 10, 1 and 4 of 360,448 positions for seeds 47, 137 and 811.
Of those 15 positions, Arc's rounded value was closer to the f64 result
at 11 and Flex's at four. The casts received different f32 inputs.

In a separate Arc run, the probe moved the first kept residual projection
element at update one from −0.033935546875 to −0.0341796875. This is a
single BF16 step. The other entries were unchanged. All 22,848 mask
records, batch order and learning rates matched the seed-47 Arc control.
That one change moved the loss at update 177 by **1.02784 nats** on Arc
alone. Final held-out loss moved from 5.51816 to 5.49291, a change of
−0.02525. The test demonstrates sensitivity at the observed scale. It does
not attribute every difference to RMS normalization.

The two validation fixes leave dropout, clipping, matrix products,
optimizer and learning rate unchanged. The residual differences
between independently trained weights remain measurable. A larger seed
sample on fresh text would be needed to estimate a systematic training
bias beyond these trials.

## Two validation fixes

The nine main runs started at `685f74af0c`. Early stopping was off. The
validation metrics did not feed the optimizer or the learning rate schedule.
The plot and epoch histories retain the measurements as recorded. The
final comparisons reload the weights on plain inference devices.

- At an epoch boundary, the trainer copied the best loss into the resume
  state **before** evaluating that epoch. The first intermediate sidecar
  had no best loss. The second still listed 5.60434 after the model had
  reached 5.29415. The final save could hide the error when it used the
  same directory. [The trainer](../src/train/loop_runner.rs) now persists
  the updated minimum (`7f66dc084f`).
- [Validation](../src/train/eval.rs) and epoch previews now use the
  plain device that corresponds to the validation model (`156ee4b730`).
  Flex selected a different softmax path for inputs on the autodiff
  device. On the first 256 holdout positions per seed, the first attention
  scores were identical. The probabilities differed by at most
  5.961 × 10⁻⁸ in f32, changing 4, 4 and 8 entries after BF16 rounding.
  The corrected Flex probe reproduced all 2,097,152 standalone initial
  logits on the 2,048-position check for seed 47.

After the fixes the seed-47 native Arc repeat reproduced all 448 training
losses, four validation losses and 350,793,472 final weight values exactly.
The corrected Flex and matched Arc diagnostic repeats reproduced their
original first 190 losses and 9,690 mask records each. In separate
two-update tests with the normal release CLI and a distinct checkpoint
directory, the two saved training states matched. Validation and standalone
evaluation agreed to the CLI's four decimals on 512 positions, 7.1002 on
Arc and 7.1362 on Flex. These small checks compared each backend against
itself with its own dropout stream.

Both [regression tests](../src/train/tests.rs) failed before the fixes.
The default-feature release suite passed all 139 tests, including the
hardware-dependent Vulkan tests.

## How to repeat the comparison

The model and text sources follow the [84-update benchmark](arc-bf16-benchmarks.md#reproducing-the-measurements)
and [corpus recipe](bf16-convergence.md#reproduction). The Arc B580 ran
Vulkan/SPIR-V. Flex ran on a Ryzen 9 7900. Multiple CPU jobs ran at the
same time, so these runs do not measure throughput.

- Each seed starts from its own Flex initialization with only
  `config.json` and `model_weights.bpk`. A second seed-47 initialization
  reproduced every parameter. The other seeds changed 171 of the 206
  tensors. The model has 17 layers, width 1,408, 22 query heads, two KV
  heads, a 3,840-wide feed-forward layer, tied embeddings and a 1,024-token
  vocabulary. [BF16 matrix products](gpu-verification.md#what-runs-in-bf16)
  use f32 master weights, residuals and optimizer state.
- The first 32,770 tokens of the expanded corpus give 224 training windows
  and 32 validation windows. Each batch contains two 128-position windows.
  Four shuffled epochs give 448 AdamW updates and 114,688 predictions per
  run, 5⅓ times the earlier 84 updates. The rate warms up for 44 updates
  to 0.0001 and decays to 0.00001 by cosine schedule. Weight decay is 0.1.
  Each tensor uses the existing 1.0 norm clipping threshold.
- The independent text comes from different source files. At initialization
  and every 56 updates the probe measured its first 2,048 positions. Each
  final and initial checkpoint was then scored on both devices over 12,288
  positions, comprising those 2,048 plus 10,240 additional positions.
  The analysis checks identical target IDs, finite BF16 logits and
  recomputes cross-entropy with f64 log-sum-exp.
- The CLI has no training seed flag. For `s` in 47, 137 and 811, isolated
  release probes seeded the Flex initializer with `s`, the shuffle with
  `100000 + s` and dropout once after model loading with `200000 + s`.
  They recorded losses, sample indices and mask counts without changing
  the schedule or optimizer. The primary Arc path called the existing
  dropout layer. For the control, Flex generated the same sequence of
  Bernoulli masks as in the Flex reference and transferred them to Arc.
  The forward pass, backward pass and AdamW updates still ran on Arc.
  The probes are separate from the shipped executable.

The underlying CLI arguments are below. Run each case in its own directory
with the common tokenizer. Supplying these flags alone gives a new random
trial. Exact stream control also requires the seed instrumentation above.

```sh
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$bin" --device flex train --file "$expanded" --max-tokens 32770 \
  --val-split 0.125 --epochs 0 --batch-size 2 --n-ctx 128 --n-embd 1408 \
  --n-head 22 --n-kv-head 2 --n-layer 17 --dropout 0.1 --dtype bf16
# Use only config.json and model_weights.bpk as the common starting point.
# Set device to flex or 'vulkan:discrete(0)' after checking devices --json.
"$bin" --device "$device" train --file "$expanded" --max-tokens 32770 \
  --val-split 0.125 --epochs 4 --resume "$initial" --batch-size 2 \
  --grad-accum 1 --lr 0.0001 --dtype bf16
"$bin" --device flex eval --model-dir "$trained" --file "$heldout" \
  --max-tokens 12289 --eval-batch-size 2 --dtype bf16
```

Several auxiliary jobs exited with signal 143 during the experiment.
Incomplete evaluations were rerun. The single-value control was interrupted
during the final optimizer save and repeated from initialization. The
completed repeat reproduced all 448 losses, four validation scores and
final holdout logits of that attempt. Only the completed runs contributed
to the tables.
