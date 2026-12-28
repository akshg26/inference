# Routing transformer inference across CPU and GPU with MAX

Can the CPU help an Apple GPU finish a transformer block faster? I built a synthetic decoder block in Modular MAX, measured different ways to divide its feed-forward layer, and trained a small PyTorch model to predict the latency of each placement.

**Row splitting sometimes helped.** On a validation workload with 16 sequences of 192 tokens, the router assigned 62.5% of the rows to the CPU. That configuration took 7.014 ms at the median, compared with 8.143 ms on GPU alone. The best measured split took 6.783 ms. On the first 13 test workloads, the router beat GPU-only twice and tied it eleven times. The demo shows both outcomes and lets you impose a weight budget.

## Try it

Run from this directory. The router needs only the bundled ten-input checkpoint and the workload dimensions. It needs no GPU, model download or training. I used Python 3.13 and PyTorch 2.15.0. For a standalone checkout, create an environment once.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In the ML Playground workspace, use `source ../../.venv/bin/activate` instead.

### Offline · Evaluate the router

```sh
python demo.py --offline
```

The demo scores every available test workload and shows the predicted winner, fastest measured placement and regret. Accuracy counts exact wins. Mean absolute error (MAE) covers all candidate predictions. Compare mean regret against always using the GPU. Recorded timings supply the ground truth and never enter the model inputs.

### Online · Route and run an unseen shape

On Apple Silicon, install Pixi, Xcode and the Metal toolchain. The [Pixi lockfile](pixi.lock) targets osx-arm64. Keep the PyTorch environment active.

```sh
pixi install --locked
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export TOOLCHAINS=com.apple.dt.toolchain.Metal

python demo.py --online --shape 6x384x512x2048
python demo.py --online --shape 3x80x256x1024 --budget-mb 1
```

Supply batch × sequence × hidden × expansion. The optional budget is in MiB and limits logical GPU MLP weights. Online execution needs no benchmark CSVs.

1. The [router](src/scheduler/router.py) generates GPU-only, seven row shares and eight feature shares in 12.5-point steps. It removes duplicate allocations and filters by budget before prediction.
2. The [feature builder](src/scheduler/dataset.py) computes ten inputs from the actual integer allocations. PyTorch scores all feasible placements together. The demo prints the lowest predicted latency and the corresponding CPU and GPU allocations.
3. A [Pixi process](benchmarks/run_selected.py) creates seed-0 synthetic inputs and weights, compiles the selected MAX graph and checks its output against NumPy. It reports setup separately from median latency over 30 calls after five warmups. Each call includes host readback. Routing, compilation and reference checks are outside the timed calls.

Batch 6 was absent from training. For the first command the model assigns 576 of 2,304 rows to the CPU. For the second it assigns 640 of 1,024 features to the CPU. Both placements passed [numerical checks](results/environment.md). Only the selected graph runs, so the online demo cannot establish whether another placement would be faster.

## What gets split?

The [block](src/runtime/transformer.py) has single-head causal attention, two pre-normalizations, residual connections and a ReLU MLP. Attention, normalization and residuals stay on GPU. There is no KV cache, text generation or pretrained language model. A one-token sequence is a simplified workload.

- **GPU-only** keeps the entire block on the accelerator.
- **Row split** divides independent token rows after attention. Each device uses both full MLP matrices. Concatenating outputs in token order restores the result.
- **Weight split** gives both devices the same tokens. Each gets matching columns of the up projection and rows of the down projection. Adding their partial outputs reconstructs the MLP because ReLU acts independently on each intermediate feature.

The budget counts logical float32 GPU MLP weights only. The default matrices occupy `2 × 256 × 1024 × 4 = 2,097,152` bytes. A 1 MiB cap excludes GPU-only and every row split. Even at zero bytes the GPU still executes attention. This is a placement constraint on a unified-memory machine. Peak memory and physical traffic were not measured.

## Build timeline and data provenance

Dates follow the saved artifacts and experiment notes from December 2026. The [original plan](docs/ORIGINAL_PLAN.md) also records options that remained proposals.

1. **Dec 21–22 · Establish feasibility.** On an Apple M4 Pro with 24 GB unified memory and 16 GPU cores, MAX 26.8 initially reported no accelerator. Installing the Metal toolchain enabled GPU and hybrid correctness checks. I staged inputs and inspected Instruments traces. CPU SGEMM samples overlapped GPU compute in a staged matmul. That observation applies to that run only. [Environment and trace evidence](results/environment.md)
2. **Dec 22 · Isolate matrix multiplication.** I implemented contiguous row partitioning, CPU/GPU runners and sequential and concurrent hybrids. I checked against NumPy and swept 1–512 rows with a 512 × 512 projection. The [50 configurations](results/raw/matmul/summary.csv) include setup, completed latency and transfer estimates. Overlap alone could not predict whole-block performance.
3. **Dec 23–24 · Move into a transformer.** I built a NumPy reference and MAX graphs, then checked the attention residual, MLP contribution and final output with relative tolerance 1e-4 and absolute tolerance 2e-4. On [two initial workloads](results/raw/block/summary.csv), 25% and 50% CPU row splits increased median latency by 57–83%. I added feature partitioning to study GPU weight capacity separately.
4. **Dec 25 · Broaden the workload.** The [calibration pilot](results/raw/router_pilot/calibration/summary.csv) covered 38 placements across eight shapes. GPU-only won six. Row splitting reduced p50 by 8.3% at 4 × 512 and 13.6% at 16 × 128. This motivated a shape-dependent decision.
5. **Dec 25 · Collect scheduler labels.** I generated the data locally. [NumPy](src/runtime/transformer.py) drew seed-0 float32 normal activations and projection weights scaled by the inverse square root of fan-in. The [collector](benchmarks/scheduler_data.py) reused identical inputs across placements. The [sweep](benchmarks/block_sweep.py) checked correctness, warmed each graph five times and interleaved 30 timed calls per placement in seeded random order. Timing includes final host readback. Each label is the median of those calls.
6. **Dec 26–27 · Learn a latency model.** After an early ridge prototype, I used a 9 → 16 → 8 → 1 ReLU network with 305 parameters. Inputs are the four shape dimensions, effective CPU fraction, weight-split flag, estimated CPU and GPU MLP FLOPs and transfer bytes. Each device's two projections cost roughly `4 × rows × hidden × assigned features` FLOPs. I normalized using training statistics, fit raw p50 in milliseconds with Adam and saved by validation MSE. The baseline saved epoch 293. GPU-only latency was overestimated, so I gave GPU-only examples 4× loss weight. The weighted baseline saved epoch 294. Both nine-input models were retired.
7. **Dec 27 · Investigate ranking errors.** Weighting reduced test MAE from 0.584 to 0.577 ms while mean regret rose from 55.08% to 56.60%. A small error can reverse the fastest two options. A later experiment added a GPU-only indicator and predicted log latency. Its saved epoch-300 model reached 1.21% validation regret. Across five exploratory seeds that approach ranged from 1.21% to 12.38%. [Experiment tables](docs/LATENCY_PREDICTOR_DISCUSSION.md)
8. **Dec 27 · Connect prediction to execution.** I selected the [ten-input log model](results/latency_predictor_log_gpu_weighted_4.pt) for the demo. It scores all budget-feasible placements together. The selected fraction or weight budget goes to the existing MAX runner. The evaluator exponentiates the predictions to recover milliseconds.

9. **Dec 27 · Route unseen shapes.** The first demo loaded placements from recorded profiles. I replaced that lookup with shape-based candidate generation and checked all ten features and GPU weight bytes against 800 recorded placements. The same path now handles known and unseen workloads.

### What the dataset contains

The [scheduler profiles](results/raw/scheduler) use batch sizes 1, 2, 4, 8 and 16, hidden widths 256 and 512, and expansion four times hidden. Each shape has GPU-only, seven CPU row shares from 12.5% through 87.5%, and eight CPU feature shares through 100%. All placements and repeats for a shape stay together.

| Partition | Shapes collected / planned | Median labels | Timed calls | Sequence lengths |
|---|---:|---:|---:|---|
| Train | 25 / 25 | 400 | 12,000 | Selected lengths from 1 to 512 |
| Validation | 20 / 20 | 320 | 9,600 | 48, 192 |
| Test snapshot | 13 / 20 | 208 | 6,240 | 96, 320 |

This snapshot contains 27,840 calls and 928 labels across 58 workloads. Each shape has a `samples.csv` and a `summary.csv`. Combined train and validation summaries duplicate the per-shape labels. The offline demo picks up new per-shape test summaries as collection progresses. The earlier matmul, block and pilot runs are separate experiments.

## Evaluate the router

```sh
python -m src.scheduler.evaluate results/latency_predictor_log_gpu_weighted_4.pt
python -m src.scheduler.evaluate results/latency_predictor_log_gpu_weighted_4.pt --test-dir results/raw/scheduler/validation
python -m unittest discover -s tests
python -m unittest tests.scheduler_model_check tests.demo_check
```

Regret is `100 × (selected measured p50 / best feasible measured p50 − 1)`, averaged equally over shapes. Zero means the fastest measured placement won. These comparisons allow all placements.

| Partition | GPU-only wins | Row-split wins | Weighted router exact wins | Router mean regret | Always-GPU mean regret |
|---|---:|---:|---:|---:|---:|
| Validation | 12/20 | 8/20 | 12/20 | 1.21% | 8.27% |
| First seven test shapes | 7/7 | 0/7 | 7/7 | 0.00% | 0.00% |
| Next six test shapes | 2/6 | 4/6 | 2/6 | 2.57% | 9.65% |
| All 13 test shapes | 9/13 | 4/13 | 9/13 | 1.18% | 4.45% |

The router and GPU-only each won nine times. On two other shapes the router chose a row split close to the optimum. For `2x320x512x2048`, it reduced recorded p50 from 5.699 to 4.966 ms (12.86%). For `4x320x512x2048`, it reduced p50 from 11.025 to 8.674 ms (21.32%). On the other two misses it stayed on GPU. The largest missed opportunity was `4x96x512x2048`, where GPU-only was 7.92% above the best split.

These are offline results for 13 of 20 planned test shapes. They exclude router and setup costs. Run `python demo.py --offline` for the latest coverage.

## Project guide

- [Benchmark commands](docs/BENCHMARKS.md) cover hardware setup, profiling, collection and training.
- [CPU offloading](docs/CPU_OFFLOADING.md) explains the matrix math and trade-offs. [Interview notes](docs/INTERVIEW_NOTES.md) walk through the block.
- [Runtime](src/runtime) contains MAX execution and NumPy references. [Scheduler](src/scheduler) contains parsing, normalization, models, training and evaluation.
- [Results](results) includes the selected checkpoint and raw CSVs for offline replay. Local Instruments traces and environments are excluded from Git.
