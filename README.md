# Event Maritime Flow

Event cameras have little labelled data, so optical-flow networks for them are often trained on simulated events. This
repository measures the cost of that choice. The same network is trained on real events of the Multi Vehicle Stereo
Event Camera dataset (MVSEC) and on events that the v2e simulator makes from the frames of the same camera, with the
same ground-truth flow. Both are tested on real events. A second part applies the pipeline to maritime video, from the
Singapore Maritime Dataset (SMD) and LaRS, where no ground-truth flow exists.

![Events, ground truth and predicted flow on MVSEC](assets/demo.gif)

*40 consecutive windows of MVSEC `outdoor_day1`. Top: real events, v2e events of the same windows, ground-truth flow.
Bottom: flow predicted from the real events by the networks trained on real events (`real_sup`) and on v2e events
(`v2e_fixed_sup`), inside the evaluation region. Derived from MVSEC (Zhu et al., RA-L 2018), CC BY-SA 4.0; the
animation is shared under the same license.*

## Results

### Real test events with ground-truth flow

End-point error (EPE) in pixels on `outdoor_day1`, for windows of 1 and 4 camera frames (797 and 794 windows). Only
pixels with events count. Brackets give the 95% bootstrap interval over windows. The trained networks are means of
three seeds. The test range is short: 17.5 s of driving, or about 18 bootstrap blocks of 1 s.

| Model | Training events | EPE, dt = 1 | EPE, dt = 4 |
| --- | --- | --- | --- |
| Zero flow | none | 0.890 [0.800, 1.004] | 3.458 [3.135, 3.868] |
| Contrast maximisation | none | 0.885 [0.779, 0.999] | 1.554 [1.269, 1.646] |
| E-RAFT (released checkpoint) | real | 0.334 [0.287, 0.384] | 0.879 [0.704, 1.082] |
| `real_sup` | real | 0.346 [0.279, 0.427] | 0.971 [0.813, 1.170] |
| `v2e_fixed_sup` | v2e, calibrated threshold | 0.401 [0.344, 0.462] | 1.132 [0.973, 1.340] |
| `v2e_rand_sup` | v2e, randomised threshold | 0.416 [0.350, 0.495] | 1.094 [0.921, 1.302] |

![Simulator gap per sequence](results/figures/simulator_gap.png)

*EPE of the v2e-trained network minus EPE of the real-trained one on the same windows. Lines: 95% paired bootstrap
interval over windows. Pale bands: range over all pairings of single seeds; the self-supervised arms have one seed.*

- **On `outdoor_day1`, v2e training costs accuracy.** The gap is 0.055 px [0.024, 0.078] at dt = 1 and 0.161 px [0.064,
  0.246] at dt = 4. It is positive for all 9 seed pairings at both window lengths.
- **On DSEC-Flow, the order reverses.** DSEC-Flow is a driving dataset with a 640x480 event camera and 100 ms windows.
  Applied to three of its sequences without retraining, the v2e-trained network has the lower mean EPE: 4.599 vs 4.851,
  9.480 vs 9.788 and 3.845 vs 4.423 px. We computed no paired interval for these differences.
- **Randomising the contrast threshold does not measurably close the gap.** With randomisation the gap is 0.070 px
  [0.024, 0.119] at dt = 1 and 0.124 px [0.037, 0.220] at dt = 4.
- **Indoors, dt = 1 is not informative.** The supervised networks are at or near the EPE of zero flow on the three
  `indoor_flying` sequences. Averaged over the four sequences, the gap at dt = 1 is -0.019 px [-0.039, -0.0004], and
  its sign changes between seeds.
- **Self-supervised training shows no consistent gap.** With one seed per arm and dt = 1, v2e training is worse outdoors
  (0.105 px [0.057, 0.136]) and better on average over the four sequences (-0.160 px [-0.197, -0.128]). The indoor
  sequences dominate that average, and there both networks improve on zero flow by less than a third.
- **Simulated test data hides the gap.** On v2e test events of `outdoor_day1`, the difference at dt = 1 is -0.114 px
  [-0.158, -0.079], in favour of the v2e-trained network.

### Maritime events without ground-truth flow

These events are simulated from maritime video. Teacher-EPE is the distance to the flow of RAFT, a frame-based network,
run on the source frames, in pixels per frame interval. The flow warp loss (FWL) measures how sharply the flow aligns
the events (zero flow = 1, higher is better). Neither is accuracy. RAFT itself is unreliable on water and glint, and
the forward-backward check removes only part of its errors. SMD: three test videos. LaRS: 40 keyframe windows. The
`maritime_*` networks have one seed.

| Model | Training events | Teacher-EPE, SMD | Teacher-EPE, LaRS | FWL, LaRS |
| --- | --- | --- | --- | --- |
| Zero flow | none | 14.720 [13.387, 16.333] | 3.310 [1.842, 5.384] | 1.000 |
| Contrast maximisation | none | 4.914 [3.853, 6.785] | 1.723 [1.282, 2.276] | 1.508 [1.363, 1.669] |
| E-RAFT (DSEC checkpoint) | real, driving | 13.306 [11.993, 14.924] | 1.108 [0.833, 1.487] | 1.382 [1.251, 1.531] |
| `real_sup` | real, driving | 13.834 [12.495, 15.477] | 3.149 [1.804, 5.239] | 1.144 [1.090, 1.204] |
| `v2e_fixed_sup` | v2e, driving | 14.973 [13.557, 16.775] | 2.978 [1.704, 5.056] | 1.168 [1.105, 1.236] |
| `maritime_selfsup` | v2e, maritime | 11.827 [10.620, 13.444] | 2.481 [1.629, 4.005] | 1.446 [1.362, 1.538] |
| `maritime_teacher` | v2e, maritime | 10.790 [9.425, 12.647] | 1.505 [0.792, 2.722] | 1.322 [1.234, 1.422] |

`maritime_teacher` is trained on this teacher's flow. `maritime_selfsup` and contrast maximisation optimise objectives
close to FWL. On the fast motion in SMD, every trained network stays far from the teacher. In the simulated LaRS
events, water covers 0.496 of the pixels and receives 0.276 of the events, 0.555 [0.341, 0.993] times its share of the
area. This describes v2e, not a real sensor; 38 of the 40 clips are labelled moderate waves.

### Export and timing

On 200 real MVSEC windows, the fp32 ONNX graph of `real_sup` differs from PyTorch by at most 7.32e-05 px. The fp16
versions exceed the 0.05 px tolerance (9.34e-02 px with the CUDA provider, 9.57e-02 px with TensorRT). At 346x260 with
100,000 events per window, the median time from events to flow is 11.842 ms in PyTorch and 12.352 ms in ONNX Runtime
fp32 on an RTX A4000. The ONNX Runtime figure is a sum of separately timed stages. These are GPU timings of the network
and its input, not of an event sensor.

All sequences, metrics and input representations are in [results/TABLES.md](results/TABLES.md).

## Method

- **Matched training data.** MVSEC records frames and events through one lens, so v2e events share the pixels and the
  ground truth of the real events. All MVSEC networks train on the same four 60 s clips of `outdoor_day2`.
- **Network.** An EV-FlowNet-style U-Net with 13.3 M parameters. Input: a 5-bin voxel grid of one window. Output:
  forward flow in pixels over the window.
- **Calibration.** The v2e contrast threshold is chosen on a 60 s tune slice of `outdoor_day2`, by matching event
  statistics among settings without a lag. `v2e_rand_sup` draws the threshold per clip from a range around that value.
- **Losses.** The `*_sup` arms use masked multi-scale EPE. The `*_selfsup` arms use an average-timestamp contrast loss
  without labels. `maritime_teacher` uses RAFT flow where forward and backward flow agree.
- **Selection.** The training epoch and the baseline's parameters are chosen on the tune slice, never on test data.
- **Statistics.** Moving-block bootstrap with 1 s blocks and 1000 resamples; LaRS intervals resample clips.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/evflow/io/` | MVSEC, DSEC, SMD, LaRS and v2e readers, HDF5 event store |
| `src/evflow/events/`, `flow/` | Event representations, flow metrics, warped-event images |
| `src/evflow/sim/` | v2e runner, calibration, corpora, event statistics |
| `src/evflow/models/`, `losses/`, `train/` | U-Net, contrast maximisation, E-RAFT, losses, training loop |
| `src/evflow/eval/`, `teacher/`, `maritime/`, `export/` | Evaluation, RAFT teacher, sea-clutter study, ONNX |
| `configs/`, `splits/` | Settings, data sources, train/tune/test splits |
| `scripts/` | Command line tools and the pipeline scripts |
| `results/` | Result files, tables and figures |

In the result files, `tier` says what a number is measured against: `T1` real events and ground truth, `T2` v2e events
and ground truth, `T3a` maritime events and the RAFT teacher, `T3b` maritime events alone.

## Installation

Requirements: Linux, Python 3.11, [uv](https://docs.astral.sh/uv/) and `ffprobe`. Training, v2e and the latency
benchmark need an NVIDIA GPU.

```bash
git clone https://github.com/kbasak01/event-maritime-flow.git
cd event-maritime-flow
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
uv pip install -e . --no-deps
cp configs/paths.local.yaml.example configs/paths.local.yaml    # then set the absolute paths
```

v2e and the GPU build of ONNX Runtime run in their own environments:

```bash
scripts/setup_external.sh v2e    # to simulate events
scripts/setup_external.sh ort    # for ONNX parity and latency
```

## Usage

Rebuild the tables and figures from the result files (no data or GPU needed):

```bash
make tables figures
```

Evaluate the released weights on the real MVSEC test events:

```bash
python scripts/fetch_data.py --only mvsec     # 87 GB
scripts/download_weights.sh
for s in indoor_flying1 indoor_flying2 indoor_flying3 outdoor_day1; do
    python scripts/convert_events.py mvsec --sequence $s
done
scripts/evaluate.sh headline                  # results/eval/<arm>/<seed>/*.json
```

Run everything from scratch:

```bash
python scripts/fetch_data.py                  # all datasets; see below for LaRS
python scripts/convert_events.py mvsec --sequence outdoor_day2
scripts/calibrate_v2e.sh                      # optional, the chosen values are in configs/v2e_profiles.yaml
scripts/convert_mvsec.sh                      # event stores, v2e events, ground-truth cache
scripts/convert_maritime.sh                   # v2e events and RAFT flow for SMD and LaRS
scripts/train.sh main && scripts/train.sh ablation && scripts/train.sh maritime
scripts/evaluate.sh mvsec                     # networks and baselines, writes results/eval/*.json
scripts/evaluate.sh maritime
python scripts/fidelity_report.py             # event statistics, real vs v2e
scripts/export_bench.sh                       # ONNX export, parity, latency
make tables figures
```

## Data and weights

`scripts/fetch_data.py` downloads into `data/`; `--only` takes `mvsec`, `dsec`, `eraft`, `smd` or `lars`.

| Dataset | Use | Terms |
| --- | --- | --- |
| [MVSEC](https://daniilidis-group.github.io/mvsec/) (87 GB) | training, main evaluation | CC BY-SA 4.0 |
| [DSEC-Flow](https://dsec.ifi.uzh.ch) (3 sequences, 2 GB) | zero-shot evaluation | CC BY-SA 4.0 |
| [LaRS](https://lojzezust.github.io/lars-dataset/) (30 GB) | maritime events, class labels | CC BY-NC 4.0 |
| [SMD](https://sites.google.com/site/dilipprasad/home/singapore-maritime-dataset) (on-board, 1.5 GB) | maritime events | none stated, research use |

LaRS needs its request form. Put the annotation, image and sequence zips into `data/lars/_archives/` under the names in
`configs/data_sources.yaml`, then run the script to extract them. `eraft` holds the E-RAFT checkpoints.

The [v1.0 release](https://github.com/kbasak01/event-maritime-flow/releases/tag/v1.0) has the nine checkpoints of the
first table (three arms, three seeds, 0.5 GB). `scripts/download_weights.sh` stores each as `runs/train/<run>/best.pt`.
The other networks, including those trained on maritime data, have to be retrained.

## Limitations

- One training recording and one network. The gap is clear on one outdoor test sequence and reverses on DSEC-Flow.
- The bootstrap intervals cover windows, not training seeds. The spread between seeds is often larger.
- The calibrated v2e events do not reproduce the statistics of the test recordings. The mean normalised distance is
  0.486 (Wasserstein-1 over standard deviation) on the tune slice, 1.467 on `outdoor_day1` and 2.294 to 2.490 indoors,
  where v2e emits 2.7 to 2.9 times the real event rate.
- v2e's photoreceptor lowpass is off, because it delays the events by half a frame. A lag of about 0.375 frame remains
  on `outdoor_day1` and 0.125 frame on the other recordings. v2e also places the events of a pixel in a fixed time
  pattern between frames, which real sensors do not have.
- v2e inherits the dynamic range, blur and frame rate of the source video. Nothing here says how a real event camera
  handles glare or high dynamic range at sea.
- LaRS documents no frame rate; 30 fps is assumed. LaRS frames that are not 16:9 are stretched to 640x360.

## License

The code is under the [MIT License](LICENSE). Other parts have their own terms:

| Part | License |
| --- | --- |
| Released weights (trained on MVSEC) | [CC BY-SA 4.0](WEIGHTS_LICENSE.md) |
| `assets/demo.gif` and the MVSEC figures in `results/figures/` | CC BY-SA 4.0, derived from MVSEC |
| `src/evflow/models/eraft_ref/` (E-RAFT, from RAFT) | MIT and BSD-3-Clause, see its `LICENSE` |

## References

- MVSEC: Zhu et al., IEEE RA-L 2018. Ground-truth flow and EV-FlowNet: Zhu et al., RSS 2018.
- DSEC: Gehrig et al., IEEE RA-L 2021. E-RAFT: Gehrig et al., 3DV 2021. RAFT: Teed and Deng, ECCV 2020.
- v2e: Hu, Liu and Delbruck, CVPR Workshops 2021. Super SloMo: Jiang et al., CVPR 2018.
- LaRS: Žust, Perš and Kristan, ICCV 2023. SMD: Prasad et al., IEEE T-ITS 2017.
- FWL, threshold randomisation: Stoffregen et al., ECCV 2020. Average-timestamp loss: Hagenaars et al., NeurIPS 2021.
- Contrast maximisation: Gallego et al., CVPR 2018. Event collapse: Shiba et al., Sensors 2022.

## Author

Kumardip Basak
