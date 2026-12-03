# 🤖 Graph-Recurrent VLA (GRVLA)
*LK-GRVLA — Geometry-based perception and recurrent control for robotic manipulation*

---

## 📌 Overview
Precision manipulation requires a robot to estimate object geometry under partial occlusion and continuously adapt its actions as the scene changes.
We present **LK-GRVLA**, a lightweight closed-loop manipulation policy that combines **RGB-D geometry, Lucas–Kanade (LK) surface tracking, a graph neural network (GNN), and a recurrent Mamba controller** without a learned image encoder in the control loop.

Our current implementation targets `PegInsertionSide-v1` in ManiSkill3, with **440,073 trainable parameters (0.44M)** across the tracker, GNN, and controller. The project name reflects the broader VLA research motivation; the current policy is geometry-conditioned and does not take language as input.

---

## 🌱 Why we built this
| Research challenge | Our approach |
| ------------------ | ------------ |
| **Repeated image encoding** can increase the cost of closed-loop perception | **Geometry-first frontend** — extract semantic 3D corners from RGB-D and track local surface points using classical LK optical flow |
| **Partial occlusion** makes object geometry difficult to recover from a single frame | **Surface-Context Tracker** — preserve semantic corner identities and use temporal history and visible surface context to estimate previously observed, occluded corners |
| **Precise insertion depends on object–object and robot–object relationships** | **Vertex Edge-Gated GNN** — reason over geometric relationships to estimate compact object states |
| **Sequential manipulation requires information across control steps** | **Graph-only Surface-Mamba** — maintain recurrent state and predict the next 7D action from estimated object geometry and robot proprioception |

---

## 🔬 Data
| Source | Scale | Notes |
| ------ | ----- | ----- |
| **ManiSkill3 — PegInsertionSide-v1** | 512 × 512 RGB-D | Calibrated base camera; fixed-hole and moving-hole conditions |
| **Tracker / GNN five-mode dataset** | 4,500 episodes | 3,600 train / 450 validation / 450 test; corner, surface and object-state supervision |
| **Surface-Mamba training dataset** | 810 train + validation episodes | 720 train / 90 validation; 104,726 frames; estimated Object21, Robot15 and expert actions |
| **Closed-loop evaluation** | 300 seeds per condition | Fixed-hole and moving-hole, horizon 250; simulator success criterion |

---

## 🛠 Methodology
1. **Geometry-based perception**  
   Extract and associate **20 semantic 3D corner slots** (8 peg, 8 box, 4 hole rim) from RGB-D. In parallel, use pyramidal Lucas–Kanade to track 32 peg surface points and lift valid points into world coordinates using depth and camera calibration.

2. **Surface-Context Tracker & graph reasoning**  
   Preserve directly observed corners, recover previously seen but occluded corners, and keep never-seen slots invalid. The GNN operates on valid corners only; the 32 surface points provide spatial context to peg corner queries rather than additional graph nodes.

   | Module | Key idea | Output |
   | ------ | -------- | ------ |
   | **Surface-Context Tracker** | Causal temporal and spatial attention with local peg surface context | 20 corner slots + validity masks |
   | **Vertex Edge-Gated GNN** | Typed, directed edges; geometric message passing and object-level readout | Object21 |

3. **Graph-only recurrent control**  
   Combine Object21 with Robot15 → State36. Transform it into Feature44, including relative position and orientation features. A single Surface-Mamba controller maintains recurrent state between steps and outputs **Action7** (6D end-effector delta pose + gripper command). Execute the action and repeat using the next RGB-D observation.

<p align="center">
  <img width="820" alt="LK-GRVLA architecture: RGB-D geometry and surface tracking, corner recovery, graph reasoning, and recurrent control" src="docs/figures/readme/architecture.svg" />
</p>

*Implementation diagram above: the current single-controller LK-GRVLA pipeline. The LK frontend reuses the existing tracker, GNN and Mamba checkpoints.*

---

## 📂 Code & Repos

| Repository / Module | Description |
| ------------------- | ----------- |
| **[graph-recurrent-VLA](https://github.com/loveiscomplicated/graph-recurrent-VLA/tree/develop)** | Main research repository and integrated closed-loop pipeline |
| **[visual/](visual/)** | RGB-D corner detection, semantic association and [LK surface tracking](visual/lk_surface_tracking.py) |
| **[graph/](graph/)** | Surface-context frontend, graph construction and edge-gated GNN |
| **[recurrent/](recurrent/)** | State representation, Surface-Mamba and controller experiments |
| **[data_collection/](data_collection/)** | Expert trajectory collection, training datasets and evaluation seeds |
| **[evaluation/](evaluation/)** | Fixed-hole and moving-hole closed-loop evaluation |

<details>
<summary>Model zoo snapshots</summary>

#### Surface-Context Tracker & Vertex Edge-Gated GNN
<p align="center">
  <img width="650" alt="Surface-context tracker and graph model interfaces" src="docs/figures/readme/frontend.svg" />
</p>

#### Graph-only Surface-Mamba
<p align="center">
  <img width="650" alt="State36 to Feature44 to recurrent Mamba controller" src="docs/figures/readme/controller.svg" />
</p>

</details>

<details>
<summary>Getting started & reproducibility</summary>

Use Python 3.11 from the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python examples/check_env.py
```

See the [ManiSkill setup guide](envs/maniskill/README.md), [controller evaluation guide](recurrent/README.md), and [surface tracking documentation](docs/tapnextpp.md#lk-alternative-for-the-integrated-frontend) for backend requirements, checkpoint preparation and evaluation configurations. The published evaluation recipes may also run the separate mixed ensemble; use `graph_only_single` when evaluating the main model.

Additional documentation: [data collection](docs/data_collection.md), [corner detection](docs/corner_detection.md), [experiment tracking](docs/experiment_tracking.md), [artifact publishing](docs/huggingface_artifacts.md).

</details>

---

## 📊 Results

### Baseline comparison

We compare the current **LK-GRVLA** with two image-based imitation-learning baselines, **ACT** (Action Chunking with Transformers) and **Diffusion Policy (DP)**, and the earlier TAPNext++ graph-only pipeline. The fixed-hole historical baseline results and the reserved-seed results are kept separate because their evaluation cohorts differ.

| Model | Fixed-hole success | Moving-hole success | Evaluation scope |
| ----- | -----------------: | ------------------: | ---------------- |
| ACT | 31/100 (31.00%) | — | Historical 100-scene best result |
| Diffusion Policy | 32/100 (32.00%) | — | Historical 100-scene best result |
| TAPNext++ graph-only | 193/300 (64.33%) | 165/300 (55.00%) | Reserved 300 seeds per condition |
| **LK-GRVLA (ours)** | **196/300 (65.33%)** | **162/300 (54.00%)** | Reserved 300 seeds per condition; reported aggregates |

<p align="center">
  <img src="docs/figures/readme/baseline_success.svg" width="820" alt="Historical ACT and DP success rates on 100 scenes, separately displayed from reserved 300-seed TAPNext++ and LK-GRVLA results">
  <br><em>Figure 1. Fixed-hole success rates across distinct evaluation cohorts (not a paired comparison).</em>
</p>

*The [paired evaluation protocol](docs/paired_policy_evaluation.md) defines a common 300-seed comparison for ACT, DP and GRVLA, but the ACT/DP aggregate success counts for that protocol are unavailable in the accessible evidence. The 100-scene values are historical best results from the [controller evaluation notes](recurrent/README.md#최종-통합-모델과-비교-결과), not replacements for the paired results. “—” indicates an unavailable result, not zero successes.*

<p align="center">
  <img src="docs/figures/readme/success.svg" width="660" alt="Fixed-hole and moving-hole success rates for TAPNext++ and LK-GRVLA">
  <br><em>Figure 2. Closed-loop success rates on the reserved 300 seeds per condition (LK values are reported aggregates).</em>
</p>

### Model size & computational efficiency

| Metric | ACT (75K) | Diffusion Policy (100K) | LK-GRVLA (ours) |
| ------ | --------: | ----------------------: | --------------: |
| Learned model parameters | 51,583,879 | 278,454,215 | **440,073** |
| Training FLOPs to selected checkpoints (estimated) | 118.57 PF | 389.45 PF | **8.11 PF** |
| RTX 3090 observation-to-action mean (reported) | **19.46 ms** | 19.70 ms | 72.40 ms |
| RTX 3090 observation-to-action p95 (reported) | **22.04 ms** | 114.93 ms | 79.80 ms |
| RTX 3090 CUDA allocated memory (reported) | 266.7 MiB | 1,657.1 MiB | **39.3 MiB** |

<p align="center">
  <img src="docs/figures/readme/baseline_efficiency.svg" width="820" alt="ACT, Diffusion Policy and LK-GRVLA bar charts for model parameters, estimated training FLOPs, reported RTX 3090 latency and reported CUDA allocated memory">
  <br><em>Figure 3. Model size and computational efficiency; smaller is better for each displayed metric.</em>
</p>

LK-GRVLA uses **~117× fewer learned parameters than ACT** and **~633× fewer than Diffusion Policy** (parameter-count ratios). Its estimated counted training FLOPs to the selected checkpoints are ~14.6× and ~48.0× lower, respectively. These figures are estimates for the implemented policies, not evidence of equivalent training budgets or faster wall-clock training. The reported RTX 3090 latency is higher for LK-GRVLA than for either baseline on average, despite its smaller learned model and reported CUDA allocation.

*Comparison scope:* LK-GRVLA includes all three learned modules (Tracker, GNN and Mamba), not the 155,303-parameter controller alone or the older TAPNext++ frontend. Training FLOPs count supported and supplemented operators through selected checkpoints; validation, cache generation, external pretraining and uncounted operations are excluded. The ACT/DP parameter and training-compute figures come from the archived `compute_cost_comparison_raw.csv`; the current LK and reported RTX values come from the team audit (`lk_grvla/training_compute_cost.md`, `lk_grvla/inference_latency_and_memory.md`, updated 2026-11-29). RTX raw summaries were unavailable for re-verification; CUDA allocation is not total process/system memory, and action-chunking/replanning contracts can differ. Full-pipeline LK FLOPs and matched dataset-size comparisons are not verified.

### LK frontend & module breakdown

<p align="center">
  <img src="docs/figures/readme/latency.svg" width="660" alt="Mean surface tracking and full frontend latency in one 149-frame open-loop replay">
  <br><em>Figure 4. TAPNext++ versus LK frontend latency on one 149-frame open-loop replay.</em>
</p>

<p align="center">
  <img src="docs/figures/readme/parameters.svg" width="660" alt="Trainable parameter allocation for Tracker, GNN and Mamba, totaling 440073 parameters">
  <br><em>Figure 5. Trainable parameter allocation across the three learned modules.</em>
</p>

| Metric | LK-GRVLA |
| ------ | -------: |
| Fixed-hole success (reported) | **196/300 (65.33%)** |
| Moving-hole success (reported) | **162/300 (54.00%)** |
| Total trainable parameters | **440,073** |
| Observation-to-action latency on Apple M4 Pro (mean / p95) | 32.584 / 42.633 ms |
| Learned-module compute on Apple M4 Pro (sampled mean) | 65.189 MFLOPs/action |

**Key takeaway:** LK-GRVLA offers a compact learned policy with much lower estimated counted training FLOPs than the selected visual baselines. In the measured open-loop replay, replacing TAPNext++ with LK reduced surface-tracking latency from 22.907 ms to 1.168 ms (~19.6× faster) and total frontend latency from 88.391 ms to 66.497 ms. The reported closed-loop success rates remained close to those of the earlier single-controller pipeline.

*Evaluation scope:* The open-loop latency comparison uses one trajectory; the M4 Pro closed-loop latency audit covers 479 actions over three seeds. FLOPs in the M4 Pro table include only the learned modules, and its timings must not be ranked against RTX 3090 timings. LK success rates are reported aggregates, with raw rollouts unavailable in the audited checkout; these comparisons do not establish equivalence or non-inferiority. Results for the five-controller mixed ensemble and adapted moving-hole controller are separate experiments, not LK-GRVLA main-model results.

---

## 🔗 Reference
* **ManiSkill3** — <https://github.com/haosulab/ManiSkill>
* **Mamba** — <https://github.com/state-spaces/mamba>
* **Lucas–Kanade optical flow** — [LK implementation and frontend notes](docs/tapnextpp.md#lk-alternative-for-the-integrated-frontend)

---

## 👥 Team

| Name | GitHub |
| ---- | ------ |
| Graph-Recurrent VLA Team | [Contributors](https://github.com/loveiscomplicated/graph-recurrent-VLA/graphs/contributors) |
| **loveiscomplicated (Lead)** | [@loveiscomplicated](https://github.com/loveiscomplicated) |
| **revidlluf** | [@valleySurfer](https://github.com/valleySurfer) |
| **정호준** | [@7hjchung-tech](https://github.com/7hjchung-tech) |
| **Jinwoo Suh** | [@jinwoosuh0825](https://github.com/jinwoosuh0825) |
| **Seungmin Jeon** | [@verithm](https://github.com/verithm) |
| **Kim Inhu** | [@Gauel-hanuel](https://github.com/Gauel-hanuel) |
| **Sunth11** | [@sunth11](https://github.com/sunth11) |

---
