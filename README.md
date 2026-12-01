# Analog compute-in-memory inference for a vision transformer: noise, hybrid mapping and drift

A small simulation study of how a vision transformer (DeiT-tiny, fine-tuned on CIFAR-10) behaves when its weights live on noisy, drifting analog compute-in-memory (CIM) hardware. Four notebooks, one running question: **which parts of the network can tolerate analog hardware, and what does it take to make the rest work?**

> **Scope, stated plainly.** This is a student simulation study, not a research paper. It uses one small model, one dataset and simplified device models, and most of the ideas it tests are already published (see [Prior work](#prior-work)). Everything reported here was run by me; each notebook carries its own self-checks and limits. No real hardware was used and no result should be read as a hardware measurement.

## Contents

1. [Motivation](#motivation)
2. [Common setup](#common-setup)
3. [Study 1: noise tolerance, layer and head sensitivity](#study-1-noise-tolerance-layer-and-head-sensitivity)
4. [Study 2: noise-aware training and held-out layer ranking](#study-2-noise-aware-training-and-held-out-layer-ranking)
5. [Study 3: cheap proxies for head fragility](#study-3-cheap-proxies-for-head-fragility)
6. [Study 4: PCM conductance drift](#study-4-pcm-conductance-drift)
7. [Discussion](#discussion)
8. [Limitations](#limitations)
9. [Prior work](#prior-work)
10. [Files and reproduction](#files-and-reproduction)

## Motivation

Moving data costs far more energy than computing on it. Analog CIM crossbars attack this by storing weights as device conductances and performing the matrix-vector product in place (Ohm's and Kirchhoff's laws). The price is that stored weights are imperfect: programming noise perturbs them, and phase-change memory (PCM) conductances drift after programming. Transformers are a harder target than CNNs for this (they were reported to lose more accuracy than CNNs under the same noise in CIM benchmarking work). Practical designs therefore keep some parts digital, which raises a design question: **what must stay digital, and how much does noise-aware training reduce that?**

## Common setup

| Item | Choice |
|---|---|
| Model | DeiT-tiny (`deit_tiny_patch16_224`, pretrained), 12 blocks x 3 heads, head dim 64, new 10-class head |
| Data | CIFAR-10, images upsampled to 224x224, ImageNet normalisation |
| Fine-tuning | AdamW, lr 2e-4, batch 128, one pass; 25k images (Study 1) or 50k images (Studies 2-4); fp16 autocast |
| Analog layers | All 48 linear layers inside the transformer blocks (`qkv`, `proj`, `fc1`, `fc2`; 5.31 M weights). Patch embedding, classifier, LayerNorm and biases stay digital |
| Noise model | Additive Gaussian weight noise, $\sigma_w = \sigma \cdot \max|W|$ of the layer, drawn once per "programming"; 3 independent draws averaged per point |
| Evaluation | 2000-image subsets of the CIFAR-10 test set. Studies 2-4 use two **disjoint** subsets: a RANK set (choose what to protect) and a TEST set (report results) |

Baseline accuracies differ between Study 1 (89.8%, 25k training images) and Studies 2-4 (about 93%, 50k training images). Numbers should be compared within a study, not across.

Every notebook includes self-checks: $\sigma=0$ reproduces the clean accuracy, weights are restored bit-identically after perturbation or ablation, and (Studies 2-4) the RANK and TEST sets are disjoint.

## Study 1: noise tolerance, layer and head sensitivity

Notebook: `analog_noise_sensitivity_deit_tiny.ipynb`. Baseline accuracy 89.8%.

**Global tolerance.** Noise on all analog layers is mild up to $\sigma=0.01$ (89.2%), costs about 2.4 points at 0.02 and 8 points at 0.03 (82.0%), then collapses: 37.1% at 0.05 and chance level (about 10%) from 0.08. The useful noise budget is narrow and cliff-like.

![Global noise tolerance](images/01_global_noise_tolerance.png)

**Per-layer sensitivity.** With noise ($\sigma=0.1$) in a single layer, the biggest drops are in early-block MLP layers: `b2.fc1` (13.9 points), `b0.fc1` (8.6), `b2.fc2` (7.2), `b1.fc1` (6.6), `b1.qkv` (6.6). Late blocks barely react.

![Layer sensitivity](images/02_layer_sensitivity_heatmap.png)

**Heads.** Noise fragility of a head (its q/k/v rows plus its input columns in `proj`) and head-ablation importance (zeroing the head's `proj` columns) are positively correlated across the 36 heads: Spearman $\rho=0.69$ ($p<0.001$), but far from perfectly.

![Head noise vs ablation](images/03_head_noise_vs_ablation.png)

**Hybrid mapping.** Layers are moved to noise-free digital in order of measured sensitivity, with $\sigma=0.05$ on the rest. To stay within 2 points of noise-free accuracy: 60.4% of weights digital when ordering by sensitivity, 80.6% when ordering by sensitivity per weight, and 100% for the reverse order and random orders.

![Hybrid mapping, layers](images/04_hybrid_mapping_layers_same_images.png)

**Caveat on this study:** layers were ranked and evaluated on the *same* 2000 images, so the guided-mapping result is optimistic. Study 2 fixes this.

## Study 2: noise-aware training and held-out layer ranking

Notebook: `analog_noise_aware_training_deit_tiny.ipynb`. Two models with identical recipe and seed: **standard** fine-tuning, and **noise-aware** fine-tuning (fresh Gaussian weight noise with $\sigma_{train}=0.03$ every step; gradients computed at the noisy weights, update applied to the clean weights, a simplified version of the method in Joshi et al. 2020). Layers are ranked on the RANK set and results reported on the disjoint TEST set.

**Noise-free accuracy is unchanged:** 93.2% (standard) vs 92.9% (noise-aware); the gap is within the sampling error of 2000 images (about $\pm0.6$ points).

**Noise-aware training moves the cliff but does not remove it.**

| $\sigma$ | standard | noise-aware |
|---|---|---|
| 0.02 | 91.7% | 91.7% |
| 0.03 | 88.5% | 89.6% |
| 0.05 | 53.6% | 74.3% |
| 0.08 | 9.1% | 15.3% |
| 0.12 | 10.0% | 9.8% |

![Noise-aware global curve](images/05_noise_aware_global_curve.png)

**Fragile layers stay the same.** The two models' layer-sensitivity rankings correlate at $\rho=0.86$; in both, early-block `fc1`/`qkv` layers are the most fragile.

**Guided hybrid mapping beats random on held-out images.** Minimum share of weights kept digital at $\sigma=0.05$ to stay within 2 points of noise-free:

| model | guided (most sensitive first) | guided (per weight) | random (mean of 4 orders) |
|---|---|---|---|
| standard | 61.1% | 60.4% | 88.5% |
| noise-aware | 50.0% | 50.0% | 80.9% |

Noise-aware training cuts the digital share by about 10 points, but half of the analog-eligible weights still need to be digital at this noise level.

![Held-out hybrid mapping](images/06_noise_aware_hybrid_heldout.png)

Near the cliff ($\sigma=0.05$, low digital fraction) run-to-run spread is about $\pm5$ points with 3 noise draws (the same all-analog configuration reads 0.50-0.56 across curves), so only the plateau-region numbers (digital share to stay within 2 points) should be compared.

## Study 3: cheap proxies for head fragility

Notebook: `analog_head_fragility_proxies_deit_tiny.ipynb`. Measuring each head's noise fragility needs a sweep per head. Can something cheaper rank heads similarly? Three proxies are compared against measured fragility (noise in one head at $\sigma=0.2$, RANK set):

- **head-ablation importance** (accuracy drop when the head is zeroed),
- **attention drift** (my own simple definition, label-free: mean KL divergence between clean and noisy attention rows per head, under global noise $\sigma=0.03$),
- **weight noise-to-signal ratio**, $\max|W_{layer}| / \mathrm{rms}(W_{head})$ (needs no data).

| quantity vs measured fragility | Spearman $\rho$ |
|---|---|
| block index (depth) | $-0.92$ |
| head-ablation importance | $0.77$ |
| attention drift (KL) | $-0.75$ |
| weight NSR | $0.56$ |

Attention drift is strongly correlated with depth ($\rho=0.90$), so it is largely a depth indicator, with the opposite sign to fragility. **Depth alone explains more of head fragility than any proxy**: early-block heads are far more fragile, plausibly because errors injected early propagate through more layers.

**Hybrid mapping with attention-only analog weights** (MLPs digital; $\sigma=0.08$; all heads analog gives 46.5% test accuracy). Minimum share of heads kept digital to stay within 2 points of noise-free, with area under the accuracy curve:

| ordering | heads digital | AUC |
|---|---|---|
| oracle (measured fragility) | 50.0% | 0.866 |
| depth heuristic (earliest blocks first) | 50.0% | 0.865 |
| attention drift, sign flipped (post hoc) | 58.3% | 0.859 |
| weight NSR | 58.3% | 0.849 |
| ablation importance | 58.3% | 0.838 |
| random (mean of 6 orders) | 91.7% | 0.776 |
| attention drift, default sign | 100% | 0.613 |

![Head proxies, hybrid mapping](images/07_head_proxies_hybrid.png)

A trivial rule ("keep the earliest blocks' heads digital") matches the oracle, and the cheap proxies do no better than it. The benefit over random placement is real but, in this setup, explained by depth rather than by anything finer-grained. The attention-drift sign flip was chosen after seeing the negative correlation, and the ordering was only evaluated once the sign was known. I did not test whether the other proxies carry information beyond depth.

## Study 4: PCM conductance drift

Notebook: `pcm_drift_vit_deit_tiny.ipynb`. PCM conductances decay as $G(t)=G(t_0)\,(t/t_0)^{-\nu}$. Weights are stored as differential pairs $W=(G^+-G^-)\,w_{max}$; each conductance gets programming noise $\mathcal{N}(0,\sigma_{prog})$, then drifts with its own exponent $\nu_i\sim\mathcal{N}(\nu_{mean},(0.3\,\nu_{mean})^2)$. *Global drift compensation* rescales a layer by $(t/t_0)^{+\nu_{mean}}$, i.e. ideal calibration of the mean drift; what remains is the device-to-device spread.

**All drift parameters ($\nu_{mean}=0.03$ and $0.06$, spread $0.3\,\nu_{mean}$, $\sigma_{prog}=0.02$, $t_0=1$ s) are assumed illustrative values, not calibrated to any device.** The "noise-aware" model is the one from Study 2 (Gaussian noise, not drift-aware).

Test accuracy against time since programming (columns: 1 s, 1 min, 1 h, 1 day, 1 month, 1 year, 10 years):

| $\nu_{mean}=0.03$ | 1 s | 1 min | 1 h | 1 day | 1 mo | 1 yr | 10 yr |
|---|---|---|---|---|---|---|---|
| standard, no compensation | 0.884 | 0.620 | 0.278 | 0.172 | 0.131 | 0.120 | 0.114 |
| standard, compensated | 0.884 | 0.882 | 0.883 | 0.882 | 0.878 | 0.872 | 0.864 |
| noise-aware, no compensation | 0.909 | 0.724 | 0.295 | 0.185 | 0.149 | 0.143 | 0.147 |
| noise-aware, compensated | 0.909 | 0.909 | 0.909 | 0.906 | 0.902 | 0.898 | 0.894 |
| standard, compensated, no prog. noise | 0.929 | 0.929 | 0.930 | 0.930 | 0.928 | 0.922 | 0.918 |

| $\nu_{mean}=0.06$ | 1 s | 1 min | 1 h | 1 day | 1 mo | 1 yr | 10 yr |
|---|---|---|---|---|---|---|---|
| standard, no compensation | 0.884 | 0.278 | 0.121 | 0.113 | 0.111 | 0.110 | 0.111 |
| standard, compensated | 0.884 | 0.883 | 0.874 | 0.847 | 0.792 | 0.690 | 0.490 |
| noise-aware, no compensation | 0.909 | 0.295 | 0.144 | 0.133 | 0.120 | 0.117 | 0.114 |
| noise-aware, compensated | 0.909 | 0.909 | 0.900 | 0.887 | 0.863 | 0.821 | 0.744 |
| standard, compensated, no prog. noise | 0.929 | 0.930 | 0.925 | 0.908 | 0.868 | 0.779 | 0.587 |

![PCM drift over time](images/08_pcm_drift_over_time.png)

- **Uncompensated drift is catastrophic:** accuracy reaches chance within minutes to hours; noise-aware training gives no meaningful protection here.
- **Ideal compensation removes most of the problem at low drift** ($\nu=0.03$: about 2 points lost over 10 years).
- **At $\nu=0.06$ compensation is not enough:** device-to-device spread in the exponent still degrades accuracy (standard 88.4% to 69.0% at 1 year and 49.0% at 10 years). Drift spread alone (no programming noise) reaches 58.7% at 10 years.
- **Noise-aware fine-tuning helps in that regime** even though it was not drift-aware: 82.1% at 1 year and 74.4% at 10 years vs 69.0% and 49.0% (single seed).
- **Programming noise at $t=t_0$** costs about 4.5 points for the standard model (88.4% vs about 93% clean) and about 2 points for the noise-aware one (90.9%).
- **No single layer stands out for drift spread:** drifting one layer at a time (10 years, $\nu=0.06$, compensated, no programming noise) changes accuracy by at most 0.4 points, within noise (several cells are negative). The damage in the all-layer runs comes from accumulation across layers.

![Drift in a single layer](images/09_pcm_drift_single_layer.png)

## Discussion

1. **Narrow noise budget.** Without any mitigation, DeiT-tiny tolerates weight noise only up to about $\sigma\approx0.03$ before accuracy collapses.
2. **Noise-aware training helps, but partially.** It shifts the cliff by roughly a factor of 1.5-2 in tolerable $\sigma$ and cuts the weights that must stay digital from about 61% to about 50% in this setup. It is not a replacement for keeping the most fragile parts digital.
3. **Where to spend digital resources.** Fragility concentrates in early blocks; a trivial depth rule matches measured-fragility guidance for attention heads in this model, and guided placement needs about half the weights digital against roughly 80-92% for random.
4. **Drift needs mitigation and still bites.** Compensating only the mean drift is enough when the exponent is small, but device-to-device spread eventually dominates, and noise-aware training buys a substantial margin there.

## Limitations

- One small model (DeiT-tiny) and one dataset (CIFAR-10); one seed per setting; 3 noise draws per point. Near the accuracy cliff, run-to-run spread is several points, and differences of 1-2 points are within noise.
- Noise is additive Gaussian on weights. No ADC/DAC quantisation, IR drop, read noise, activation noise or crossbar tiling. Layers and heads are protected whole.
- Drift parameters, the 0.3 exponent spread and $t_0=1$ s are assumptions, not device values. Compensation is idealised (the mean exponent is known exactly; a real chip must estimate it). Only weights drift, not activations, biases or normalisation.
- The attention-drift proxy is my own definition (not that of any cited paper), and its sign flip was chosen after seeing the data.
- Study 1's hybrid result used the same images for ranking and evaluation (optimistic); Study 2 repeats it with disjoint sets. Baselines differ between Study 1 and Studies 2-4.
- No real hardware, no energy or latency modelling.

## Prior work

This study tests published ideas on a ViT; it does not claim novelty. Bibliographic details below were taken from search results and memory and should be checked against the papers before being cited elsewhere.

- V. Joshi et al., "Accurate deep neural network inference using computational phase-change memory," *Nature Communications* 11, 2473 (2020). Noise-aware training on PCM hardware and a drift-compensation technique.
- A. Sebastian et al., "Memory devices and applications for in-memory computing," *Nature Nanotechnology* 15, 529 (2020).
- H. Touvron et al., "Training data-efficient image transformers & distillation through attention" (DeiT), ICML 2021.
- K. Spoon et al., "Toward Software-Equivalent Accuracy on Transformer-Based Deep Neural Networks With Analog Memory Devices," *Frontiers in Computational Neuroscience* 15:675741 (2021). BERT on PCM with noise-aware training against drift and noise.
- M. M. Frank et al., "Impact of Phase-Change Memory Drift on Energy Efficiency and Accuracy of Analog Compute-in-Memory Deep Learning Inference" (invited paper).
- M. J. Rasch et al., "A flexible and fast PyTorch toolkit for simulating training and inference on analog crossbar arrays," AICAS 2021 (AIHWKit).
- "ABNAT: Attention-Based Noise-Aware Training for Robust Transformers on Analog Compute-in-Memory Systems," arXiv:2610.22065. Reports attention drift as a robustness bottleneck for CIM-deployed ViTs.
- "Attention Under Attack: Analog Noise Effects and Mechanistic Vulnerabilities in Transformer Models," ACL 2026 (short paper). Fine-grained analysis of analog vulnerability in NLP transformers.
- "LionHeart: A Layer-based Mapping Framework for Heterogeneous Systems with Analog In-Memory Computing Tiles," arXiv:2401.09420. Hybrid analog/digital mapping at layer granularity.
- "NeuroSim V1.5: Improved Software Backbone for Benchmarking Compute-in-Memory Accelerators with Device and Circuit-level Non-idealities," arXiv:2505.02314. Includes a noise-sensitivity analysis of ViTs.
- P. Michel, O. Levy, G. Neubig, "Are Sixteen Heads Really Better than One?," NeurIPS 2019; E. Voita et al., "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned," ACL 2019. Head importance by ablation/pruning.

## Files and reproduction

| File | Study |
|---|---|
| `analog_noise_sensitivity_deit_tiny.ipynb` | 1 |
| `analog_noise_aware_training_deit_tiny.ipynb` | 2 |
| `analog_head_fragility_proxies_deit_tiny.ipynb` | 3 |
| `pcm_drift_vit_deit_tiny.ipynb` | 4 |
| `images/` | all figures referenced above |

Each notebook runs end to end on a Kaggle T4 GPU with internet enabled (pip-installs `timm` and `datasets`; CIFAR-10 and DeiT-tiny weights come from the Hugging Face Hub). Fine-tuning takes about 1 minute per model on a T4 (measured: 61-67 s for 50k images); the full notebooks take roughly 5-12 minutes each (rough estimates, not timed). Self-checks run inside each notebook and stop it with an assertion error if they fail.
