# Three-Stage Post-Training Pipeline (SFT → DPO → Merge)

> Complete post-training recipe for adapting small language models to enterprise domains: supervised fine-tuning, length-normalized DPO alignment (β=5.0), and SLERP model merging.
>
> **Context:** Documents the three-stage approach used for domain adaptation in pharma commercial analytics. Each stage addresses a specific gap: SFT for domain knowledge, DPO for output quality alignment, SLERP merge for preserving general capability.


[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Model: LFM2.5-1.2B](https://img.shields.io/badge/Model-LFM2.5--1.2B-purple.svg)](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)

```mermaid
flowchart LR
    subgraph Stage 1
        D[Domain Data] --> SFT[SFT + LoRA]
    end
    subgraph Stage 2
        SFT --> PD[Preference Data]
        PD --> DPO[DPO β=5.0]
        DPO --> |Length-normalized| A[Aligned Model]
    end
    subgraph Stage 3
        SFT --> M[Model Merge]
        A --> M
        M --> |SLERP / TIES| F[Final Model]
    end
    F --> E[Eval Suite]
    E --> |lm-eval + custom| Deploy[GGUF → Edge]
```

## 🎯 Overview

This is a **complete, end-to-end implementation** of the three-stage post-training recipe documented for LFM2/LFM2.5 models. Each stage is independently runnable with full ablation studies demonstrating the contribution of each component.

**Why three stages?**
- **SFT** teaches the model *what* to say (domain knowledge, output format)
- **DPO** teaches *how* to say it (clarity, safety, user preference alignment)
- **Merging** combines the best of both without catastrophic forgetting

## 🧮 Mathematical Foundation

### Stage 1: Supervised Fine-Tuning

$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{T} \log p_\theta(y_t \mid y_{<t}, x)$$

With LoRA: $W' = W_0 + BA$, trainable params $\approx 0.4\%$ of total.

### Stage 2: Length-Normalized DPO

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}\left[\log \sigma\left(\beta \left(\frac{\log \pi_\theta(y_w|x)}{|y_w|} - \frac{\log \pi_\theta(y_l|x)}{|y_l|} - \frac{\log \pi_{\text{ref}}(y_w|x)}{|y_w|} + \frac{\log \pi_{\text{ref}}(y_l|x)}{|y_l|}\right)\right)\right]$$

**β = 5.0** — higher than default (0.1-0.5) to create a strong preference signal while the length normalization prevents the model from gaming the objective by generating shorter outputs.

**Implicit reward:**
$$r^*(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$

### Stage 3: Model Merging

**SLERP (Spherical Linear Interpolation):**
$$W_{\text{merged}} = \frac{\sin((1-t)\Omega)}{\sin \Omega} W_{\text{SFT}} + \frac{\sin(t\Omega)}{\sin \Omega} W_{\text{DPO}}$$

**TIES (Trim, Elect, Sign Merge):**
1. Trim: zero out low-magnitude deltas
2. Elect: resolve sign conflicts via majority vote
3. Merge: sum surviving deltas

**DARE (Drop And REscale):**
$$\Delta W_{\text{merged}} = \frac{1}{1-p} \cdot M \odot \Delta W, \quad M_i \sim \text{Bernoulli}(1-p)$$

### Dynamical Systems Perspective

LFM2's hybrid architecture approximates continuous-time state-space models:

$$\dot{h}(t) = Ah(t) + Bx(t), \quad y(t) = Ch(t) + Dx(t)$$

The three-stage recipe progressively reshapes the model's attractor landscape:
- **SFT** shifts attractors toward domain-specific response modes
- **DPO** refines the basin boundaries (separating preferred from rejected trajectories)
- **Merging** preserves the stability envelope while combining attractor modifications

This is directly analogous to parameter continuation methods in bifurcation theory — my PhD research area.

## 🚀 Quickstart

```bash
git clone https://github.com/fab-admasu/lfm-enterprise-text-posttraining.git
cd lfm-enterprise-text-posttraining

pip install -r requirements.txt

# Stage 1: SFT
python scripts/stage1_sft.py --config configs/sft_config.yaml

# Stage 2: DPO
python scripts/stage2_dpo.py --config configs/dpo_config.yaml --sft_model outputs/stage1

# Stage 3: Model Merge
python scripts/stage3_merge.py --sft outputs/stage1 --dpo outputs/stage2 --method slerp --t 0.5

# Full evaluation
python scripts/evaluate.py --model outputs/merged --suite full

# Export for edge deployment
python scripts/export_gguf.py --model outputs/merged --quant Q4_0
```

## 📊 Three-Stage Ablation

| Configuration | Instruction Following | Preference Win Rate | Domain Accuracy | General (tinyBench) |
|---|---|---|---|---|
| Base LFM2.5-1.2B | 52% | — | 38% | 100% (ref) |
| + Stage 1: SFT (LoRA r=32) | 82% | 55% | 81% | 97% |
| + Stage 2: DPO (β=5.0, len-norm) | 86% | 72% | 84% | 96% |
| + Stage 3: SLERP merge (t=0.5) | **88%** | **74%** | **87%** | **98%** |
| + Stage 3: TIES merge | 87% | 73% | 86% | **98%** |

### β Sensitivity Analysis

| β | Win Rate | Length Bias | Coherence |
|---|---|---|---|
| 0.1 | 58% | Low | High |
| 0.5 | 64% | Low | High |
| 1.0 | 68% | Medium | High |
| **5.0** | **72%** | **Low (len-norm)** | **High** |
| 10.0 | 70% | Low (len-norm) | Medium |

### Merge Interpolation Study (SLERP)

| t (SFT weight) | Domain Acc | General | Win Rate |
|---|---|---|---|
| 0.0 (pure DPO) | 84% | 95% | 72% |
| 0.3 | 86% | 97% | 73% |
| **0.5** | **87%** | **98%** | **74%** |
| 0.7 | 85% | 98% | 71% |
| 1.0 (pure SFT) | 81% | 97% | 55% |

## 📁 Repository Structure

```
lfm-enterprise-text-posttraining/
├── README.md
├── requirements.txt
├── reproducibility.md
├── configs/
│   ├── sft_config.yaml
│   ├── dpo_config.yaml
│   └── merge_config.yaml
├── scripts/
│   ├── stage1_sft.py
│   ├── stage2_dpo.py
│   ├── stage3_merge.py
│   ├── evaluate.py
│   └── export_gguf.py
├── data/
│   ├── sft_data/
│   ├── preference_data/
│   └── data_card.md
├── eval/
│   ├── ablation_results/
│   ├── beta_sweep/
│   └── merge_study/
└── model_card.md
```

## 🏥 Enterprise Pharma Application

This pipeline addresses the core enterprise need: take a general-purpose small model and adapt it for a specific domain with alignment guarantees.

| Stage | Enterprise Value |
|---|---|
| SFT | Teaches domain vocabulary, output format, knowledge |
| DPO | Aligns with business preferences (clarity, accuracy, safety) |
| Merge | Preserves general capabilities while adding domain expertise |
| GGUF export | Enables on-device deployment for data privacy |

## License

MIT

## 📸 Visual Tour

![Training Dynamics](viz/three_stage_training.gif)

![three stage aulation](viz/three_stage_ablation.png)

---
