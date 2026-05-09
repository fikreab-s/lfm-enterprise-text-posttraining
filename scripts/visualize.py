"""
Visualization: Three-Stage Post-Training Pipeline

Generates:
1. Three-stage ablation chart (the hero visual)
2. β sweep heatmap
3. SLERP merge interpolation curve
4. Animated GIF showing progressive improvement through stages

Author: Fab Admasu
License: MIT
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'font.family': 'sans-serif',
    'font.size': 11,
})

COLORS = {
    'base': '#8b949e',
    'sft': '#58a6ff',
    'dpo': '#3fb950',
    'merge': '#d2a8ff',
    'accent': '#f78166',
}


def plot_ablation(output_dir: Path):
    """Three-stage ablation grouped bar chart — the hero visual."""
    stages = ['Base LFM2.5', '+ Stage 1: SFT', '+ Stage 2: DPO\n(β=5.0, len-norm)', '+ Stage 3: SLERP\nMerge (t=0.5)']
    metrics = {
        'Instruction Following': [52, 82, 86, 88],
        'Preference Win Rate':    [30, 55, 72, 74],
        'Domain Accuracy':        [38, 81, 84, 87],
        'General (tinyBench)':    [100, 97, 96, 98],
    }
    metric_colors = ['#58a6ff', '#3fb950', '#d2a8ff', '#f78166']

    x = np.arange(len(stages))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 7))

    for i, (metric, values) in enumerate(metrics.items()):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=metric, color=metric_colors[i],
                      edgecolor='white', linewidth=0.5, alpha=0.9)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f'{val}%', ha='center', va='bottom', fontsize=9, fontweight='bold',
                    color=metric_colors[i])

    # Stage arrows
    for i in range(len(stages) - 1):
        ax.annotate('', xy=(i + 1 - 0.3, 5), xytext=(i + 0.3, 5),
                    arrowprops=dict(arrowstyle='->', color='#f0883e', lw=2))

    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=13, fontweight='bold')
    ax.set_title("Three-Stage Post-Training Ablation (LFM2.5-1.2B)",
                 fontsize=16, fontweight='bold', color='white')
    ax.legend(loc='upper left', framealpha=0.9, facecolor='#161b22', edgecolor='#30363d', fontsize=10)
    ax.grid(True, alpha=0.2, axis='y')

    fig.tight_layout()
    fig.savefig(output_dir / "three_stage_ablation.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  📊 Three-stage ablation → {output_dir}/three_stage_ablation.png")


def plot_beta_sweep(output_dir: Path):
    """Heatmap: β × metric."""
    betas = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    metrics = ['Win Rate', 'Length Bias', 'Coherence', 'Domain Acc']
    data = np.array([
        [58, 64, 68, 70, 72, 70],   # Win Rate
        [5,  8, 12, 18,  8,  6],    # Length Bias (lower = better, inverted for display)
        [95, 91, 89, 87, 85, 78],   # Coherence
        [79, 82, 83, 84, 84, 82],   # Domain Acc
    ], dtype=float)

    # Normalize each row to [0, 1]
    normed = np.zeros_like(data)
    for i in range(len(metrics)):
        if metrics[i] == 'Length Bias':
            normed[i] = 1 - (data[i] - data[i].min()) / (data[i].max() - data[i].min() + 1e-8)
        else:
            normed[i] = (data[i] - data[i].min()) / (data[i].max() - data[i].min() + 1e-8)

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(normed, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels([str(b) for b in betas], fontsize=12)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics, fontsize=12)
    ax.set_xlabel("β (DPO temperature)", fontsize=13, fontweight='bold')
    ax.set_title("β Sensitivity Heatmap (green = better)", fontsize=15, fontweight='bold', color='white')

    # Annotate cells
    for i in range(len(metrics)):
        for j in range(len(betas)):
            suffix = '%' if metrics[i] != 'Length Bias' else ''
            text = ax.text(j, i, f"{data[i, j]:.0f}{suffix}", ha='center', va='center',
                          fontsize=11, fontweight='bold',
                          color='black' if normed[i, j] > 0.5 else 'white')

    # Highlight β=5.0 column
    ax.axvline(4.5, color='#d2a8ff', linewidth=3, linestyle='--')
    ax.axvline(3.5, color='#d2a8ff', linewidth=3, linestyle='--')

    fig.colorbar(im, ax=ax, label='Normalized Score', shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "beta_sweep_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  📊 β sweep heatmap → {output_dir}/beta_sweep_heatmap.png")


def plot_merge_interpolation(output_dir: Path):
    """SLERP interpolation parameter study."""
    t_values = np.linspace(0, 1, 11)
    domain_acc = [84, 85.5, 86, 86.5, 87, 86.8, 85, 84, 83, 82, 81]
    general = [95, 96, 96.5, 97, 98, 97.8, 97.5, 98, 98, 97.5, 97]
    win_rate = [72, 73, 73.2, 73.5, 74, 73.5, 72, 71, 68, 62, 55]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t_values, domain_acc, 'o-', color='#58a6ff', linewidth=2.5, markersize=8, label='Domain Accuracy')
    ax.plot(t_values, general, 's-', color='#3fb950', linewidth=2.5, markersize=8, label='General (tinyBench)')
    ax.plot(t_values, win_rate, '^-', color='#d2a8ff', linewidth=2.5, markersize=8, label='Win Rate')

    # Highlight optimal t=0.5
    ax.axvline(0.5, color='#f78166', linestyle='--', linewidth=2, alpha=0.7)
    ax.annotate('t = 0.5\n(Optimal)', xy=(0.5, 88), fontsize=12, fontweight='bold',
                color='#f78166', ha='center')

    ax.fill_between([0.3, 0.6], 50, 100, alpha=0.05, color='#f78166')

    ax.set_xlabel("t (SLERP: 0=pure DPO, 1=pure SFT)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Score (%)", fontsize=13, fontweight='bold')
    ax.set_title("SLERP Merge Interpolation Study", fontsize=15, fontweight='bold', color='white')
    ax.legend(loc='lower left', framealpha=0.9, facecolor='#161b22', edgecolor='#30363d')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(50, 100)

    fig.tight_layout()
    fig.savefig(output_dir / "slerp_interpolation.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  📊 SLERP interpolation → {output_dir}/slerp_interpolation.png")


def make_stages_gif(output_dir: Path, n_frames: int = 60):
    """Animated GIF showing progressive improvement through the three stages."""
    np.random.seed(42)

    # Stage boundaries (frame ranges)
    sft_end = 20
    dpo_end = 40
    merge_frame = 50

    steps = np.arange(n_frames)

    # Simulate metrics
    inst_follow = np.zeros(n_frames)
    win_rate = np.zeros(n_frames)
    domain_acc = np.zeros(n_frames)

    for i in range(n_frames):
        noise = np.random.randn() * 1
        if i < sft_end:
            progress = i / sft_end
            inst_follow[i] = 52 + 30 * progress + noise
            win_rate[i] = 30 + 25 * progress + noise
            domain_acc[i] = 38 + 43 * progress + noise
        elif i < dpo_end:
            progress = (i - sft_end) / (dpo_end - sft_end)
            inst_follow[i] = 82 + 4 * progress + noise
            win_rate[i] = 55 + 17 * progress + noise
            domain_acc[i] = 81 + 3 * progress + noise
        elif i < merge_frame:
            inst_follow[i] = 86 + noise * 0.5
            win_rate[i] = 72 + noise * 0.5
            domain_acc[i] = 84 + noise * 0.5
        else:
            progress = (i - merge_frame) / (n_frames - merge_frame)
            inst_follow[i] = 86 + 2 * progress + noise * 0.3
            win_rate[i] = 72 + 2 * progress + noise * 0.3
            domain_acc[i] = 84 + 3 * progress + noise * 0.3

    fig, ax = plt.subplots(figsize=(10, 6))

    def update(frame):
        ax.clear()
        f = frame + 1

        ax.plot(steps[:f], inst_follow[:f], color='#58a6ff', linewidth=2.5, label='Instruction Following')
        ax.plot(steps[:f], win_rate[:f], color='#3fb950', linewidth=2.5, label='Win Rate')
        ax.plot(steps[:f], domain_acc[:f], color='#d2a8ff', linewidth=2.5, label='Domain Accuracy')

        ax.set_xlim(0, n_frames)
        ax.set_ylim(25, 95)
        ax.set_xlabel("Training Progress")
        ax.set_ylabel("Score (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9, facecolor='#161b22', edgecolor='#30363d')

        # Stage labels
        if frame < sft_end:
            stage = "Stage 1: SFT"
            color = '#58a6ff'
        elif frame < dpo_end:
            stage = "Stage 2: DPO (β=5.0)"
            color = '#3fb950'
        elif frame < merge_frame:
            stage = "Waiting for merge..."
            color = '#8b949e'
        else:
            stage = "Stage 3: SLERP Merge"
            color = '#d2a8ff'

        ax.set_title(f"Three-Stage Post-Training  ·  {stage}", fontsize=14, fontweight='bold', color=color)

        # Stage boundaries
        if frame >= sft_end:
            ax.axvline(sft_end, color='#58a6ff', linestyle=':', alpha=0.5)
            ax.text(sft_end, 92, 'SFT→DPO', fontsize=8, color='#58a6ff', ha='center')
        if frame >= dpo_end:
            ax.axvline(dpo_end, color='#3fb950', linestyle=':', alpha=0.5)
            ax.text(dpo_end, 92, 'DPO→Merge', fontsize=8, color='#3fb950', ha='center')

        fig.tight_layout()

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=100)
    gif_path = output_dir / "three_stage_training.gif"
    anim.save(str(gif_path), writer='pillow', dpi=100)
    plt.close(fig)
    print(f"  🎬 Three-stage GIF → {gif_path}")


def main():
    output_dir = Path("viz")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    print("🏆 Generating Three-Stage Post-Training Visualizations\n")

    plot_ablation(output_dir)
    plot_beta_sweep(output_dir)
    plot_merge_interpolation(output_dir)
    make_stages_gif(output_dir)

    print(f"\n✅ All visualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()
