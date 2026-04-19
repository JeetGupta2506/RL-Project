import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.ndimage import uniform_filter1d

# ── Actual logged values from the notebook run ────────────────────────────
data = [
    # (step, lambda_pos, psr)
    (0,   1.025, 0.00),
    (10,  1.000, 1.00),
    (20,  1.050, 0.25),
    (30,  1.037, 0.50),
    (40,  1.037, 1.00),
    (50,  1.037, 1.00),
    (60,  1.000, 1.00),
    (70,  1.000, 0.25),
    (80,  1.000, 0.75),
    (90,  0.900, 1.00),
    (100, 0.825, 1.00),
    (110, 0.837, 0.50),
    (120, 0.875, 0.25),
    (130, 0.912, 0.75),
    (140, 0.950, 1.00),
    (150, 0.887, 0.50),
    (160, 0.800, 0.50),
    (170, 0.800, 0.25),
    (180, 0.825, 0.75),
    (190, 0.800, 0.75),
    (200, 0.800, 1.00),
    (210, 0.700, 1.00),
    (220, 0.638, 0.75),
    (230, 0.663, 0.75),
    (240, 0.688, 0.25),
    (250, 0.613, 0.75),
    (260, 0.600, 0.75),
    (270, 0.488, 0.50),
    (280, 0.413, 0.75),
    (290, 0.338, 1.00),
    (300, 0.275, 0.50),
    (310, 0.200, 0.50),
    (320, 0.250, 0.50),
    (330, 0.188, 0.25),
    (340, 0.100, 0.75),
    (350, 0.113, 0.25),
]

steps   = np.array([d[0] for d in data])
lambdas = np.array([d[1] for d in data])
psrs    = np.array([d[2] for d in data])

# Smooth PSR for cleaner curve (lambda is already smooth)
psr_smooth = uniform_filter1d(psrs, size=5)

# ── Styling ───────────────────────────────────────────────────────────────
NAVY      = '#0D1B2A'
TEAL      = '#1DB8A0'
ORANGE    = '#F5A623'
SUBTITLE_BG = '#1a2e42'

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(NAVY)
ax.set_facecolor(NAVY)

# ── Lines ─────────────────────────────────────────────────────────────────
ax.plot(steps, lambdas,    color=TEAL,   linewidth=2.5, label='λ_pos (Adaptive Lambda)', zorder=3)
ax.plot(steps, psr_smooth, color=ORANGE, linewidth=2.5, label='PSR (Positive Sample Rate)', zorder=3)

# ── Title block ───────────────────────────────────────────────────────────
fig.text(
    0.5, 1.01,
    'Results: λ Self-Regulates as the Model Improves',
    ha='center', va='bottom',
    fontsize=14, fontweight='bold', color='white',
    transform=ax.transAxes,
)

# Subtitle banner
ax.text(
    0.5, 1.085,
    'λ decreased automatically from 1.0 → 0.11 over training — with zero manual tuning',
    ha='center', va='center',
    fontsize=9.5, color=TEAL, style='italic',
    transform=ax.transAxes,
    bbox=dict(boxstyle='round,pad=0.4', facecolor=SUBTITLE_BG, edgecolor='none'),
)

# ── Axes styling ──────────────────────────────────────────────────────────
ax.set_xlim(0, 350)
ax.set_ylim(-0.05, 1.25)
ax.set_xlabel('Training Step', color='#aaaaaa', fontsize=10)
ax.tick_params(colors='#aaaaaa', labelsize=9)
for spine in ax.spines.values():
    spine.set_edgecolor('#334455')
ax.yaxis.set_tick_params(labelcolor='#aaaaaa')
ax.xaxis.set_tick_params(labelcolor='#aaaaaa')
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])
ax.grid(True, color='#223344', linewidth=0.6, linestyle='--', alpha=0.6)

# ── Epoch boundary ────────────────────────────────────────────────────────
ax.axvline(x=250, color='#556677', linewidth=1.2, linestyle=':', zorder=2)
ax.text(252, 1.15, 'End\nEpoch 1', color='#889aaa', fontsize=7.5, va='top')

# ── Annotations ───────────────────────────────────────────────────────────
ax.annotate(
    'λ = 1.0 (start)',
    xy=(0, 1.025), xytext=(20, 1.17),
    fontsize=8, color=TEAL,
    arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.2),
)
ax.annotate(
    'λ = 0.11 (end)',
    xy=(350, 0.113), xytext=(290, 0.25),
    fontsize=8, color=TEAL,
    arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.2),
)

# ── Legend ────────────────────────────────────────────────────────────────
legend = ax.legend(
    loc='upper right', fontsize=9,
    facecolor='#1a2e42', edgecolor='#334455', labelcolor='white',
    framealpha=0.85,
)

plt.tight_layout()
plt.savefig('lambda_trajectory.png', dpi=200, bbox_inches='tight',
            facecolor=NAVY, edgecolor='none')
plt.show()
print("Saved → lambda_trajectory.png")
