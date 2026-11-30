import matplotlib.pyplot as plt
import joblib
import os

# Load trained models
ann = joblib.load("model/ann_model.pkl")
ae_data = joblib.load("model/autoencoder_model.pkl")
ae = ae_data["model"]

ann_epochs = list(range(1, ann.n_iter_ + 1))
ann_losses = ann.loss_curve_

ae_epochs = list(range(1, ae.n_iter_ + 1))
ae_losses = ae.loss_curve_

# Create a presentation-quality 2-panel chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# 1. Deep ANN Loss vs Epochs
ax1.plot(ann_epochs, ann_losses, color='#2563eb', marker='o', linewidth=2.5, markersize=6, label='Cross-Entropy Loss')
ax1.axvline(x=ann.n_iter_, color='#dc2626', linestyle='--', linewidth=1.5, label=f'Early Stopping Triggered (Epoch {ann.n_iter_})')
ax1.scatter([ann.n_iter_], [ann_losses[-1]], color='#dc2626', s=90, zorder=5)

ax1.set_title('Supervised Deep ANN: Training Loss vs. Epochs', fontsize=13, fontweight='bold', pad=12)
ax1.set_xlabel('Epochs', fontsize=11, fontweight='semibold')
ax1.set_ylabel('Loss (Log-Loss / Cross-Entropy)', fontsize=11, fontweight='semibold')
ax1.set_xticks(ann_epochs)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)
ax1.annotate(f'Converged Loss: {ann_losses[-1]:.4f}\n(Max Epochs: 150)',
             xy=(ann.n_iter_, ann_losses[-1]),
             xytext=(ann.n_iter_ - 7, ann_losses[-1] + 0.08),
             arrowprops=dict(facecolor='#1e293b', arrowstyle='->', lw=1.2),
             fontsize=9.5, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#f1f5f9', edgecolor='#94a3b8'))

# 2. Deep Autoencoder Loss vs Epochs
ax2.plot(ae_epochs, ae_losses, color='#7c3aed', marker='s', linewidth=2.5, markersize=6, label='Reconstruction MSE Loss')
ax2.axvline(x=ae.n_iter_, color='#dc2626', linestyle='--', linewidth=1.5, label=f'Early Stopping Triggered (Epoch {ae.n_iter_})')
ax2.scatter([ae.n_iter_], [ae_losses[-1]], color='#dc2626', s=90, zorder=5)

ax2.set_title('Deep Autoencoder: Reconstruction Loss vs. Epochs', fontsize=13, fontweight='bold', pad=12)
ax2.set_xlabel('Epochs', fontsize=11, fontweight='semibold')
ax2.set_ylabel('Reconstruction Loss (MSE)', fontsize=11, fontweight='semibold')
ax2.set_xticks(ae_epochs)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)
ax2.annotate(f'Final MSE: {ae_losses[-1]:.4f}\n(Max Epochs: 100)',
             xy=(ae.n_iter_, ae_losses[-1]),
             xytext=(ae.n_iter_ - 6, ae_losses[-1] + 0.04),
             arrowprops=dict(facecolor='#1e293b', arrowstyle='->', lw=1.2),
             fontsize=9.5, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#f1f5f9', edgecolor='#94a3b8'))

plt.suptitle('Deep Learning Training Dynamics & Convergence Curves Across Epochs', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()

output_path = "model/training_epochs_loss_curve.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Chart saved successfully at {output_path}")
