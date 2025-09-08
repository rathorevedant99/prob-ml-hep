import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import h5py
from matplotlib.lines import Line2D

gauss_base = '/home/xzcapwsl/phd/projects/MSci/GN3_v00_lowstats_gausspt_all_offset_beta_25_20250508-T052000/ckpts/epoch=013-val_loss=0.00000__test_ttbar.h5'

def detect_num_gaussians(h5file, dataset='jets', prefix='GN3V00_MoG_ptFromTruthDressedWZJet'):
    ds = h5file[dataset]
    fields = ds.dtype.names  # tuple of field names (columns)
    count = 0
    while f"{prefix}_mean_{count}" in fields:
        count += 1
    return count


def load_mog_data(filename, dataset='jets', prefix='GN3V00_MoG_ptFromTruthDressedWZJet'):
    with h5py.File(filename, 'r') as f, h5py.File(gauss_base, 'r') as f_gauss:
        ds = f[dataset][:100000]
        ds_gauss = f_gauss[dataset][:100000]
        num_gaussians = detect_num_gaussians(f, dataset, prefix)

        target = ds['pt'][:] / 1000.0
        truth_pt = ds['ptFromTruthDressedWZJet'][:] / 1000.0

        pred_gauss = ds_gauss['jet_pt_regression_ptFromTruthDressedWZJet'][:] / 1000.0
        pred_tgt = ds['GN3V00_MoG_ptFromTruthDressedWZJet'][:] / 1000.0

        mus = np.stack([ds[f'{prefix}_mean_{i}'][:] for i in range(num_gaussians)], axis=1) / 1000.0
        sigmas = np.stack([ds[f'{prefix}_stddev_{i}'][:] for i in range(num_gaussians)], axis=1) / 1000.0
        weights = np.stack([ds[f'{prefix}_weight_{i}'][:] for i in range(num_gaussians)], axis=1)

        mask = ~np.isnan(target)
        
        return target[mask], mus[mask], sigmas[mask], weights[mask], num_gaussians, pred_gauss[mask], pred_tgt[mask], truth_pt[mask]



def plot_mog_samples(target, mus, sigmas, weights, indices, num_gaussians, pred_gauss, pred_tgt, truth_pt, ncols=5, figsize=(20, 8)):
    nplots = len(indices)
    nrows = (nplots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        print(f"Plotting jet index: {idx}")
        mu = mus[idx]
        sigma = sigmas[idx]
        w = weights[idx]
        pred_pt_gauss = pred_gauss[idx]
        pred_pt_tgt = pred_tgt[idx]
        nominal_pt = target[idx]
        truth_pt_ = truth_pt[idx]

        x_min = (mu - 20).min()
        x_max = (mu + 20).max()
        x = np.linspace(x_min, x_max, 1000)
        y_total = np.zeros_like(x)

        ax = axes[i]
        for j in range(num_gaussians):
            y = w[j] * norm.pdf(x, mu[j], sigma[j])
            y_total += y
            ax.plot(
                x, y, linestyle='--', alpha=0.5,
                label=f'($\\mu$={mu[j]:.1f}, $\\sigma$={sigma[j]:.1f}, w={w[j]:.2f})'
            )

        ax.plot(x, y_total, color='black', linewidth=2)
        ax.axvline(nominal_pt, color='blue', linestyle='--')
        ax.axvline(truth_pt_, color='purple', linestyle='--')
        ax.axvline(pred_pt_gauss, color='red', linestyle='--')
        ax.axvline(pred_pt_tgt, color='green', linestyle='--')

        ax.set_xlim(x_min, x_max)
        ax.set_xlabel('$p_T$ [GeV]')
        ax.set_ylabel('PDF')
        ax.set_title(f'Jet index: {idx}')
        ax.grid(True)
        ax.legend(fontsize='x-small', loc='upper right', handlelength=1, handleheight=0.5, borderpad=0.3)

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    proxy_lines = [
        Line2D([0], [0], color='black', linewidth=2, label='Mixture PDF'),
        Line2D([0], [0], color='purple', linestyle='--', label='$p_T$ (truth)'),
        Line2D([0], [0], color='blue', linestyle='--', label='$p_T$ (nominal)'),
        Line2D([0], [0], color='red', linestyle='--', label='$p_T$ (Gauss)'),
        Line2D([0], [0], color='green', linestyle='--', label='$p_T$ (MoG)'),
    ]

    # Place a single legend below all subplots
    fig.legend(handles=proxy_lines, loc='lower center', ncol=4, fontsize='medium', frameon=False, bbox_to_anchor=(0.5, -0.05))

# Increase bottom margin to make space for legend
    plt.subplots_adjust(bottom=0.3)

    plt.tight_layout()
    plt.savefig('mog_predictions_subplots.png', bbox_inches='tight')
    plt.close()
    print(f"Saved plot")

def plot_mog_bins(
    target: np.ndarray,
    mus: np.ndarray,
    sigmas: np.ndarray,
    weights: np.ndarray,
    num_gaussians: int,
    nbins: int = 10,
    figsize=(20, 10),
    max_components_to_plot: int = 10000,
):
    """
    Plot bin-wise Mixture of Gaussians model predictions, including all component Gaussians per jet.
    - Shows individual Gaussians (faded)
    - Shows the total PDF as solid black
    - Clamps x-axis tightly
    """

    min_pt, max_pt = 20.0, 150.0
    bins = np.linspace(min_pt, max_pt, nbins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    fig, axes = plt.subplots(2, (nbins + 1) // 2, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i in range(nbins):
        ax = axes[i]
        bin_mask = (target >= bins[i]) & (target < bins[i + 1])
        if not np.any(bin_mask):
            ax.set_title(f"No jets in bin {i}")
            ax.axis("off")
            continue

        bin_mus = mus[bin_mask]       # (N, K)
        bin_sigmas = sigmas[bin_mask]
        bin_weights = weights[bin_mask]
        n_jets, K = bin_mus.shape

        flat_mus = bin_mus.flatten()
        flat_sigmas = bin_sigmas.flatten()
        flat_weights = (bin_weights / n_jets).flatten()

        # Clamp x axis: avoid crazy outliers
        lo = np.percentile(flat_mus - 2 * flat_sigmas, 1)
        hi = np.percentile(flat_mus + 2 * flat_sigmas, 99)
        x = np.linspace(lo, hi, 1000)
        y_total = np.zeros_like(x)

        # Limit number of individual Gaussians plotted
        plot_limit = min(len(flat_mus), max_components_to_plot)
        idxs = np.random.choice(len(flat_mus), size=plot_limit, replace=False)

        for j in idxs:
            y = norm.pdf(x, flat_mus[j], flat_sigmas[j])  # visual-only, unweighted
            ax.plot(x, y, linestyle='--', alpha=0.15, color='gray')

        # Total PDF
        for mu, sigma, w in zip(flat_mus, flat_sigmas, flat_weights):
            y_total += w * norm.pdf(x, mu, sigma)
        ax.plot(x, y_total, color='black', linewidth=2, label='Total PDF')

        ax.axvline(bin_centers[i], color='purple', linestyle='--', linewidth=1.0, label='Bin center')

        ax.set_xlim(lo, hi)
        ax.set_xlabel('$p_T$ [GeV]')
        ax.set_ylabel('PDF')
        ax.set_title(f'Bin [{bins[i]:.1f}, {bins[i+1]:.1f}) | Jets: {n_jets}')
        ax.grid(True)
        ax.legend(fontsize='x-small')

    # Clean up empty plots
    for j in range(nbins, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig('mog_predictions_bins.png')
    plt.close()
    print(f"Saved plot")

if __name__ == "__main__":
    filename = "/home/xucabvsr/salt/logs/GN3V00_MoG_mixture_var_2/ckpts/epoch=006-val_loss=0.59192__test_ttbar.h5"
    print(f"Loading data")
    target, mus, sigmas, weights, num_gaussians, pred_gauss, pred_tgt, truth_pt = load_mog_data(filename)

    random_indices = np.random.choice(len(target), size=10, replace=False)
    print(f"Plotting samples")
    plot_mog_samples(target, mus, sigmas, weights, random_indices, num_gaussians, pred_gauss, pred_tgt, truth_pt)
    print(f"Plotting bins")
    plot_mog_bins(target, mus, sigmas, weights, num_gaussians)
