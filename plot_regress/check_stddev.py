import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import scipy.stats as stats
import os

def compute_picp(mu, sigma, y_true, confidence=0.682):
    """
    Compute the Prediction Interval Coverage Probability (PICP)
    
    Parameters:
        mu : np.ndarray - predicted means
        sigma : np.ndarray - predicted stddevs
        y_true : np.ndarray - ground truth targets
        confidence : float - e.g. 0.682 for 1σ, 0.955 for 2σ, 0.997 for 3σ

    Returns:
        picp : float - fraction of points covered
    """
    # Convert confidence to z-score
    z = norm.ppf((1 + confidence) / 2)

    lower = mu - z * sigma
    upper = mu + z * sigma

    covered = (y_true >= lower) & (y_true <= upper)
    return np.mean(covered)

def load_df(fname):
    with h5py.File(fname, 'r') as hdf:
        df_unfiltered = pd.DataFrame(np.array(hdf.get('jets')))

    # df = df_unfiltered.loc[(df_unfiltered['ptFromTruthDressedWZJet'] > 20000) & (df_unfiltered['ptFromTruthDressedWZJet'] < 250000) &
    #                     (df_unfiltered['eta'] < 2.5) & (df_unfiltered['eta'] > -2.5)
    #                     # & (df_unfiltered['matched_extended'] == 1)
    #                     ]

    df = df_unfiltered.loc[(df_unfiltered['ptFromTruthDressedWZJet'] > 250000) & (df_unfiltered['ptFromTruthDressedWZJet'] < 6000000) &
                        (df_unfiltered['eta'] < 2.5) & (df_unfiltered['eta'] > -2.5)
                        # & (df_unfiltered['matched_extended'] == 1)
                        ]
    
    return df

# fname = '/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstats_gausspt_all_offset_beta_25_20250508-T052000/ckpts/epoch=013-val_loss=0.00000__test_merged_final_matched.h5'
fname = '/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstats_gausspt_all_offset_beta_25_20250508-T052000/ckpts/epoch=013-val_loss=0.00000__test_zprime.h5'
df = load_df(fname)

plot_folder = "/share/rcifdata/wlai/dataset/gn3_v00/config/puma_config/p6698/gauss_pt/stddev/allofset_beta25_zprime"
os.makedirs(plot_folder, exist_ok=True)
# Inclusive
mu = df['jet_pt_regression_ptFromTruthDressedWZJet'].to_numpy()
sigma = df['jet_pt_regression_ptFromTruthDressedWZJet_stddev'].to_numpy()
y_true = df['ptFromTruthDressedWZJet'].to_numpy()
valid_mask = ~np.isnan(y_true) & ~np.isnan(sigma)

# for conf in [0.682, 0.955, 0.997]:
#     picp = compute_picp(mu[valid_mask], sigma[valid_mask], y_true[valid_mask], confidence=conf)
#     print(f'PICP at {int(conf*100)}% confidence: {picp:.3f}')

# Load z-scores
z = (mu[valid_mask] - y_true[valid_mask]) / sigma[valid_mask]

# Histogram
plt.figure()
x = np.linspace(-5, 5, 100)
plt.hist(z, bins=x, density=True, alpha=0.7, label='z-score histogram')
plt.plot(x, stats.norm.pdf(x), 'r--', label='Standard Normal PDF')
plt.xlabel('z')
plt.ylabel('Density')
plt.legend()
# PICP text
conf_levels = [0.682, 0.955, 0.997]
picp_values = [compute_picp(mu[valid_mask], sigma[valid_mask], y_true[valid_mask], c) for c in conf_levels]
picp_text = "\n".join([
    f"{int(c * 100)}%: {p:.2f}" for c, p in zip(conf_levels, picp_values)
])
plt.text(0.98, 0.98, picp_text, ha='right', va='top', transform=plt.gca().transAxes, fontsize=9,
         bbox=dict(boxstyle="round,pad=0.3", edgecolor='gray', facecolor='white', alpha=0.7))
plt.title('Inclusive Normalized Residuals vs Standard Normal')
plt.grid(True)
plt.savefig(plot_folder+f"/inclusive_norm_dist.png")


# pT mask
# subplot_bins = [20, 25, 60, 80, 100, 120, 150, 180, 210, 250]
subplot_bins = [250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000]
fig, axs = plt.subplots(3, 3, figsize=(12, 9), sharex='col', sharey='row', gridspec_kw={'hspace': 0, 'wspace': 0})
conf_levels = [0.682, 0.955, 0.997]
x_vals = np.linspace(-5, 5, 100)
total_jets = len(df)

for idx in range(len(subplot_bins) - 1):
    row = idx // 3
    col = idx % 3
    ax = axs[row, col]

    # Bin mask
    mask = (
        (df['ptFromTruthDressedWZJet'] / 1000 >= subplot_bins[idx]) &
        (df['ptFromTruthDressedWZJet'] / 1000 < subplot_bins[idx + 1])
    )

    sub_df = df[mask]
    if sub_df.empty:
        ax.set_visible(False)
        continue

    mu = sub_df['jet_pt_regression_ptFromTruthDressedWZJet'].to_numpy()
    sigma = sub_df['jet_pt_regression_ptFromTruthDressedWZJet_stddev'].to_numpy()
    y_true = sub_df['ptFromTruthDressedWZJet'].to_numpy()

    valid = ~np.isnan(y_true) & ~np.isnan(sigma)
    z = (mu[valid] - y_true[valid]) / sigma[valid]

        # Only label legend once for global figure legend
    label_z = 'z-score' if idx == 0 else None
    label_pdf = 'Normal PDF' if idx == 0 else None

    # Plot histogram
    ax.hist(z, bins=x_vals, density=True, alpha=0.7, label=label_z, color='C0')
    ax.plot(x_vals, norm.pdf(x_vals), 'r--', label=label_pdf)
    ax.grid(True)
    if row == 2:
        ax.set_xlabel('z')
    if col == 0:
        ax.set_ylabel('Density')

        # Percentage of jets
    frac = len(sub_df) / len(df) * 100
    ax.text(0.03, 0.95, f"{frac:.1f}% of jets", transform=ax.transAxes,
            ha='left', va='top', fontsize=8, alpha=0.5)

    # pT bin label
    pt_text = rf"${subplot_bins[idx]} < p_T^{{\mathrm{{truth}}}} < {subplot_bins[idx + 1]}$ GeV"
    ax.text(0.97, 0.97, pt_text, transform=ax.transAxes,
            ha='right', va='top', fontsize=9, bbox=dict(facecolor='white', edgecolor='none', alpha=0.6))

    # PICP values
    picp_text = "\n".join(
        [f"{int(c * 100)}%: {compute_picp(mu[valid], sigma[valid], y_true[valid], c):.2f}"
         for c in conf_levels]
    )
    ax.text(0.97, 0.78, picp_text, transform=ax.transAxes,
            ha='right', va='top', fontsize=8, bbox=dict(facecolor='white', edgecolor='none', alpha=0.6))

# Add legend only once
# axs[0, 0].legend(loc='upper left')
# handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(loc='upper right', bbox_to_anchor=(0.93, 0.97), frameon=False)

# fig.suptitle('Normalized Residuals vs Standard Normal across $p_T$ bins', fontsize=14)
# plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(plot_folder+f"/per_bin_norm_dist.png")


plt.figure(figsize=(8, 6))
plt.scatter(
    df['jet_pt_regression_ptFromTruthDressedWZJet']/1000,
    df['jet_pt_regression_ptFromTruthDressedWZJet_stddev']/1000,
    alpha=0.6, edgecolor='k'
)
plt.xlabel('Prediction')
plt.ylabel('Std Dev')
plt.title('Scatter Plot of Regression pt vs Std Dev')
plt.grid(True)
plt.tight_layout()
plt.savefig(plot_folder+f"/stdvspT.png")
