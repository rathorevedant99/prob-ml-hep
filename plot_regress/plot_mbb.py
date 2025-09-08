import h5py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

# Function to compute invariant mass of two jets
def compute_mbb(pt1, eta1, phi1, pt2, eta2, phi2, m1=0.0, m2=0.0):
    px1 = pt1 * np.cos(phi1)
    py1 = pt1 * np.sin(phi1)
    pz1 = pt1 * np.sinh(eta1)
    E1  = np.sqrt(px1**2 + py1**2 + pz1**2 + m1**2)

    px2 = pt2 * np.cos(phi2)
    py2 = pt2 * np.sin(phi2)
    pz2 = pt2 * np.sinh(eta2)
    E2  = np.sqrt(px2**2 + py2**2 + pz2**2 + m2**2)

    E = E1 + E2
    px = px1 + px2
    py = py1 + py2
    pz = pz1 + pz2

    mbb = np.sqrt(np.maximum(0, E**2 - (px**2 + py**2 + pz**2)))  # avoid negative sqrt due to rounding
    return mbb

# Function to compute median and resolution
def get_median_and_resolution(data):
    median = np.median(data)
    p16, p84 = np.percentile(data, [15.9, 84.1])
    resolution = (p84 - p16) / 2
    return median, resolution

# Directory containing HDF5 files
# input_dir = '/share/lustre/wlai/datasets/atlas/gn3v00/p6698/aod/mc20_13TeV.700494.Sh_2211_ZbbZll.recon.DAOD.FTAG1.ntuple.e8338_s3681_r13144/'
input_dir = '/share/lustre/wlai/datasets/atlas/gn3v00/p6698/aod/mc20_13TeV.345055.PowhegPythia8EvtGen_NNPDF3_AZNLO_ZH125J_MINLO_llbb_VpT.recon.DAOD.FTAG1.ntuple.e5706_s3681_r13144/'
file_list = glob.glob(os.path.join(input_dir, '*.h5'))
print(file_list)

# Storage for mass values
mbb_pred, mbb_calib, mbb_truth = [], [], []
selected_event_count = 0  # Event counter

# Process each file
for fname in file_list:
    with h5py.File(fname, 'r') as hdf:
        jets_unfiltered = pd.DataFrame(np.array(hdf.get('jets')))

    jets = jets_unfiltered[
        (jets_unfiltered['HadronConeExclTruthLabelID'] == 5) &
        (jets_unfiltered['ptFromTruthDressedWZJet'] > 20) &
        (jets_unfiltered['eta'] < 2.5) &
        (jets_unfiltered['eta'] > -2.5)
                           ]

    # Group by event
    for _, bjets in jets.groupby('eventNumber'):
        if len(bjets) != 2:
            continue
        
        selected_event_count += 1  # Count event

        eta1, phi1 = bjets.iloc[0]['eta'], bjets.iloc[0]['phi']
        eta2, phi2 = bjets.iloc[1]['eta'], bjets.iloc[1]['phi']

        # Predicted pt
        pt1 = bjets.iloc[0]['GN3PflowMuonsV00_ptFromTruthDressedWZJet']/1000
        pt2 = bjets.iloc[1]['GN3PflowMuonsV00_ptFromTruthDressedWZJet']/1000
        mbb_pred.append(compute_mbb(pt1, eta1, phi1, pt2, eta2, phi2))

        # Calibrated pt
        pt1 = bjets.iloc[0]['pt']/1000
        pt2 = bjets.iloc[1]['pt']/1000
        mbb_calib.append(compute_mbb(pt1, eta1, phi1, pt2, eta2, phi2))

        # Truth pt
        pt1 = bjets.iloc[0]['ptFromTruthDressedWZJet']/1000
        pt2 = bjets.iloc[1]['ptFromTruthDressedWZJet']/1000
        mbb_truth.append(compute_mbb(pt1, eta1, phi1, pt2, eta2, phi2))

print(f"Total selected events with exactly two b-jets passing cuts: {selected_event_count}")


truth_median, truth_res = get_median_and_resolution(mbb_truth)
calib_median, calib_res = get_median_and_resolution(mbb_calib)
pred_median, pred_res = get_median_and_resolution(mbb_pred)

# Plot
plt.figure(figsize=(8, 6))
bins = np.linspace(0, 200, 100)
plt.hist(mbb_truth, bins=bins, histtype='step', linewidth=2, label='Truth', color='black', linestyle='dashdot')
plt.hist(mbb_calib, bins=bins, histtype='step', linewidth=2, label='Nominal Calibration', color='blue', linestyle='dashed')
plt.hist(mbb_pred, bins=bins, histtype='step', linewidth=2, label='GN3PflowMuonsV00', color='red')
plt.text(
    0.95, 0.95,
    f'N = {selected_event_count}',
    horizontalalignment='right',
    verticalalignment='top',
    transform=plt.gca().transAxes,
    fontsize=12,
    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3')
)

textstr = '\n'.join((
    rf'Truth: {truth_median:.1f} ± {truth_res:.1f} GeV',
    rf'Calib: {calib_median:.1f} ± {calib_res:.1f} GeV',
    rf'GN3: {pred_median:.1f} ± {pred_res:.1f} GeV'
))

plt.text(
    0.95, 0.80, textstr,
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='gray')
)
plt.xlabel(r'$m_{bb}$ [GeV]')
plt.ylabel('a.u.')
plt.yscale('linear')
plt.legend(loc="upper left")
plt.grid(True)
plt.title(r'Reconstructed $m_{bb}$ from $H \to b\bar{b}$')
plt.tight_layout()
plt.show()
plt.savefig('/share/rcifdata/wlai/dataset/gn3_v00/config/puma_config/p6698/Higgs_mbb_test_label.png')