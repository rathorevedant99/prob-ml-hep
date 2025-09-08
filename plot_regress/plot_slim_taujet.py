import numpy as np
from scipy.stats import norm
import pandas as pd
import os
from datetime import datetime as dt
from puma import (
    Histogram, 
    HistogramPlot, 
    VarVsVar, 
    VarVsVarPlot,
)
from puma.utils import logger
import matplotlib as mpl
from utils.data_utils import (
    read_jets_from_test_file, 
    process_jets_data,
    standardise_jet_regression_labels,
    calculate_discriminant_hbb,
    find_WP_cut,
)

from utils.reg_utils import (
    plot_response_overall,
    get_mean_and_width,
    plot_median_sigma_profile,
    bootstrap_uncertainties,
    plot_response_binned,
    plot_median_sigma_profile_multiple
)
import h5py
from ftag.cuts import Cuts
from ftag.hdf5.h5reader import H5Reader
import glob

decay_label = [r"$\tau \rightarrow h^\pm$", 
               r"$\tau \rightarrow h^\pm \pi^0$", 
               r"$\tau \rightarrow h^\pm \geq 2\pi^0$",
               r"$\tau \rightarrow 3h^\pm$", 
               r"$\tau \rightarrow 3h^\pm \geq 1\pi^0$", 
]
def smart_fit_gaussian(input_data, initial_cuts=None, n_sigma=1, n_refits=2):
    # Apply cuts if given
    initial_data = input_data.copy() # not to accidentally modify the input data
    if initial_cuts is not None:
        #print(f"initial cuts: {initial_cuts}")
        initial_data = initial_data[(initial_data>initial_cuts[0]) & (initial_data<initial_cuts[1])]    
    # fit gaussian
    mu, sigma = norm.fit(initial_data)
    #print(f"Initial: mu = {mu:.3f}, sigma = {sigma:.3f}")
    if n_refits > 0:
        for i in range(n_refits):
            # find new limits
            new_cuts = [0, 0]
            new_cuts[0] = mu - n_sigma*sigma
            new_cuts[1] = mu + n_sigma*sigma
            #print(f"new cuts: {new_cuts}")
            # refit gaussian
            mu, sigma = norm.fit(input_data[(input_data>new_cuts[0]) & (input_data<new_cuts[1])])
            #print(f"Refit {i+1}: mu = {mu:.3f}, sigma = {sigma:.3f}")
    else:
        new_cuts = initial_cuts
    return new_cuts, mu, sigma

def load_df(file_pattern, num_jets=None, batch_size=500_000):
    """Loads and filters data from HDF5 files matching a pattern using H5Reader.

    Parameters
    ----------
    file_pattern : str
        Glob pattern (e.g., "/data/*.h5") for HDF5 files
    num_jets : int, optional
        Max number of jets to load
    batch_size : int, optional
        Batch size to read at a time

    Returns
    -------
    pd.DataFrame
        Filtered jet data as a pandas DataFrame
    """
    # Expand wildcard pattern into list of file paths
    file_paths = glob.glob(file_pattern)
    if not file_paths:
        raise FileNotFoundError(f"No files matched pattern: {file_pattern}")

    # Define cuts as before
    cuts = Cuts.from_list([
        ("pt", ">", 20000),
        ("pt", "<", 250000),
        ("eta", "<", 2.5),
        ("eta", ">", -2.5),
        ("eventNumber", "%10==", 9),
    ])

    # Define required variables
    jet_vars = [
        "pt", "eta", "eventNumber",
        "HadronConeExclTruthLabelID", "HadronGhostTruthLabelID",
        "HadronConeExclExtendedTruthLabelID", "HadronGhostExtendedTruthLabelID",
        "GN3_v00_lowstat_taupt_only_ptvis", "GN3_v00_lowstat_taupt_additional_nan_ptvis",
        "matchedToTauJet", "matchedToTruthTaus", "decayModeFromTruthTaus",
        "pt_visFromTruthTaus", "ptFinalCalibFromTauJet"
    ]

    variables = {"jets": jet_vars}

    reader = H5Reader(
        fname=file_paths,
        jets_name="jets",
        batch_size=batch_size,
        do_remove_inf=True,
        shuffle=True
    )

    data = reader.load(variables=variables, cuts=cuts, num_jets=num_jets)

    df = pd.DataFrame(data["jets"])

    return df

if __name__ == "__main__":
    # fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstat_taupt_only_ori_20250510-T165058/ckpts/epoch=075-val_loss=0.00000__test_tau_decay.h5'
    fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstats_flow_all_20250506-T022012/ckpts/epoch=017-val_loss=0.00000__test_tau_decay.h5'
    with h5py.File(fname, 'r') as hdf:
        jets_array = np.array(hdf.get('jets'))
    # jets = pd.DataFrame(jets_array)
    jets_unfiltered = pd.DataFrame(jets_array)
    print(len(jets_unfiltered))
    # jets = jets_unfiltered
    jets = jets_unfiltered[
        (jets_unfiltered['HadronGhostTruthLabelID'] == 15) &
        (jets_unfiltered['matchedToTauJet'] == 1) &
        (jets_unfiltered['matchedToTruthTaus'] == 1) &
        # (jets_unfiltered['matchedToTruthDressedWZJet'] == 1) &
        (jets_unfiltered['pt_visFromTruthTaus'] > 20) &
        # (jets_unfiltered['eta'] < 2.5) &
        # (jets_unfiltered['eta'] > -2.5) 
        (jets_unfiltered['eta'].abs() < 2.5) &
        ((jets_unfiltered['eta'].abs() < 1.37) | (jets_unfiltered['eta'].abs() > 1.52))
        & ((jets_unfiltered['eventNumber'] % 10 == 9))
        # & (jets_unfiltered['decayModeFromTruthTaus'] == 0)
                           ]
    print(len(jets))

    fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstat_taupt_only_all_20250510-T165138/ckpts/epoch=078-val_loss=0.00000__test_tau_decay.h5'
    # fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstats_flow_all_gamma_20250514-T102327/ckpts/epoch=014-val_loss=0.00000__test_tau_decay.h5'
    # fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstat_taupt_additional_nan_20250428-T095920/ckpts/epoch=018-val_loss=0.57870__test_tau_decay.h5'
    # fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstats_flow_all_20250506-T022012/ckpts/epoch=017-val_loss=0.00000__test_tau_decay.h5'
    with h5py.File(fname, 'r') as hdf:
        jets_array = np.array(hdf.get('jets'))
    # jets = pd.DataFrame(jets_array)
    jets_unfiltered = pd.DataFrame(jets_array)
    print(len(jets_unfiltered))
    # jets = jets_unfiltered
    jets_fallback = jets_unfiltered[
        (jets_unfiltered['HadronGhostTruthLabelID'] == 15) &
        (jets_unfiltered['matchedToTauJet'] == 1) &
        (jets_unfiltered['matchedToTruthTaus'] == 1) &
        # (jets_unfiltered['matchedToTruthDressedWZJet'] == 1) &
        (jets_unfiltered['pt_visFromTruthTaus'] > 20) &
        # (jets_unfiltered['eta'] < 2.5) &
        # (jets_unfiltered['eta'] > -2.5)
        (jets_unfiltered['eta'].abs() < 2.5) &
        ((jets_unfiltered['eta'].abs() < 1.37) | (jets_unfiltered['eta'].abs() > 1.52)) 
        & ((jets_unfiltered['eventNumber'] % 10 == 9))
        # & (jets_unfiltered['decayModeFromTruthTaus'] == 0)
                           ]
    print(len(jets_fallback))

    fname='/share/rcifdata/wlai/tools/salt/logs/GN3_v00_lowstats_flow_all_gamma_20250514-T102327/ckpts/epoch=014-val_loss=0.00000__test_tau_decay.h5'
    with h5py.File(fname, 'r') as hdf:
        jets_array = np.array(hdf.get('jets'))
    # jets = pd.DataFrame(jets_array)
    jets_unfiltered = pd.DataFrame(jets_array)
    print(len(jets_unfiltered))
    # jets = jets_unfiltered
    jets_third = jets_unfiltered[
        (jets_unfiltered['HadronGhostTruthLabelID'] == 15) &
        (jets_unfiltered['matchedToTauJet'] == 1) &
        (jets_unfiltered['matchedToTruthTaus'] == 1) &
        # (jets_unfiltered['matchedToTruthDressedWZJet'] == 1) &
        (jets_unfiltered['pt_visFromTruthTaus'] > 20) &
        # (jets_unfiltered['eta'] < 2.5) &
        # (jets_unfiltered['eta'] > -2.5)
        (jets_unfiltered['eta'].abs() < 2.5) &
        ((jets_unfiltered['eta'].abs() < 1.37) | (jets_unfiltered['eta'].abs() > 1.52)) 
        & ((jets_unfiltered['eventNumber'] % 10 == 9))
        # & (jets_unfiltered['decayModeFromTruthTaus'] == 0)
                           ]
    print(len(jets_third))

    jets['GN3_v00_lowstats_flow_all_gamma_pt_label_handle2'] = jets_third['GN3_v00_lowstats_flow_all_gamma_pt_label_handle2']

    plot_folder = '/share/rcifdata/wlai/dataset/gn3_v00/config/puma_config/p6698/tau_pt/gamma/all/'
    # Binned plots
    # plot_response_binned(
    #     jets,
    #     "pt",
    #     # "ptFinalCalibFromTauJets",
    #     # subplot_bin_variable = "ptFromTruthDressedWZJet",
    #     subplot_bin_variable = "pt_visFromTruthTaus",
    #     subplot_bins = [20, 40, 60, 80, 100, 120, 150, 180, 210, 250],
    #     # subplot_bins = [250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000],
    #     logy=True,
    #     bins = np.arange(0.2, 1.8, 0.01),
    #     plot_filename = plot_folder+f"pt_response_binnedpt_ttbar.png",
    #     # model_name = "GN3_tracklabel_pos_regress"
    #     model_name = "GN3_v00_lowstat_tauptonly"
    # )
    # plot_median_sigma_profile(
    #     jets,
    #     # "ptFromTruthDressedWZJet",
    #     "pt_visFromTruthTaus",
    #     # "pt",
    #     "ptFinalCalibFromRecoTauJet",
    #     [20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 150],
    #     # [250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000],
    #     "$p_{T}^{truth}$",
    #     plot_folder,
    #     model_name = "GN3_v00_lowstat_tauptonly_pt_visFromTruthTaus",
    #     # model_names = ["GN3_v00_lowstat_pt", "GN3_v00_lowstat_tau_pt"]
    # )

plot_median_sigma_profile_multiple(
    df=jets,
    df_fallback=jets_fallback,
    x_variable="pt_visFromTruthTaus",
    y_variable="ptFinalCalibFromTauJet",
    x_bins=[20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 150],
    x_label="$p_{T}^{truth}$",
    plot_folder=plot_folder,
    # model_names=["GN3_v00_lowstat_taupt_only_ori_pt_visFromTruthTaus", "GN3_v00_lowstat_taupt_only_all_pt_visFromTruthTaus"],
    # model_label=["Tau pT only", "Tau pT only (more flow info)"],
    # model_df = ["nominal", "fallback"],
    ratio_mine = True,
    model_names=["GN3_v00_lowstat_taupt_only_all_pt_visFromTruthTaus", "GN3_v00_lowstats_flow_all_pt_label_handle2", "GN3_v00_lowstats_flow_all_gamma_pt_label_handle2"],
    model_label=["Tau pT only (more flow info)", "GN3 + tau pT task", "GN3 + tau pT task (gamma)"],
    model_df = ["fallback", "nominal", "nominal"],
    # decay_label=decay_label[0],
)


    # plot_median_sigma_profile(
    #         jets_Higgs_plot,
    #         "D_GN2Xv01_hbb",
    #         "mass",
    #         [-8, -2, 0, 2, 4, 5, 6, 7, 8], #10,
    #         r"$D^{\rm GN2Xv01}$",
    #         plot_folder+f"on_eval_set/{eval_type}/"
    #     )