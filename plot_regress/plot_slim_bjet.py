import numpy as np
from scipy.stats import norm
import pandas as pd
import os
from datetime import datetime as dt
import matplotlib as mpl
import re

from puma import (
    Histogram, 
    HistogramPlot, 
    VarVsVar, 
    VarVsVarPlot,
)
from puma.utils import logger
from ftag.hdf5 import H5Reader
from ftag.cuts import Cuts

from utils.reg_utils import (
    plot_median_sigma_profile,
    plot_response_binned
)

def load_df(filepath, model_name, num_jets=None, batch_size=500_000, additional_var=None):
    """Load jets from a single HDF5 file."""

    # Define cuts as before
    cuts = Cuts.from_list([
        ("ptFromTruthDressedWZJet", ">", 20000),
        ("HadronGhostTruthLabelID", "==", 5), #b-jets
        # ("HadronGhostTruthLabelID", "==", 4), #c-jet
        # ("HadronGhostTruthLabelID", "==", 0), #light-jet
        # ("HadronGhostTruthLabelID", "==", 15), #tau-jets
        ("eta", "<", 2.5),
        ("eta", ">", -2.5),
    ])


    jet_vars = ["pt", "eta", "HadronGhostTruthLabelID", "ptFromTruthDressedWZJet", f"{model_name}_ptFromTruthDressedWZJet"]
    if additional_var:
        jet_vars.append(additional_var)
    variables = {"jets": jet_vars}
    reader = H5Reader(
        fname=filepath,
        jets_name="jets",
        batch_size=batch_size,
        do_remove_inf=True,
        shuffle=False,
    )
    data = reader.load(variables=variables, cuts=cuts, num_jets=num_jets)
    return pd.DataFrame(data["jets"])

if __name__ == "__main__":

    print("Loading data...")
    gauss_base = '/home/xzcapwsl/phd/projects/MSci/GN3_v00_lowstats_gausspt_all_offset_beta_25_20250508-T052000/ckpts/epoch=013-val_loss=0.00000__test_ttbar.h5'
    gauss_df = load_df(gauss_base, "jet_pt_regression")

    # std_reg_base = '/home/xucabvsr/salt/logs/GN3_v00_lowstat_20250329-T132850/ckpts/epoch=008-val_loss=0.57783__test_ttbar.h5'
    std_reg_base = '/home/xucabvsr/salt/logs/GN3V00_20250717-T161918/ckpts/epoch=006-val_loss=0.58863__test_ttbar.h5'
    # std_reg_df = load_df(std_reg_base, "GN3V00_10M")


    # fname_gnr = '/home/xucabvsr/salt/logs/GN3V00_GNR_Final/ckpts/epoch=003-val_loss=0.58200__test_ttbar.h5'
    fname_gnr = '/home/xucabvsr/salt/logs/GN3V00_GNR_Final/ckpts/epoch=012-val_loss=0.58122__test_ttbar.h5'
    # GN3_GNR = load_df(fname_gnr, "GN3V00_GNR")

    # fname = '/home/xucabvsr/salt/logs/GN3V00_MoG_GN3V00_MoG_Final/ckpts/epoch=023-val_loss=0.62924__test_ttbar.h5'
    fname = '/home/xucabvsr/salt/logs/GN3V00_MoG_GN3V00_MoG_Final/epoch=016-val_loss=0.58745__test_ttbar.h5'
    GN3_MoG = load_df(fname, "GN3V00_MoG")

    fname_mog_2 = '/home/xucabvsr/salt/logs/GN3V00_MoG_20250904-T063331/ckpts/epoch=004-val_loss=0.58403__test_ttbar.h5'
    GN3_MoG_2 = load_df(fname_mog_2, "GN3V00_MoG")

    fname_mog_3 = '/home/xucabvsr/salt/logs/GN3V00_MoG_Final_3/ckpts/epoch=002-val_loss=0.58997__test_ttbar.h5'
    GN3_MoG_3 = load_df(fname_mog_3, "GN3V00_MoG")
    
    GN3_MoG['GN3V00_MoG_gauss_ptFromTruthDressedWZJet'] = gauss_df['jet_pt_regression_ptFromTruthDressedWZJet']
    # GN3_MoG['GN3V00_GNR_ptFromTruthDressedWZJet'] = GN3_GNR['GN3V00_GNR_ptFromTruthDressedWZJet']
    GN3_MoG['GN3V00_MoG_2_ptFromTruthDressedWZJet'] = GN3_MoG_2['GN3V00_MoG_ptFromTruthDressedWZJet']
    GN3_MoG['GN3V00_MoG_3_ptFromTruthDressedWZJet'] = GN3_MoG_3['GN3V00_MoG_ptFromTruthDressedWZJet']

    print("Data ready!")
    model_names = ["GN3V00_MoG", "GN3V00_MoG_gauss", "GN3V00_MoG_2", "GN3V00_MoG_3"]
    model_label = ["Mixture of Gaussians", "Gaussian", "Mixture of Gaussians 2", "Mixture of Gaussians 3"]

    bins = [20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 150]
    finer_bins = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 110, 120, 130, 140, 150]
    plot_folder = '/home/xucabvsr/plot_regress/'
    plot_median_sigma_profile(
        GN3_MoG,
        "ptFromTruthDressedWZJet",
        "pt",
        bins,
        "$p_{T}^{truth}$",
        plot_folder,
        model_names = model_names,
        model_label = model_label,
    )
    print("Median sigma profile plot done")

    # plot_response_binned(
    #     GN3_MoG,
    #     "pt",
    #     subplot_bin_variable = "ptFromTruthDressedWZJet",
    #     subplot_bins = [20, 25, 60, 80, 100, 120, 150, 180, 210, 250],
    #     logy=True,
    #     # bins = np.arange(0.6, 1.41, 0.01),
    #     plot_filename = plot_folder+f"pt_response_binnedpt_ttbar_MoG.png",
    #     model_name = "GN3V00_MoG"
    # )
    # print("Response binned plot done")
