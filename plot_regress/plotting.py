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
)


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


if __name__ == "__main__":
    
    # SET PARAMS HERE

    rcif_logs_dir = "/share/rcifdata/avaitkus/latest/salt/salt/logs/"
    #save_folder_name = "2024-05-PubNote"
    model_name = "GN2XRegOnly-latest-mergedFlow-varlen-lowLR_20240922-T104801/ckpts/epoch=035-val_loss=0.13363"
    model_name_short = model_name.split("_")[0]
    plot_folder = "/share/rcifdata/avaitkus/saltPlotTools/plots/2024-10-24-binnedResponse/"
    #higgs_label_selection = [11]
    
    # https://gitlab.cern.ch/atlas/athena/-/blob/main/PhysicsAnalysis/AnalysisCommon/ParticleJetTools/ParticleJetTools/LargeRJetLabelEnum.h?ref_type=heads#L15
    TruthLabel_selections = {
        "Hbb": [11], # 11 - Hbb
        "Higgs_inc": [11, 12, 13], # 11 - Hbb, 12 - Hcc, 13 - other_From_H
        "Zbb": [3], # 3 - Zbb
        "Top": [1], # 1 - tqqb
    }
    filter_truth = False
    postTag = False
    postTag_modelName = "GN2Xv01"
    postTag_target = "hbb"
    manual_postTag_WPs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.77, 0.8, 0.9]
    manual_WP_sample = "ZH" # "flatmassHbb" # 
    manual_WPs = False
    GN2Xv01_WP_cuts = {
        0.50 : 4.335,
        0.55 : 4.087,
        0.60 : 3.818,
        0.65 : 3.518,
        0.70 : 3.166,
        0.75 : 2.735,
        0.80 : 2.211,
        0.85 : 1.560,
    }
    postTag_WP_main = 0.7
    if manual_WPs:
        assert postTag_WP_main in manual_postTag_WPs
        assert manual_WP_sample in ["ZH", "flatmassHbb"]
    else:
        assert postTag_WP_main in GN2Xv01_WP_cuts
    postTag_WP_cuts = {}
    plot_WPs = False

    overall_mass_cut = None #(40, 300)
    overall_pt_cut = (250, 1300)
    max_jets = None

    # END OF SET PARAMS

    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Finding WPs")
    if not manual_WPs:
        postTag_WP_cuts = GN2Xv01_WP_cuts
    else:
        if manual_WP_sample == "ZH":
            jets_Hbb_forWPs = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_ZH125J_output_test.h5", max_jets=max_jets)
        elif manual_WP_sample == "flatmassHbb":
            jets_Hbb_forWPs = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_hbb.h5", max_jets=max_jets)    
        jets_Hbb_forWPs = calculate_discriminant_hbb(jets_Hbb_forWPs, postTag_modelName)
        jets_Hbb_forWPs = standardise_jet_regression_labels(jets_Hbb_forWPs, model_name=model_name_short)
        jets_Hbb_forWPs = process_jets_data(jets_Hbb_forWPs, print_stats=False, mask=jets_Hbb_forWPs["p_truthMass"]>40e3)
        jets_Hbb_forWPs = jets_Hbb_forWPs[jets_Hbb_forWPs["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Hbb"])]
        for WP in manual_postTag_WPs:
            postTag_WP_cuts[WP] = find_WP_cut(jets_Hbb_forWPs, postTag_modelName, WP)
    
    if plot_WPs:
        jets_Hbb_forPlotPeak = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_ZH125J_output_test.h5", max_jets=max_jets)
        jets_Hbb_forPlotPeak = calculate_discriminant_hbb(jets_Hbb_forPlotPeak, postTag_modelName)
        jets_Hbb_forPlotPeak = standardise_jet_regression_labels(jets_Hbb_forPlotPeak, model_name=model_name_short)
        jets_Hbb_forPlotPeak = process_jets_data(jets_Hbb_forPlotPeak, print_stats=False, mask=jets_Hbb_forPlotPeak["p_truthMass"]>40e3)
        jets_Hbb_forPlotPeak = jets_Hbb_forPlotPeak[jets_Hbb_forPlotPeak["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Hbb"])]

        if not manual_WPs or manual_WP_sample == "ZH":
            jets_Hbb_forPlot = jets_Hbb_forPlotPeak.copy()
        elif manual_WP_sample == "flatmassHbb":
            jets_Hbb_forPlot = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_hbb.h5", max_jets=max_jets)
            jets_Hbb_forPlot = calculate_discriminant_hbb(jets_Hbb_forPlot, postTag_modelName)
            jets_Hbb_forPlot = standardise_jet_regression_labels(jets_Hbb_forPlot, model_name=model_name_short)
            jets_Hbb_forPlot = process_jets_data(jets_Hbb_forPlot, print_stats=False, mask=jets_Hbb_forPlot["p_truthMass"]>40e3)
        import matplotlib.pyplot as plt
        import mplhep as hep        
        hep.style.use(hep.style.ATLAS)
        plt.figure()
        hep.atlas.label(
                data=False,
                label="Internal",
            )
        plt.hist(jets_Hbb_forPlot[f"D_{postTag_modelName}_{postTag_target}"], bins=100, histtype='step', density=False, stacked=False, label="Hbb")
        colors = plt.cm.rainbow(np.linspace(0, 1, len(postTag_WP_cuts)))
        for i, WP_cut in enumerate(postTag_WP_cuts):
            plt.axvline(postTag_WP_cuts[WP_cut], ls="--", label=f"{int(100*WP_cut)}%", color=colors[i])
        plt.legend()
        plt.xlabel(r"$D^{\rm GN2Xv01}$")
        plt.ylabel("Counts")
        plt.savefig(plot_folder+"WPs/WPs.png")
        plt.yscale('log')
        plt.savefig(plot_folder+"WPs/WPs_log.png")
        print(f"WP cuts: {postTag_WP_cuts}")
        
        hbb_fit_mass_range = [100, 150]
        Higgs_reco_width, Higgs_pred_width = [], []
        Higgs_improvements = []
        for WP_cut in postTag_WP_cuts:
            jets_Hbb_slice = jets_Hbb_forPlotPeak[jets_Hbb_forPlotPeak[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[WP_cut]].copy()
            Higgs_peak_median_reco, Higgs_peak_sigma_reco = get_mean_and_width(jets_Hbb_slice[(jets_Hbb_slice["mass"]>hbb_fit_mass_range[0]) & (jets_Hbb_slice["mass"]<hbb_fit_mass_range[1])]["mass"], method="custom_quantile_weights", weights=jets_Hbb_slice[(jets_Hbb_slice["mass"]>hbb_fit_mass_range[0]) & (jets_Hbb_slice["mass"]<hbb_fit_mass_range[1])]["mcEventWeight"])
            Higgs_peak_median_pred, Higgs_peak_sigma_pred = get_mean_and_width(jets_Hbb_slice[(jets_Hbb_slice["p_truthMass"]>hbb_fit_mass_range[0]) & (jets_Hbb_slice["p_truthMass"]<hbb_fit_mass_range[1])]["p_truthMass"], method="custom_quantile_weights", weights=jets_Hbb_slice[(jets_Hbb_slice["p_truthMass"]>hbb_fit_mass_range[0]) & (jets_Hbb_slice["p_truthMass"]<hbb_fit_mass_range[1])]["mcEventWeight"])
            Higgs_resolution_improvement = (Higgs_peak_sigma_reco - Higgs_peak_sigma_pred)/Higgs_peak_sigma_reco
            Higgs_improvements.append(Higgs_resolution_improvement*100)
            Higgs_reco_width.append(Higgs_peak_sigma_reco*Higgs_peak_median_reco)
            Higgs_pred_width.append(Higgs_peak_sigma_pred*Higgs_peak_median_pred)
            print(f"WP: {WP_cut:.2f}, reco: {Higgs_peak_median_reco:.2f} +/- {Higgs_peak_sigma_reco*Higgs_peak_median_reco:.2f} GeV, " \
                  f"pred: {Higgs_peak_median_pred:.2f} +/- {Higgs_peak_sigma_pred*Higgs_peak_median_pred:.2f} GeV, " \
                  f"improvement: {100*Higgs_resolution_improvement:.2f}%")

        plt.figure()
        hep.atlas.label(data=False, label="Internal")
        plt.plot(list(postTag_WP_cuts.keys()), Higgs_improvements, 'o-', label="Improvement in Higgs mass resolution")
        plt.legend()
        plt.xlim(0.3, 0.9)
        plt.xlabel(r"H$\rightarrow b\bar{b}$ Eff. WP")
        plt.ylabel("Resolution improvement (%)")
        plt.savefig(plot_folder+"WPs/Hbb_eff_improv.png")
                
        plt.figure()
        hep.atlas.label(data=False, label="Internal")
        plt.plot(list(postTag_WP_cuts.keys()), Higgs_reco_width, 'o-', label="Nominal Calibration")
        plt.plot(list(postTag_WP_cuts.keys()), Higgs_pred_width, 'o-', label="bJR10v00")
        plt.legend()
        plt.xlim(0.3, 0.9)
        plt.xlabel(r"H$\rightarrow b\bar{b}$ Eff. WP")
        plt.ylabel("Higgs mass peak width [GeV]")
        plt.savefig(plot_folder+"WPs/Hbb_eff_widths.png")

        exit()


    ### READING DATA ###
    # Inclusive Test Data first
    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Creating inclusive test set dataframe")
    jets_flatmassHbb = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_hbb.h5", max_jets=max_jets)
    jets_flatmassHcc = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_hcc.h5", max_jets=max_jets)
    jets_QCD = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_qcd.h5", max_jets=max_jets)
    jets_test = pd.concat([jets_flatmassHbb, jets_flatmassHcc, jets_QCD], ignore_index=True)
    jets_test = standardise_jet_regression_labels(jets_test, model_name=model_name_short)
    jets_test = calculate_discriminant_hbb(jets_test, postTag_modelName)
    jets_test = process_jets_data(jets_test, print_stats=False, mask=jets_test["p_truthMass"]>40e3)
    if postTag:
        jets_test = jets_test[jets_test[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]]
    if overall_pt_cut is not None:
        jets_test = jets_test[(jets_test["p_truthPt"]>overall_pt_cut[0]) & (jets_test["p_truthPt"]<overall_pt_cut[1])]
    if overall_mass_cut is not None:
        jets_test = jets_test[(jets_test["p_truthMass"]>overall_mass_cut[0]) & (jets_test["p_truthMass"]<overall_mass_cut[1])]
    print(f"inclusive test set has {len(jets_test):,} jets")

    # SM and bb QCD now
    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Creating QCD dataframes")
    jets_QCD_SM = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_qcdSM.h5", max_jets=max_jets)
    jets_QCD_SM = standardise_jet_regression_labels(jets_QCD_SM, model_name=model_name_short)
    jets_QCD_SM = calculate_discriminant_hbb(jets_QCD_SM, postTag_modelName)
    jets_QCD_SM = process_jets_data(jets_QCD_SM, print_stats=False, mask=jets_QCD_SM["p_truthMass"]>40e3)
    if postTag:
        jets_QCD_SM = jets_QCD_SM[jets_QCD_SM[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]]
    if overall_pt_cut is not None:
        jets_QCD_SM = jets_QCD_SM[(jets_QCD_SM["p_truthPt"]>overall_pt_cut[0]) & (jets_QCD_SM["p_truthPt"]<overall_pt_cut[1])]
    if overall_mass_cut is not None:
        jets_QCD_SM = jets_QCD_SM[(jets_QCD_SM["p_truthMass"]>overall_mass_cut[0]) & (jets_QCD_SM["p_truthMass"]<overall_mass_cut[1])]
    print(f"QCD (SM) set has {len(jets_QCD_SM):,} jets")

    jets_QCD_2bFilter = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_qcd2bFilter.h5", max_jets=max_jets)
    jets_QCD_2bFilter = standardise_jet_regression_labels(jets_QCD_2bFilter, model_name=model_name_short)
    jets_QCD_2bFilter = calculate_discriminant_hbb(jets_QCD_2bFilter, postTag_modelName)
    jets_QCD_2bFilter = process_jets_data(jets_QCD_2bFilter, print_stats=False, mask=jets_QCD_2bFilter["p_truthMass"]>40e3)
    if postTag:
        jets_QCD_2bFilter = jets_QCD_2bFilter[jets_QCD_2bFilter[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]]
    if overall_pt_cut is not None:
        jets_QCD_2bFilter = jets_QCD_2bFilter[(jets_QCD_2bFilter["p_truthPt"]>overall_pt_cut[0]) & (jets_QCD_2bFilter["p_truthPt"]<overall_pt_cut[1])]
    if overall_mass_cut is not None:
        jets_QCD_2bFilter = jets_QCD_2bFilter[(jets_QCD_2bFilter["p_truthMass"]>overall_mass_cut[0]) & (jets_QCD_2bFilter["p_truthMass"]<overall_mass_cut[1])]
    print(f"QCD(bb) set has {len(jets_QCD_2bFilter):,} jets")

    # Top
    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Creating Top test set dataframe")
    jets_Top = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_top.h5", max_jets=max_jets)
    jets_Top = standardise_jet_regression_labels(jets_Top, model_name=model_name_short)
    jets_Top = calculate_discriminant_hbb(jets_Top, postTag_modelName)
    jets_Top = process_jets_data(jets_Top, print_stats=False, mask=jets_Top["p_truthMass"]>40e3)
    if postTag:
        jets_Top = jets_Top[jets_Top[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]]
    if filter_truth:
        jets_Top = jets_Top[jets_Top["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Top"])]
    if overall_pt_cut is not None:
        jets_Top = jets_Top[(jets_Top["p_truthPt"]>overall_pt_cut[0]) & (jets_Top["p_truthPt"]<overall_pt_cut[1])]
    if overall_mass_cut is not None:
        jets_Top = jets_Top[(jets_Top["p_truthMass"]>overall_mass_cut[0]) & (jets_Top["p_truthMass"]<overall_mass_cut[1])]
    print(f"Top test set has {len(jets_Top):,} jets")

    # Higgs
    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Creating Higgs test set dataframe")
    filename_ggH = "ggH125"
    filename_ZH = "ZH125J"
    jets_ggH = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_{filename_ggH}_output_test.h5", max_jets=max_jets)
    jets_ZH = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_{filename_ZH}_output_test.h5", max_jets=max_jets)
    jets_Higgs = jets_ZH.copy() # pd.concat([jets_ggH, jets_ZH], ignore_index=True) # 
    jets_Higgs = standardise_jet_regression_labels(jets_Higgs, model_name=model_name_short)
    jets_Higgs = calculate_discriminant_hbb(jets_Higgs, postTag_modelName)
    jets_Higgs = process_jets_data(jets_Higgs, print_stats=False, mask=jets_Higgs["p_truthMass"]>40e3)
    if postTag:
        jets_Higgs = jets_Higgs[jets_Higgs[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]]
    if filter_truth:
        jets_Higgs = jets_Higgs[jets_Higgs["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Higgs_inc"])]
    if overall_pt_cut is not None:
        jets_Higgs = jets_Higgs[(jets_Higgs["p_truthPt"]>overall_pt_cut[0]) & (jets_Higgs["p_truthPt"]<overall_pt_cut[1])]
    if overall_mass_cut is not None:
        jets_Higgs = jets_Higgs[(jets_Higgs["p_truthMass"]>overall_mass_cut[0]) & (jets_Higgs["p_truthMass"]<overall_mass_cut[1])]
    print(f"Higgs test set has {len(jets_Higgs):,} jets")

    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Creating Zbb set dataframe")
    filename_Zbb = "Zbb"
    jets_Zbb = read_jets_from_test_file(f"{rcif_logs_dir}{model_name}__test_{filename_Zbb}_output_test.h5", max_jets=max_jets)
    jets_Zbb = standardise_jet_regression_labels(jets_Zbb, model_name=model_name_short)
    jets_Zbb = calculate_discriminant_hbb(jets_Zbb, postTag_modelName)
    jets_Zbb = process_jets_data(jets_Zbb, print_stats=False, mask=jets_Zbb["p_truthMass"]>40e3)
    if postTag:
        jets_Zbb = jets_Zbb[jets_Zbb[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]]
    if filter_truth:
        jets_Zbb = jets_Zbb[jets_Zbb["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Zbb"])]
    if overall_pt_cut is not None:
        jets_Zbb = jets_Zbb[(jets_Zbb["p_truthPt"]>overall_pt_cut[0]) & (jets_Zbb["p_truthPt"]<overall_pt_cut[1])]
    if overall_mass_cut is not None:
        jets_Zbb = jets_Zbb[(jets_Zbb["p_truthMass"]>overall_mass_cut[0]) & (jets_Zbb["p_truthMass"]<overall_mass_cut[1])]
    print(f"Zbb test set has {len(jets_Zbb):,} jets")

    '''
    ### PLOTTING ###
    # On test dataset
    # Response
    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Plotting mass response plot")
    # if response_stats.txt exists, clear it
    if os.path.exists(plot_folder+"on_test_set/response_stats.txt"):
        with open(plot_folder+"on_test_set/response_stats.txt", "w") as f:
            f.write("")
    plot_response_overall(jets_test, "mass",
                          #bins = np.arange(0.1, 1.91, 0.02), logy = True,
                          bins = np.arange(0.7, 1.31, 0.01), logy = False,
                          save_stats=True,
                          #weights=jets_test["mcEventWeight"],
                          manual_range_text=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV"+"\n"+r"$40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
                          plot_filename=plot_folder+"on_test_set/mass_response.png")
    print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Plotting pT response plot")
    plot_response_overall(jets_test, "pt",
                          #bins = np.arange(0.2, 1.81, 0.02), logy = True,
                          bins = np.arange(0.8, 1.21, 0.01), logy = False,
                          save_stats=True,
                          #weights=jets_test["mcEventWeight"],
                          manual_range_text=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV"+"\n"+r"$40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
                          plot_filename=plot_folder+"on_test_set/pt_response.png")

    ### Response & Bias profile plots
    pt_bins =   [250, 300, 350, 400, 450, 500, 550, 600, 700, 800, 900, 1000, 1100, 1200, 1300] #[250, 300, 400, 500, 600, 700, 800, 900, 1100, 1300]
    #mass_bins = [40,  70,  80,  90,  100, 110, 120, 130, 140, 160, 180,  250,  300]

    pt_reco_medians, pt_reco_sigmas = [], []
    pt_pred_medians, pt_pred_sigmas = [], []
    mass_reco_medians, mass_reco_sigmas = [], []
    mass_pred_medians, mass_pred_sigmas = [], []

    pt_reco_medians_unc, pt_reco_sigmas_unc = [], []
    pt_pred_medians_unc, pt_pred_sigmas_unc = [], []
    mass_reco_medians_unc, mass_reco_sigmas_unc = [], []
    mass_pred_medians_unc, mass_pred_sigmas_unc = [], []

    for i in range(len(pt_bins)-1):
        subplot_mask = \
            (jets_test["R10TruthLabel_R22v1_TruthGroomedJetPt"] >= pt_bins[i]) & \
            (jets_test["R10TruthLabel_R22v1_TruthGroomedJetPt"] < pt_bins[i+1])
        #pt
        test_pt_reco  = jets_test[subplot_mask]["pt"]
        test_pt_truth = jets_test[subplot_mask]["R10TruthLabel_R22v1_TruthGroomedJetPt"]
        test_pt_pred  = jets_test[subplot_mask]["p_truthPt"]
        
        pt_reco_response = test_pt_reco / test_pt_truth
        pt_pred_response = test_pt_pred / test_pt_truth
        reco_median, reco_sigma = get_mean_and_width(pt_reco_response, method="quantile_relative")
        pred_median, pred_sigma = get_mean_and_width(pt_pred_response, method="quantile_relative")
        pt_reco_sigmas.append(reco_sigma)
        pt_pred_sigmas.append(pred_sigma)
        pt_reco_medians.append(reco_median)
        pt_pred_medians.append(pred_median)
        
        pt_reco_median_unc, pt_reco_sigma_unc = bootstrap_uncertainties(pt_reco_response, get_mean_and_width, n_subsamples=100)#, weights=jets_test[subplot_mask]["mcEventWeight"])
        pt_pred_median_unc, pt_pred_sigma_unc = bootstrap_uncertainties(pt_pred_response, get_mean_and_width, n_subsamples=100)#, weights=jets_test[subplot_mask]["mcEventWeight"])
        pt_reco_medians_unc.append(pt_reco_median_unc)
        pt_reco_sigmas_unc.append(pt_reco_sigma_unc)
        pt_pred_medians_unc.append(pt_pred_median_unc)
        pt_pred_sigmas_unc.append(pt_pred_sigma_unc)
        #mass
        test_mass_reco  = jets_test[subplot_mask]["mass"]
        test_mass_truth = jets_test[subplot_mask]["R10TruthLabel_R22v1_TruthGroomedJetMass"]
        test_mass_pred  = jets_test[subplot_mask]["p_truthMass"]
        
        mass_reco_response = test_mass_reco / test_mass_truth
        mass_pred_response = test_mass_pred / test_mass_truth
        reco_median, reco_sigma = get_mean_and_width(mass_reco_response, method="quantile_relative")
        pred_median, pred_sigma = get_mean_and_width(mass_pred_response, method="quantile_relative")
        mass_reco_sigmas.append(reco_sigma)
        mass_pred_sigmas.append(pred_sigma)
        mass_reco_medians.append(reco_median)
        mass_pred_medians.append(pred_median)
        
        mass_reco_median_unc, mass_reco_sigma_unc = bootstrap_uncertainties(mass_reco_response, get_mean_and_width, n_subsamples=100)#, weights=jets_test[subplot_mask]["mcEventWeight"])
        mass_pred_median_unc, mass_pred_sigma_unc = bootstrap_uncertainties(mass_pred_response, get_mean_and_width, n_subsamples=100)#, weights=jets_test[subplot_mask]["mcEventWeight"])
        mass_reco_medians_unc.append(mass_reco_median_unc)
        mass_reco_sigmas_unc.append(mass_reco_sigma_unc)
        mass_pred_medians_unc.append(mass_pred_median_unc)
        mass_pred_sigmas_unc.append(mass_pred_sigma_unc)
    
    
    pt_bin_centres = (np.array(pt_bins[:-1]) + np.array(pt_bins[1:]))/2
    pt_bin_widths = np.array(pt_bins[1:]) - np.array(pt_bins[:-1])

    pt_response_median_reco = VarVsVar(pt_bin_centres, pt_reco_medians, pt_reco_medians_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label="Nominal Calibration")
    pt_response_median_pred = VarVsVar(pt_bin_centres, pt_pred_medians, pt_pred_medians_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label=r"Large-$R$ Regression")
    pt_response_sigma_reco  = VarVsVar(pt_bin_centres, pt_reco_sigmas, pt_reco_sigmas_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label="Nominal Calibration")
    pt_response_sigma_pred  = VarVsVar(pt_bin_centres, pt_pred_sigmas, pt_pred_sigmas_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label=r"Large-$R$ Regression")

    mass_response_median_reco = VarVsVar(pt_bin_centres, mass_reco_medians, mass_reco_medians_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label="Nominal Calibration")
    mass_response_median_pred = VarVsVar(pt_bin_centres, mass_pred_medians, mass_pred_medians_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label=r"Large-$R$ Regression")
    mass_response_sigma_reco = VarVsVar(pt_bin_centres, mass_reco_sigmas, mass_reco_sigmas_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label="Nominal Calibration")
    mass_response_sigma_pred = VarVsVar(pt_bin_centres, mass_pred_sigmas, mass_pred_sigmas_unc, x_var_widths=pt_bin_widths, plot_y_std=False, label=r"Large-$R$ Regression")

    pt_response_median_reco.linestyle = "dashed"
    pt_response_sigma_reco.linestyle = "dashed"
    mass_response_median_reco.linestyle = "dashed"
    mass_response_sigma_reco.linestyle = "dashed"

    #pt
    plot_varVsVar = VarVsVarPlot(
        ylabel=r"Median Large-$R$ Jet $p_{\rm T}$ Response",
        xlabel=r"$p_{\rm T}^{\rm Truth}$ [GeV]",
        #ylabel_ratio=["RSD"],
        atlas_first_tag="Simulation Internal",
        atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
        #atlas_tag_outside=True,
        logy=False,
        figsize=(6, 5),
        n_ratio_panels=1,
        #ratio_method = "root_square_diff",
    )
    plot_varVsVar.add(pt_response_median_reco, reference=True)
    plot_varVsVar.add(pt_response_median_pred)
    plot_varVsVar.axis_top.axhline(1, c="k", ls=":", alpha=0.5)
    plot_varVsVar.draw()
    plot_varVsVar.savefig(plot_folder+"on_test_set/pt_response_median.png", transparent=False)

    plot_varVsVar = VarVsVarPlot(
        ylabel=r"Relative Large-$R$ Jet $p_{\rm T}$ Resolution",
        xlabel=r"$p_{\rm T}^{\rm Truth}$ [GeV]",
        ylabel_ratio=["RSD"],
        atlas_first_tag="Simulation Internal",
        atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
        #atlas_tag_outside=True,
        logy=False,
        figsize=(6, 5),
        n_ratio_panels=1,
        ratio_method = "root_square_diff",
    )
    plot_varVsVar.add(pt_response_sigma_reco, reference=True)
    plot_varVsVar.add(pt_response_sigma_pred)
    plot_varVsVar.draw()
    plot_varVsVar.savefig(plot_folder+"on_test_set/pt_response_resolution.png", transparent=False)
    
    #mass
    plot_varVsVar = VarVsVarPlot(
        ylabel=r"Median Large-$R$ Jet $m$ Response",
        xlabel=r"$p_{\rm T}^{\rm Truth}$ [GeV]",
        #ylabel_ratio=["RSD"],
        atlas_first_tag="Simulation Internal",
        atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
        #atlas_tag_outside=True,
        logy=False,
        figsize=(6, 5),
        n_ratio_panels=1,
        #ratio_method = "root_square_diff",
    )
    plot_varVsVar.add(mass_response_median_reco, reference=True)
    plot_varVsVar.add(mass_response_median_pred)
    plot_varVsVar.axis_top.axhline(1, c="k", ls=":", alpha=0.5)
    plot_varVsVar.draw()
    plot_varVsVar.savefig(plot_folder+"on_test_set/mass_response_median.png", transparent=False)

    plot_varVsVar = VarVsVarPlot(
        ylabel=r"Relative Large-$R$ Jet $m$ Resolution",
        xlabel=r"$p_{\rm T}^{\rm Truth}$ [GeV]",
        ylabel_ratio=["RSD"],
        atlas_first_tag="Simulation Internal",
        atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
        #atlas_tag_outside=True,
        logy=False,
        figsize=(6, 5),
        n_ratio_panels=1,
        ratio_method = "root_square_diff",
    )
    plot_varVsVar.add(mass_response_sigma_reco, reference=True)
    plot_varVsVar.add(mass_response_sigma_pred)
    plot_varVsVar.draw()
    plot_varVsVar.savefig(plot_folder+"on_test_set/mass_response_resolution.png", transparent=False)

    # mass response vs truth mass
    mass_bins = [40,  70,  80,  90,  100, 110, 120, 130, 140, 160, 180,  200, 250, 300]
    mass_reco_medians_vsMass, mass_reco_sigmas_vsMass = [], []
    mass_pred_medians_vsMass, mass_pred_sigmas_vsMass = [], []
    mass_reco_medians_unc_vsMass, mass_reco_sigmas_unc_vsMass = [], []
    mass_pred_medians_unc_vsMass, mass_pred_sigmas_unc_vsMass = [], []
    for i in range(len(mass_bins)-1):
        subplot_mask = \
            (jets_test["R10TruthLabel_R22v1_TruthGroomedJetMass"] >= mass_bins[i]) & \
            (jets_test["R10TruthLabel_R22v1_TruthGroomedJetMass"] < mass_bins[i+1])
        #mass
        test_mass_reco  = jets_test[subplot_mask]["mass"]
        test_mass_truth = jets_test[subplot_mask]["R10TruthLabel_R22v1_TruthGroomedJetMass"]
        test_mass_pred  = jets_test[subplot_mask]["p_truthMass"]
        mass_reco_response = test_mass_reco / test_mass_truth
        mass_pred_response = test_mass_pred / test_mass_truth
        reco_median, reco_sigma = get_mean_and_width(mass_reco_response, method="quantile_relative")
        pred_median, pred_sigma = get_mean_and_width(mass_pred_response, method="quantile_relative")
        mass_reco_sigmas_vsMass.append(reco_sigma)
        mass_pred_sigmas_vsMass.append(pred_sigma)
        mass_reco_medians_vsMass.append(reco_median)
        mass_pred_medians_vsMass.append(pred_median)
        mass_reco_median_unc_vsMass, mass_reco_sigma_unc_vsMass = bootstrap_uncertainties(mass_reco_response, get_mean_and_width, n_subsamples=100)#, weights=jets_test[subplot_mask]["mcEventWeight"])
        mass_pred_median_unc_vsMass, mass_pred_sigma_unc_vsMass = bootstrap_uncertainties(mass_pred_response, get_mean_and_width, n_subsamples=100)#, weights=jets_test[subplot_mask]["mcEventWeight"])
        mass_reco_medians_unc_vsMass.append(mass_reco_median_unc_vsMass)
        mass_reco_sigmas_unc_vsMass.append(mass_reco_sigma_unc_vsMass)
        mass_pred_medians_unc_vsMass.append(mass_pred_median_unc_vsMass)
        mass_pred_sigmas_unc_vsMass.append(mass_pred_sigma_unc_vsMass)


    from puma import VarVsVar, VarVsVarPlot
    mass_bin_centres = (np.array(mass_bins[:-1]) + np.array(mass_bins[1:]))/2
    mass_bin_widths = np.array(mass_bins[1:]) - np.array(mass_bins[:-1])

    mass_response_median_reco_vsMass = VarVsVar(mass_bin_centres, mass_reco_medians_vsMass, mass_reco_medians_unc_vsMass, x_var_widths=mass_bin_widths, plot_y_std=False, label="Nominal Calibration")
    mass_response_median_pred_vsMass = VarVsVar(mass_bin_centres, mass_pred_medians_vsMass, mass_pred_medians_unc_vsMass, x_var_widths=mass_bin_widths, plot_y_std=False, label=r"Large-$R$ Regression")
    mass_response_sigma_reco_vsMass  = VarVsVar(mass_bin_centres, mass_reco_sigmas_vsMass, mass_reco_sigmas_unc_vsMass, x_var_widths=mass_bin_widths, plot_y_std=False, label="Nominal Calibration")
    mass_response_sigma_pred_vsMass  = VarVsVar(mass_bin_centres, mass_pred_sigmas_vsMass, mass_pred_sigmas_unc_vsMass, x_var_widths=mass_bin_widths, plot_y_std=False, label=r"Large-$R$ Regression")

    mass_response_median_reco_vsMass.linestyle = "dashed"
    mass_response_sigma_reco_vsMass.linestyle = "dashed"
    plot_varVsVar = VarVsVarPlot(
        ylabel=r"Median Large-$R$ Jet $m$ Response",
        xlabel=r"$m_{\rm J}^{\rm Truth}$ [GeV]",
        atlas_first_tag="Simulation Internal",
        atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
        #atlas_tag_outside=True,
        logy=False,
        figsize=(6, 5),
        n_ratio_panels=1,
        #ratio_method = "root_square_diff",
    )
    plot_varVsVar.add(mass_response_median_reco_vsMass, reference=True)
    plot_varVsVar.add(mass_response_median_pred_vsMass)
    plot_varVsVar.axis_top.axhline(1, c="k", ls=":", alpha=0.5)
    plot_varVsVar.draw()
    plot_varVsVar.savefig(plot_folder+"on_test_set/mass_response_median_vsMass.png", transparent=False)

    plot_varVsVar = VarVsVarPlot(
        ylabel=r"Relative Large-$R$ Jet $m$ Resolution",
        xlabel=r"$m_{\rm J}^{\rm Truth}$ [GeV]",
        ylabel_ratio=["RSD"],
        atlas_first_tag="Simulation Internal",
        atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Mixed Jet Sample"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$250 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
        #atlas_tag_outside=True,
        logy=False,
        figsize=(6, 5),
        n_ratio_panels=1,
        ratio_method = "root_square_diff",
    )
    plot_varVsVar.add(mass_response_sigma_reco_vsMass, reference=True)
    plot_varVsVar.add(mass_response_sigma_pred_vsMass)
    plot_varVsVar.draw()
    plot_varVsVar.savefig(plot_folder+"on_test_set/mass_response_resolution_vsMass.png", transparent=False)

    plot_median_sigma_profile(
        jets_test,
        "D_GN2Xv01_hbb",
        "mass",
        10,
        r"$D^{\rm GN2Xv01}$",
        plot_folder+f"on_test_set/"
    )

    plot_median_sigma_profile(
        jets_test,
        "D_GN2Xv01_hbb",
        "pt",
        10,
        r"$D^{\rm GN2Xv01}$",
        plot_folder+f"on_test_set/"
    )

    '''

    # Binned plots
    plot_response_binned(
        jets_test,
        "mass",
        subplot_bin_variable = "mass",
        subplot_bins = [40, 60, 80, 100, 120, 130, 150, 200, 250, 300],
        logy=False,
        bins = np.arange(0.6, 1.41, 0.01),
        plot_filename = plot_folder+f"on_test_set/mass_response_binnedMass.png",
    )

    plot_response_binned(
        jets_test,
        "pt",
        subplot_bin_variable = "pt",
        subplot_bins = [250, 300, 400, 500, 600, 700, 800, 900, 1000, 1300],
        logy=False,
        bins = np.arange(0.8, 1.21, 0.01),
        plot_filename = plot_folder+f"on_test_set/pt_response_binnedPt.png",
    )

    plot_response_binned(
        jets_test,
        "R10TruthLabel_R22v1_TruthGroomedJetMass",
        subplot_bin_variable = "R10TruthLabel_R22v1_TruthGroomedJetMass",
        subplot_bins = [60, 80, 100, 120, 130, 150, 200, 250],
        edge_bins=True,
        logy=False,
        bins = np.arange(0, 2.51, 0.01),
        plot_filename = plot_folder+f"on_test_set/mass_response_binnedTruthMass.png",
    )

    plot_response_binned(
        jets_test,
        "R10TruthLabel_R22v1_TruthGroomedJetPt",
        subplot_bin_variable = "R10TruthLabel_R22v1_TruthGroomedJetPt",
        subplot_bins = [300, 400, 500, 600, 700, 800, 900, 1000],
        edge_bins=True,
        logy=False,
        bins = np.arange(0, 2.51, 0.01),
        plot_filename = plot_folder+f"on_test_set/pt_response_binnedTruthPt.png",
    )

    exit()


    ####################################
    # EVERYTHING AFTER THIS LINE WILL HAVE A NEW PT CUT

    new_pt_cuts = (400, 1300)
    jets_Higgs = jets_Higgs[(jets_Higgs["p_truthPt"]>new_pt_cuts[0]) & (jets_Higgs["p_truthPt"]<new_pt_cuts[1])].copy()
    jets_Zbb = jets_Zbb[(jets_Zbb["p_truthPt"]>new_pt_cuts[0]) & (jets_Zbb["p_truthPt"]<new_pt_cuts[1])].copy()
    jets_Top = jets_Top[(jets_Top["p_truthPt"]>new_pt_cuts[0]) & (jets_Top["p_truthPt"]<new_pt_cuts[1])].copy()
    jets_QCD_SM = jets_QCD_SM[(jets_QCD_SM["p_truthPt"]>new_pt_cuts[0]) & (jets_QCD_SM["p_truthPt"]<new_pt_cuts[1])].copy()
    jets_QCD_2bFilter = jets_QCD_2bFilter[(jets_QCD_2bFilter["p_truthPt"]>new_pt_cuts[0]) & (jets_QCD_2bFilter["p_truthPt"]<new_pt_cuts[1])].copy()

    # testing for all jets, b-filtered and post-tagged
    for eval_type in ["pubNote", "all", "bFiltered", "postTag"]:
        print("Evaluating", eval_type)
        if eval_type == "all":
            jets_Higgs_plot = jets_Higgs[jets_Higgs["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Higgs_inc"])].copy()
            jets_Zbb_plot = jets_Zbb.copy()
            jets_Top_plot = jets_Top.copy()
            jets_QCD_plot = jets_QCD_SM.copy()
        elif eval_type == "bFiltered":
            jets_Higgs_plot = jets_Higgs[jets_Higgs["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Hbb"])].copy()
            jets_Zbb_plot = jets_Zbb[jets_Zbb["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Zbb"])].copy()
            jets_Top_plot = jets_Top[jets_Top["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Top"])].copy()
            jets_QCD_plot = jets_QCD_2bFilter.copy()
        elif eval_type == "postTag":
            jets_Higgs_plot = jets_Higgs[jets_Higgs[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]].copy()
            jets_Zbb_plot = jets_Zbb[jets_Zbb[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]].copy()
            jets_Top_plot = jets_Top[jets_Top[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]].copy()
            jets_QCD_plot = jets_QCD_SM[jets_QCD_SM[f"D_{postTag_modelName}_{postTag_target}"]>postTag_WP_cuts[postTag_WP_main]].copy()

            # Higgs needs to no include Z
            jets_Higgs_plot = jets_Higgs_plot[jets_Higgs_plot["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Higgs_inc"])]
        elif eval_type == "pubNote":
            jets_Higgs_plot = jets_Higgs[jets_Higgs["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Hbb"])].copy()
            jets_Zbb_plot = jets_Zbb[jets_Zbb["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Zbb"])].copy()
            jets_Top_plot = jets_Top[jets_Top["R10TruthLabel_R22v1"].isin(TruthLabel_selections["Top"])].copy()
            jets_QCD_plot = jets_QCD_SM.copy()

        print("After new cuts")
        print(f"Higgs set has {len(jets_Higgs_plot):,} jets")
        print(f"Zbb set has {len(jets_Zbb_plot):,} jets")
        print(f"Top set has {len(jets_Top_plot):,} jets")
        print(f"QCD set has {len(jets_QCD_plot):,} jets")

        # Mass Dist Plot
        print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Plotting mass distributions")

        # Legend text and associations with colour/linestyle 
        linestyle_labels = {
            "Truth" : "dashed",
            "Nominal Calibration" : "dotted",
            r"Large-$R$ Regression" : "solid"
        }

        sample_colours = {
            "QCD" : "#CCBB44",
            r"Z$\rightarrow b\bar{b}$" : "#228833",
            r"H$\rightarrow b\bar{b}$" : "#AA3377",
            r"$t\rightarrow qq^{\prime}b$" : "#4477AA",
        }

        mass_dist_Higgs_reco  = Histogram(jets_Higgs_plot["mass"], weights=jets_Higgs_plot["mcEventWeight"])#, label=r"H$\rightarrow b\bar{b}$ Nominal Calibration")
        mass_dist_Higgs_reco.linestyle = linestyle_labels["Nominal Calibration"] 
        mass_dist_Higgs_reco.colour = sample_colours[r"H$\rightarrow b\bar{b}$"]
        mass_dist_Higgs_truth = Histogram(jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_Higgs_plot["mcEventWeight"])#, label=r"H$\rightarrow b\bar{b}$ Truth")
        mass_dist_Higgs_truth.linestyle = linestyle_labels["Truth"] 
        mass_dist_Higgs_truth.colour = sample_colours[r"H$\rightarrow b\bar{b}$"]
        mass_dist_Higgs_pred  = Histogram(jets_Higgs_plot["p_truthMass"], weights=jets_Higgs_plot["mcEventWeight"])#, label=r"H$\rightarrow b\bar{b}$ Large-$R$ Regression")
        mass_dist_Higgs_pred.linestyle = linestyle_labels[r"Large-$R$ Regression"]
        mass_dist_Higgs_pred.colour = sample_colours[r"H$\rightarrow b\bar{b}$"]

        mass_dist_Zbb_reco  = Histogram(jets_Zbb_plot["mass"], weights=jets_Zbb_plot["mcEventWeight"])#, label=r"Z$\rightarrow b\bar{b}$ Nominal Calibration")
        mass_dist_Zbb_reco.linestyle = linestyle_labels["Nominal Calibration"]
        mass_dist_Zbb_reco.colour = sample_colours[r"Z$\rightarrow b\bar{b}$"]
        mass_dist_Zbb_truth = Histogram(jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_Zbb_plot["mcEventWeight"])#, label=r"Z$\rightarrow b\bar{b}$ Truth")
        mass_dist_Zbb_truth.linestyle = linestyle_labels["Truth"]
        mass_dist_Zbb_truth.colour = sample_colours[r"Z$\rightarrow b\bar{b}$"]
        mass_dist_Zbb_pred  = Histogram(jets_Zbb_plot["p_truthMass"], weights=jets_Zbb_plot["mcEventWeight"])#, label=r"Z$\rightarrow b\bar{b}$ Large-$R$ Regression")
        mass_dist_Zbb_pred.linestyle = linestyle_labels[r"Large-$R$ Regression"]
        mass_dist_Zbb_pred.colour = sample_colours[r"Z$\rightarrow b\bar{b}$"]

        mass_dist_Top_reco  = Histogram(jets_Top_plot["mass"], weights=jets_Top_plot["mcEventWeight"])#, label="Top Nominal Calibration")
        mass_dist_Top_reco.linestyle = linestyle_labels["Nominal Calibration"]
        mass_dist_Top_reco.colour = sample_colours[r"$t\rightarrow qq^{\prime}b$"]
        mass_dist_Top_truth = Histogram(jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_Top_plot["mcEventWeight"])#, label="Top Truth")
        mass_dist_Top_truth.linestyle = linestyle_labels["Truth"]
        mass_dist_Top_truth.colour = sample_colours[r"$t\rightarrow qq^{\prime}b$"]
        mass_dist_Top_pred  = Histogram(jets_Top_plot["p_truthMass"], weights=jets_Top_plot["mcEventWeight"])#, label=r"Top Large-$R$ Regression")
        mass_dist_Top_pred.linestyle = linestyle_labels[r"Large-$R$ Regression"]
        mass_dist_Top_pred.colour = sample_colours[r"$t\rightarrow qq^{\prime}b$"]

        mass_dist_QCD_reco  = Histogram(jets_QCD_plot["mass"], weights=jets_QCD_plot["mcEventWeight"])#, label="QCD Nominal Calibration")
        mass_dist_QCD_reco.linestyle = linestyle_labels["Nominal Calibration"]
        mass_dist_QCD_reco.colour = sample_colours["QCD"]
        mass_dist_QCD_truth = Histogram(jets_QCD_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_QCD_plot["mcEventWeight"])#, label="QCD Truth")#
        mass_dist_QCD_truth.linestyle = linestyle_labels["Truth"]
        mass_dist_QCD_truth.colour = sample_colours["QCD"]
        mass_dist_QCD_pred  = Histogram(jets_QCD_plot["p_truthMass"], weights=jets_QCD_plot["mcEventWeight"])#, label=r"QCD Large-$R$ Regression")
        mass_dist_QCD_pred.linestyle = linestyle_labels[r"Large-$R$ Regression"]
        mass_dist_QCD_pred.colour = sample_colours["QCD"]

        bins = np.arange(50, 230.1, 2)
        xlabel_map = {"mass":"Mass", "pt":r"p$_{\rm T}$"}

        # Building legends for the plot
        line_list_levels = [
            mpl.lines.Line2D(
                [],
                [],
                color="k",
                label=label,
                linestyle=linestyle,
                linewidth=1.6,
            )
            for label, linestyle in linestyle_labels.items()
        ]
        line_list_samples = [
            mpl.lines.Line2D(
                [],
                [],
                color=colour,
                label=label,
                linestyle="solid",
                linewidth=1.6,
            )
            for label, colour in sample_colours.items()
        ]

        plot_histo = HistogramPlot(
            ylabel="a.u.",
            xlabel=r"$m_{J}$ [GeV]",
            bins=bins,  
            ymin=0.0,
            norm=True,
            atlas_first_tag="Simulation Internal",
            atlas_second_tag=r"$\sqrt{s} = 13$ TeV, anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop jets"+"\n"+r"$400 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
            figsize=(6, 5),
            #n_ratio_panels=0,
            underoverflow=False,
        )
        plot_histo.add(mass_dist_Higgs_truth)
        plot_histo.add(mass_dist_Higgs_reco)
        plot_histo.add(mass_dist_Higgs_pred)
        plot_histo.add(mass_dist_Zbb_truth)
        plot_histo.add(mass_dist_Zbb_reco)
        plot_histo.add(mass_dist_Zbb_pred)
        plot_histo.add(mass_dist_Top_truth)
        plot_histo.add(mass_dist_Top_reco)
        plot_histo.add(mass_dist_Top_pred)
        plot_histo.add(mass_dist_QCD_truth)
        plot_histo.add(mass_dist_QCD_reco)
        plot_histo.add(mass_dist_QCD_pred)
        legend_levels = plot_histo.axis_top.legend(
            handles=line_list_levels,
            labels=[handle.get_label() for handle in line_list_levels],
            loc="upper right",
            fontsize=10,
            frameon=False,
        )
        plot_histo.axis_top.add_artist(legend_levels) # Add the levels legend to plot
        legend_samples = plot_histo.axis_top.legend(
            handles=line_list_samples,
            labels=[handle.get_label() for handle in line_list_samples],
            loc="right",
            fontsize=10,
            frameon=False,
            bbox_to_anchor = (1.0, 0.73)
        )
        plot_histo.axis_top.add_artist(legend_samples) # Add the samples legend to plot
        plot_histo.draw()
        plot_histo.savefig(plot_folder+f"on_eval_set/{eval_type}/mass_dist.png", transparent=False)

        if eval_type == "pubNote":
            continue

        #####################################################################################################
        # best fit of data
        Higgs_plot_range = (100, 150)
        Higgs_initial_cuts_truth = [122, 128]
        Higgs_initial_cuts_reco = [110, 140]
        Higgs_initial_cuts_pred = [110, 140]
        Higgs_cuts_truth, Higgs_mu_truth, Higgs_sigma_truth = smart_fit_gaussian(jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], initial_cuts=Higgs_initial_cuts_truth, n_sigma=1.5, n_refits=2)
        Higgs_cuts_reco, Higgs_mu_reco, Higgs_sigma_reco = smart_fit_gaussian(jets_Higgs_plot["mass"], initial_cuts=Higgs_initial_cuts_reco, n_sigma=1.5, n_refits=2)
        Higgs_cuts_pred, Higgs_mu_pred, Higgs_sigma_pred = smart_fit_gaussian(jets_Higgs_plot["p_truthMass"], initial_cuts=Higgs_initial_cuts_pred, n_sigma=1.5, n_refits=2)

        ### Each Peak Separately with QCD
        print(f"{dt.now().strftime('%Y-%m-%d %H:%M:%S')}: Plotting mass for each peak")



        # Higgs
        higgs_mass_range = (100, 150)
        Higgs_mass_median_truth, Higgs_mass_sigma_truth = get_mean_and_width(jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], method="custom_quantile_weights", weights=jets_Higgs_plot["mcEventWeight"])
        Higgs_mass_median_reco, Higgs_mass_sigma_reco = get_mean_and_width(jets_Higgs_plot["mass"], method="custom_quantile_weights", weights=jets_Higgs_plot["mcEventWeight"])
        Higgs_mass_median_pred, Higgs_mass_sigma_pred = get_mean_and_width(jets_Higgs_plot["p_truthMass"], method="custom_quantile_weights", weights=jets_Higgs_plot["mcEventWeight"])
        Higgs_peak_median_truth, Higgs_peak_sigma_truth = get_mean_and_width(jets_Higgs_plot[(jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]>higgs_mass_range[0]) & (jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]<higgs_mass_range[1])]["R10TruthLabel_R22v1_TruthGroomedJetMass"], method="custom_quantile_weights", weights=jets_Higgs_plot[(jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]>higgs_mass_range[0]) & (jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]<higgs_mass_range[1])]["mcEventWeight"])
        Higgs_peak_median_reco, Higgs_peak_sigma_reco = get_mean_and_width(jets_Higgs_plot[(jets_Higgs_plot["mass"]>higgs_mass_range[0]) & (jets_Higgs_plot["mass"]<higgs_mass_range[1])]["mass"], method="custom_quantile_weights", weights=jets_Higgs_plot[(jets_Higgs_plot["mass"]>higgs_mass_range[0]) & (jets_Higgs_plot["mass"]<higgs_mass_range[1])]["mcEventWeight"])
        Higgs_peak_median_pred, Higgs_peak_sigma_pred = get_mean_and_width(jets_Higgs_plot[(jets_Higgs_plot["p_truthMass"]>higgs_mass_range[0]) & (jets_Higgs_plot["p_truthMass"]<higgs_mass_range[1])]["p_truthMass"], method="custom_quantile_weights", weights=jets_Higgs_plot[(jets_Higgs_plot["p_truthMass"]>higgs_mass_range[0]) & (jets_Higgs_plot["p_truthMass"]<higgs_mass_range[1])]["mcEventWeight"])

        mass_dist_Higgs_reco  = Histogram(jets_Higgs_plot["mass"], weights=jets_Higgs_plot["mcEventWeight"], label="Nominal Calibration")
        mass_dist_Higgs_truth = Histogram(jets_Higgs_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_Higgs_plot["mcEventWeight"], label="Truth")
        mass_dist_Higgs_pred  = Histogram(jets_Higgs_plot["p_truthMass"], weights=jets_Higgs_plot["mcEventWeight"], label=r"Large-$R$ Regression")

        #mass_dist_Higgs_truth_ungroomed = Histogram(jets_Higgs_plot["R10TruthLabel_R22v1_TruthJetMass"], weights=jets_Higgs_plot["mcEventWeight"], label="Truth (ungroomed)")


        Higgs_resolution_improvement = (Higgs_peak_sigma_reco - Higgs_peak_sigma_pred)/Higgs_peak_sigma_reco
        Higgs_resolution_improvement_truth = (Higgs_peak_sigma_reco - Higgs_peak_sigma_truth)/Higgs_peak_sigma_reco

        mass_dist_Higgs_truth.colour = "#4477AA"
        mass_dist_Higgs_reco.colour = "#AA3377"
        mass_dist_Higgs_pred.colour = "#228833"
        mass_dist_Higgs_reco.linestyle = "dotted"
        mass_dist_Higgs_truth.linestyle = "dashed"
        plot_histo = HistogramPlot(
            ylabel="a.u.",
            xlabel=r"$m_{\mathrm{J}}^{b\bar{b}}$ [GeV]",
            bins=np.arange(Higgs_plot_range[0], Higgs_plot_range[1]+0.1, 2),  
            norm=True,
            atlas_first_tag="Simulation Internal",
            atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Powheg"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop H$\rightarrow b\bar{b}$ jets"+"\n"+r"$400 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
            figsize=(6, 5),
            n_ratio_panels=0,
            underoverflow=False,
        )
        plot_histo.add(mass_dist_Higgs_reco)#, reference=True)
        plot_histo.add(mass_dist_Higgs_pred)
        plot_histo.add(mass_dist_Higgs_truth, reference=True)
        #plot_histo.add(mass_dist_Higgs_truth_ungroomed)
        plot_histo.fig.text(0.12, 0.75, r"$\mu$ [GeV]    $\sigma/\mu$ [%]    $\frac{\sigma_{Nom.}/\mu-\sigma/\mu}{\sigma_{Nom.}/\mu}$ [%]", fontsize=10)
        plot_histo.fig.text(0.12, 0.71, f"{Higgs_peak_median_reco:.1f}        {Higgs_peak_sigma_reco*100:.1f}             —", color="#AA3377", fontsize=10)
        plot_histo.fig.text(0.12, 0.67, f"{Higgs_peak_median_pred:.1f}        {Higgs_peak_sigma_pred*100:.1f}             {Higgs_resolution_improvement*100:.1f}", color="#228833", fontsize=10)
        plot_histo.fig.text(0.12, 0.63, f"{Higgs_peak_median_truth:.1f}        {Higgs_peak_sigma_truth*100:.1f}              {Higgs_resolution_improvement_truth*100:.1f}", color="#4477AA", fontsize=10)
        #plot_histo.axis_top.axvline(Higgs_mu_truth, ymax=0.7, c="#4477AA", ls=":", alpha=0.5)
        #plot_histo.axis_top.axvline(Higgs_mu_reco, ymax=0.37, c="#AA3377", ls=":", alpha=0.5)
        #plot_histo.axis_top.axvline(Higgs_mu_pred, ymax=0.47, c="#228833", ls=":", alpha=0.5)
        plot_histo.draw()
        plot_histo.savefig(plot_folder+f"on_eval_set/{eval_type}/mass_peak_Higgs.png", transparent=False)

        # Zbb
        # best fit of data
        Zbb_plot_range = (70, 115)
        Zbb_initial_cuts_truth = [89.5, 93.5]
        Zbb_initial_cuts_reco = [80, 104]
        Zbb_initial_cuts_pred = [80, 104]
        Zbb_cuts_truth, Zbb_mu_truth, Zbb_sigma_truth = smart_fit_gaussian(jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], initial_cuts=Zbb_initial_cuts_truth, n_sigma=2, n_refits=2)
        Zbb_cuts_reco, Zbb_mu_reco, Zbb_sigma_reco = smart_fit_gaussian(jets_Zbb_plot["mass"], initial_cuts=Zbb_initial_cuts_reco, n_sigma=1.5, n_refits=2)
        Zbb_cuts_pred, Zbb_mu_pred, Zbb_sigma_pred = smart_fit_gaussian(jets_Zbb_plot["p_truthMass"], initial_cuts=Zbb_initial_cuts_pred, n_sigma=1.5, n_refits=2)

        Zbb_mass_median_truth, Zbb_mass_sigma_truth = get_mean_and_width(jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], method="custom_quantile_weights")
        Zbb_mass_median_reco, Zbb_mass_sigma_reco = get_mean_and_width(jets_Zbb_plot["mass"], method="custom_quantile_weights")
        Zbb_mass_median_pred, Zbb_mass_sigma_pred = get_mean_and_width(jets_Zbb_plot["p_truthMass"], method="custom_quantile_weights")
        Zbb_peak_median_truth, Zbb_peak_sigma_truth = get_mean_and_width(jets_Zbb_plot[(jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]>Zbb_plot_range[0]) & (jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]<Zbb_plot_range[1])]["R10TruthLabel_R22v1_TruthGroomedJetMass"], method="custom_quantile_weights", weights=jets_Zbb_plot[(jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]>Zbb_plot_range[0]) & (jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]<Zbb_plot_range[1])]["mcEventWeight"])
        Zbb_peak_median_reco, Zbb_peak_sigma_reco = get_mean_and_width(jets_Zbb_plot[(jets_Zbb_plot["mass"]>Zbb_plot_range[0]) & (jets_Zbb_plot["mass"]<Zbb_plot_range[1])]["mass"], method="custom_quantile_weights", weights=jets_Zbb_plot[(jets_Zbb_plot["mass"]>Zbb_plot_range[0]) & (jets_Zbb_plot["mass"]<Zbb_plot_range[1])]["mcEventWeight"])
        Zbb_peak_median_pred, Zbb_peak_sigma_pred = get_mean_and_width(jets_Zbb_plot[(jets_Zbb_plot["p_truthMass"]>Zbb_plot_range[0]) & (jets_Zbb_plot["p_truthMass"]<Zbb_plot_range[1])]["p_truthMass"], method="custom_quantile_weights", weights=jets_Zbb_plot[(jets_Zbb_plot["p_truthMass"]>Zbb_plot_range[0]) & (jets_Zbb_plot["p_truthMass"]<Zbb_plot_range[1])]["mcEventWeight"])

        mass_dist_Zbb_reco  = Histogram(jets_Zbb_plot["mass"], weights=jets_Zbb_plot["mcEventWeight"], label="Nominal Calibration")
        mass_dist_Zbb_truth = Histogram(jets_Zbb_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_Zbb_plot["mcEventWeight"], label="Truth")
        mass_dist_Zbb_pred  = Histogram(jets_Zbb_plot["p_truthMass"], weights=jets_Zbb_plot["mcEventWeight"], label="Large-$R$ Regression")

        Zbb_resolution_improvement = (Zbb_peak_sigma_reco - Zbb_peak_sigma_pred)/Zbb_peak_sigma_reco
        Zbb_resolution_improvement_truth = (Zbb_peak_sigma_reco - Zbb_peak_sigma_truth)/Zbb_peak_sigma_reco

        mass_dist_Zbb_truth.colour = "#4477AA"
        mass_dist_Zbb_reco.colour = "#AA3377"
        mass_dist_Zbb_pred.colour = "#228833"
        mass_dist_Zbb_reco.linestyle = "dotted"
        mass_dist_Zbb_truth.linestyle = "dashed"
        plot_histo = HistogramPlot(
            ylabel="a.u.",
            xlabel=r"$m_{\mathrm{J}}^{b\bar{b}}$ [GeV]",
            bins=np.arange(Zbb_plot_range[0], Zbb_plot_range[1]+0.1, 2),
            norm=True,
            atlas_first_tag="Simulation Internal",
            atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Sherpa"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop Z$\rightarrow b\bar{b}$ jets"+"\n"+r"$400 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
            figsize=(6, 5),
            n_ratio_panels=0,
            underoverflow=False,
        )    
        plot_histo.add(mass_dist_Zbb_reco)#, reference=True)
        plot_histo.add(mass_dist_Zbb_pred)
        plot_histo.add(mass_dist_Zbb_truth, reference=True)
        plot_histo.fig.text(0.12, 0.75, r"$\mu$ [GeV]    $\sigma/\mu$ [%]    $\frac{\sigma_{Nom.}/\mu-\sigma/\mu}{\sigma_{Nom.}/\mu}$ [%]", fontsize=10)
        plot_histo.fig.text(0.12, 0.71, f"{Zbb_peak_median_reco:.1f}         {Zbb_peak_sigma_reco*100:.1f}              —", color="#AA3377", fontsize=10)
        plot_histo.fig.text(0.12, 0.67, f"{Zbb_peak_median_pred:.1f}         {Zbb_peak_sigma_pred*100:.1f}              {Zbb_resolution_improvement*100:.1f}", color="#228833", fontsize=10)
        plot_histo.fig.text(0.12, 0.63, f"{Zbb_peak_median_truth:.1f}          {Zbb_peak_sigma_truth*100:.1f}             {Zbb_resolution_improvement_truth*100:.1f}", color="#4477AA", fontsize=10)
        #plot_histo.axis_top.axvline(Zbb_mu_truth, ymax=0.72, c="#4477AA", ls=":", alpha=0.5)
        #plot_histo.axis_top.axvline(Zbb_mu_reco, ymax=0.4, c="#AA3377", ls=":", alpha=0.5)
        #plot_histo.axis_top.axvline(Zbb_mu_pred, ymax=0.5, c="#228833", ls=":", alpha=0.5)
        plot_histo.draw()
        plot_histo.savefig(plot_folder+f"on_eval_set/{eval_type}/mass_peak_Zbb.png", transparent=False)

        # Top
        Top_plot_range = (150, 200)
        Top_initial_cuts_truth = [169, 179]
        Top_initial_cuts_reco = [160, 184]
        Top_initial_cuts_pred = [160, 184]
        Top_cuts_truth, Top_mu_truth, Top_sigma_truth = smart_fit_gaussian(jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], initial_cuts=Top_initial_cuts_truth, n_sigma=1.5, n_refits=2)
        Top_cuts_reco, Top_mu_reco, Top_sigma_reco = smart_fit_gaussian(jets_Top_plot["mass"], initial_cuts=Top_initial_cuts_reco, n_sigma=1.5, n_refits=2)
        Top_cuts_pred, Top_mu_pred, Top_sigma_pred = smart_fit_gaussian(jets_Top_plot["p_truthMass"], initial_cuts=Top_initial_cuts_pred, n_sigma=1.5, n_refits=2)

        Top_mass_median_truth, Top_mass_sigma_truth = get_mean_and_width(jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], method="custom_quantile_weights")
        Top_mass_median_reco, Top_mass_sigma_reco = get_mean_and_width(jets_Top_plot["mass"], method="custom_quantile_weights")
        Top_mass_median_pred, Top_mass_sigma_pred = get_mean_and_width(jets_Top_plot["p_truthMass"], method="custom_quantile_weights")
        Top_peak_median_truth, Top_peak_sigma_truth = get_mean_and_width(jets_Top_plot[(jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]>150) & (jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]<200)]["R10TruthLabel_R22v1_TruthGroomedJetMass"], method="custom_quantile_weights", weights=jets_Top_plot[(jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]>150) & (jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"]<200)]["mcEventWeight"])
        Top_peak_median_reco, Top_peak_sigma_reco = get_mean_and_width(jets_Top_plot[(jets_Top_plot["mass"]>150) & (jets_Top_plot["mass"]<200)]["mass"], method="custom_quantile_weights", weights=jets_Top_plot[(jets_Top_plot["mass"]>150) & (jets_Top_plot["mass"]<200)]["mcEventWeight"])
        Top_peak_median_pred, Top_peak_sigma_pred = get_mean_and_width(jets_Top_plot[(jets_Top_plot["p_truthMass"]>150) & (jets_Top_plot["p_truthMass"]<200)]["p_truthMass"], method="custom_quantile_weights", weights=jets_Top_plot[(jets_Top_plot["p_truthMass"]>150) & (jets_Top_plot["p_truthMass"]<200)]["mcEventWeight"])

        mass_dist_Top_reco  = Histogram(jets_Top_plot["mass"], weights=jets_Top_plot["mcEventWeight"], label="Nominal Calibration")
        mass_dist_Top_truth = Histogram(jets_Top_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_Top_plot["mcEventWeight"], label="Truth")
        mass_dist_Top_pred  = Histogram(jets_Top_plot["p_truthMass"], weights=jets_Top_plot["mcEventWeight"], label=r"Large-$R$ Regression")

        Top_resolution_improvement = (Top_peak_sigma_reco - Top_peak_sigma_pred)/Top_peak_sigma_reco
        Top_resolution_improvement_truth = (Top_peak_sigma_reco - Top_peak_sigma_truth)/Top_peak_sigma_reco

        #print(f"Top_resolution_improvement: {Top_resolution_improvement}")
        #print(f"Top_resolution_improvement_truth: {Top_resolution_improvement_truth}")

        mass_dist_Top_truth.colour = "#4477AA"
        mass_dist_Top_reco.colour = "#AA3377"
        mass_dist_Top_pred.colour = "#228833"
        mass_dist_Top_reco.linestyle = "dotted"
        mass_dist_Top_truth.linestyle = "dashed"
        plot_histo = HistogramPlot(
            ylabel="a.u.",
            xlabel=r"$m_{\mathrm{J}}^{qq^{\prime}b}$ [GeV]",
            bins=np.arange(Top_plot_range[0], Top_plot_range[1]+0.1, 2),
            norm=True,
            atlas_first_tag="Simulation Internal",
            atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Pythia"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop $t\rightarrow qq^{\prime}b$ jets"+"\n"+r"$400 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
            figsize=(6, 5),
            n_ratio_panels=0,
            underoverflow=False,
        )    
        plot_histo.add(mass_dist_Top_reco)#, reference=True)
        plot_histo.add(mass_dist_Top_pred)
        plot_histo.add(mass_dist_Top_truth, reference=True)
        plot_histo.fig.text(0.12, 0.75, r"$\mu$ [GeV]    $\sigma/\mu$ [%]    $\frac{\sigma_{Nom.}/\mu-\sigma/\mu}{\sigma_{Nom.}/\mu}$ [%]", fontsize=10)
        plot_histo.fig.text(0.12, 0.71, f"{Top_peak_median_reco:.1f}        {Top_peak_sigma_reco*100:.1f}              —", color="#AA3377", fontsize=10)
        plot_histo.fig.text(0.12, 0.67, f"{Top_peak_median_pred:.1f}        {Top_peak_sigma_pred*100:.1f}              {Top_resolution_improvement*100:.1f}", color="#228833", fontsize=10)
        plot_histo.fig.text(0.12, 0.63, f"{Top_peak_median_truth:.1f}        {Top_peak_sigma_truth*100:.1f}              {Top_resolution_improvement_truth*100:.1f}", color="#4477AA", fontsize=10)
        #plot_histo.axis_top.axvline(Top_mu_truth, ymax=0.7, c="#4477AA", ls=":", alpha=0.5)
        #plot_histo.axis_top.axvline(Top_mu_reco, ymax=0.33, c="#AA3377", ls=":", alpha=0.5)
        #plot_histo.axis_top.axvline(Top_mu_pred, ymax=0.4, c="#228833", ls=":", alpha=0.5)
        plot_histo.draw()
        plot_histo.savefig(plot_folder+f"on_eval_set/{eval_type}/mass_peak_Top.png", transparent=False)

        # QCD for all
        mass_dist_QCD_reco  = Histogram(jets_QCD_plot["mass"], weights=jets_QCD_plot["mcEventWeight"], label="Nominal Calibration")
        mass_dist_QCD_truth = Histogram(jets_QCD_plot["R10TruthLabel_R22v1_TruthGroomedJetMass"], weights=jets_QCD_plot["mcEventWeight"], label="Truth")
        mass_dist_QCD_pred  = Histogram(jets_QCD_plot["p_truthMass"], weights=jets_QCD_plot["mcEventWeight"], label=r"Large-$R$ Regression")

        mass_dist_QCD_truth.colour = "#4477AA"
        mass_dist_QCD_reco.colour = "#AA3377"
        mass_dist_QCD_pred.colour = "#228833"
        mass_dist_QCD_reco.linestyle = "dotted"
        mass_dist_QCD_truth.linestyle = "dashed"
        plot_histo = HistogramPlot(
            ylabel="a.u.",
            xlabel=r"$m_{\mathrm{J}}$ [GeV]",
            bins=np.arange(70, 200.1, 2), # np.arange(160, 190.1, 1),
            norm=True,
            atlas_first_tag="Simulation Internal",
            atlas_second_tag=r"$\sqrt{s} = 13$ TeV, Pythia"+"\n"+r"anti-$k_t$ R=1.0 UFO CS+SK Soft-Drop QCD jets"+"\n"+r"$400 < p_{\rm T}^{\rm Reg} < 1300$ GeV, $40 < m_{\mathrm{J}}^{\rm Reg} < 300$ GeV",
            figsize=(6, 5),
            n_ratio_panels=1,
            underoverflow=False,
        ) 
        plot_histo.add(mass_dist_QCD_reco)#, reference=True)
        plot_histo.add(mass_dist_QCD_pred)
        plot_histo.add(mass_dist_QCD_truth, reference=True)    
        plot_histo.draw()
        plot_histo.savefig(plot_folder+f"on_eval_set/{eval_type}/mass_peaks_QCD.png", transparent=False)

        
        plot_median_sigma_profile(
            jets_Higgs_plot,
            "D_GN2Xv01_hbb",
            "mass",
            [-8, -2, 0, 2, 4, 5, 6, 7, 8], #10,
            r"$D^{\rm GN2Xv01}$",
            plot_folder+f"on_eval_set/{eval_type}/"
        )

        plot_median_sigma_profile(
            jets_Higgs_plot,
            "D_GN2Xv01_hbb",
            "pt",
            [-8, -2, 0, 2, 4, 5, 6, 7, 8], #10,
            r"$D^{\rm GN2Xv01}$",
            plot_folder+f"on_eval_set/{eval_type}/"
        )
        

        
        
        # calculating improvement
        Higgs_peak_shift_reco = (Higgs_peak_median_truth-Higgs_peak_median_reco)/Higgs_peak_median_truth
        Higgs_peak_shift_pred = (Higgs_peak_median_truth-Higgs_peak_median_pred)/Higgs_peak_median_truth
        Zbb_peak_shift_reco = (Zbb_peak_median_truth-Zbb_peak_median_reco)/Zbb_peak_median_truth
        Zbb_peak_shift_pred = (Zbb_peak_median_truth-Zbb_peak_median_pred)/Zbb_peak_median_truth
        Top_peak_shift_reco = (Top_peak_median_truth-Top_peak_median_reco)/Top_peak_median_truth
        Top_peak_shift_pred = (Top_peak_median_truth-Top_peak_median_pred)/Top_peak_median_truth

        #Higgs_resolution_improvement = (Higgs_peak_sigma_reco - Higgs_peak_sigma_pred)/Higgs_peak_sigma_reco
        #Zbb_resolution_improvement = (Zbb_peak_sigma_reco - Zbb_peak_sigma_pred)/Zbb_peak_sigma_reco
        #Top_resolution_improvement = (Top_peak_sigma_reco - Top_peak_sigma_pred)/Top_peak_sigma_reco

        Higgs_mu_shift_reco = (Higgs_mu_truth-Higgs_mu_reco)/Higgs_mu_truth
        Higgs_mu_shift_pred = (Higgs_mu_truth-Higgs_mu_pred)/Higgs_mu_truth
        Zbb_mu_shift_reco = (Zbb_mu_truth-Zbb_mu_reco)/Zbb_mu_truth
        Zbb_mu_shift_pred = (Zbb_mu_truth-Zbb_mu_pred)/Zbb_mu_truth
        Top_mu_shift_reco = (Top_mu_truth-Top_mu_reco)/Top_mu_truth
        Top_mu_shift_pred = (Top_mu_truth-Top_mu_pred)/Top_mu_truth

        if os.path.exists(plot_folder+f"on_eval_set/{eval_type}/peak_stats.txt"):
            with open(plot_folder+f"on_eval_set/{eval_type}/peak_stats.txt", "w") as f:
                f.write("")
        with open(plot_folder+f"on_eval_set/{eval_type}/peak_stats.txt", "a") as f:
            f.write(f"Overall:\n")
            f.write(f"\tHiggs:\n")
            f.write(f"\t\tTruth: median = {Higgs_mass_median_truth:.3f}, std = {Higgs_mass_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  median = {Higgs_mass_median_reco:.3f}, std = {Higgs_mass_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  median = {Higgs_mass_median_pred:.3f}, std = {Higgs_mass_sigma_pred:.3f}\n")
            f.write(f"\tZ:\n")
            f.write(f"\t\tTruth: median = {Zbb_mass_median_truth:.3f}, std = {Zbb_mass_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  median = {Zbb_mass_median_reco:.3f}, std = {Zbb_mass_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  median = {Zbb_mass_median_pred:.3f}, std = {Zbb_mass_sigma_pred:.3f}\n")
            f.write(f"\tTop:\n")
            f.write(f"\t\tTruth: median = {Top_mass_median_truth:.3f}, std = {Top_mass_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  median = {Top_mass_median_reco:.3f}, std = {Top_mass_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  median = {Top_mass_median_pred:.3f}, std = {Top_mass_sigma_pred:.3f}\n")
            f.write(f"\nAround Peaks (cut on Pred):\n")
            f.write(f"\tHiggs (100-150 GeV):\n")
            f.write(f"\t\tTruth: median = {Higgs_peak_median_truth:.3f}, std = {Higgs_peak_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  median = {Higgs_peak_median_reco:.3f}, std = {Higgs_peak_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  median = {Higgs_peak_median_pred:.3f}, std = {Higgs_peak_sigma_pred:.3f}\n")
            f.write(f"\tZ (70-120 GeV):\n")
            f.write(f"\t\tTruth: median = {Zbb_peak_median_truth:.3f}, std = {Zbb_peak_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  median = {Zbb_peak_median_reco:.3f}, std = {Zbb_peak_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  median = {Zbb_peak_median_pred:.3f}, std = {Zbb_peak_sigma_pred:.3f}\n")
            f.write(f"\tTop (150-200 GeV):\n")
            f.write(f"\t\tTruth: median = {Top_peak_median_truth:.3f}, std = {Top_peak_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  median = {Top_peak_median_reco:.3f}, std = {Top_peak_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  median = {Top_peak_median_pred:.3f}, std = {Top_peak_sigma_pred:.3f}\n")
            f.write(f"\nPeak Shifts:\n")
            f.write(f"\tHiggs (100-150 GeV):\n")
            f.write(f"\t\tReco: {100*-Higgs_peak_shift_reco:.3f}%, Pred: {-100*Higgs_peak_shift_pred:.3f}%\n")
            f.write(f"\tZ (70-110 GeV):\n")
            f.write(f"\t\tReco: {100*-Zbb_peak_shift_reco:.3f}%, Pred: {-100*Zbb_peak_shift_pred:.3f}%\n")
            f.write(f"\tTop (150-200 GeV):\n")
            f.write(f"\t\tReco: {100*-Top_peak_shift_reco:.3f}%, Pred: {-100*Top_peak_shift_pred:.3f}%\n")
            f.write(f"\nRelative Resolution Improvement:\n")
            f.write(f"\tHiggs: {100*Higgs_resolution_improvement:.3f}\n")
            f.write(f"\tZ:     {100*Zbb_resolution_improvement:.3f}\n")
            f.write(f"\tTop:   {100*Top_resolution_improvement:.3f}\n")

            f.write(f"\nSmart Fit:\n")
            f.write(f"\tHiggs:\n")
            f.write(f"\t\tTruth: mu = {Higgs_mu_truth:.3f}, sigma = {Higgs_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  mu = {Higgs_mu_reco:.3f}, sigma = {Higgs_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  mu = {Higgs_mu_pred:.3f}, sigma = {Higgs_sigma_pred:.3f}\n")
            f.write(f"\tZ:\n")
            f.write(f"\t\tTruth: mu = {Zbb_mu_truth:.3f}, sigma = {Zbb_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  mu = {Zbb_mu_reco:.3f}, sigma = {Zbb_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  mu = {Zbb_mu_pred:.3f}, sigma = {Zbb_sigma_pred:.3f}\n")
            f.write(f"\tTop:\n")
            f.write(f"\t\tTruth: mu = {Top_mu_truth:.3f}, sigma = {Top_sigma_truth:.3f}\n")
            f.write(f"\t\tReco:  mu = {Top_mu_reco:.3f}, sigma = {Top_sigma_reco:.3f}\n")
            f.write(f"\t\tPred:  mu = {Top_mu_pred:.3f}, sigma = {Top_sigma_pred:.3f}\n")
            f.write(f"\nPeak Shifts:\n")
            f.write(f"\tHiggs, Reco: {-100*Higgs_mu_shift_reco:.3f}%, Pred: {-100*Higgs_mu_shift_pred:.3f}%\n")
            f.write(f"\tZ,     Reco: {-100*Zbb_mu_shift_reco:.3f}%, Pred: {-100*Zbb_mu_shift_pred:.3f}%\n")
            f.write(f"\tTop,   Reco: {-100*Top_mu_shift_reco:.3f}%, Pred: {-100*Top_mu_shift_pred:.3f}%\n")