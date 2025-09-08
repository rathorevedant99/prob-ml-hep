# Probabilistic Machine Learning for High Energy Physics

This repository contains machine learning tools and algorithms for high energy physics applications, with a focus on probabilistic modeling and uncertainty quantification. The project is built upon the [SALT (Multimodal and Multiclass Machine Learning for High Energy Physics)](https://gitlab.cern.ch/atlas-flavor-tagging-tools/algorithms/salt) framework developed by the ATLAS collaboration at CERN.

## Important Note

**This repository is created for thesis purposes to showcase the implemented code.** It contains barebones implementations that need to be integrated into the full SALT framework to be used. The code here represents core components and extensions that must be properly integrated with the complete SALT codebase for full functionality.

## Overview

This project extends the SALT framework with additional capabilities for:

- **Bayesian Optimization**: Hyperparameter tuning using Gaussian Process-based optimization
- **Regression Analysis**: Probabilistic regression with uncertainty quantification
- **Epistemic Sampling**: Monte Carlo dropout for epistemic uncertainty quantification

## Repository Structure

### Core Components

- **`salt/`**: Core machine learning framework based on SALT
  - `models/`: Neural network architectures and model definitions
  - `data/`: Data loading and preprocessing modules
  - `callbacks/`: Training callbacks including EpistemicSampler for uncertainty quantification
  - `configs/`: Configuration files for different model variants
  - `metrics/`: Evaluation metrics and performance analysis
  - `modelwrapper.py`: Generic model wrapper for training and inference

- **`hyperparam_tuning/`**: Bayesian optimization tools
  - Gaussian Process-based hyperparameter optimization
  - Hierarchical result extraction and analysis
  - Configuration management for optimization runs

- **`plot_regress/`**: Regression analysis and visualization
  - Uncertainty quantification plotting
  - Performance analysis tools
  - Data visualization utilities

## Key Features

### SALT Framework Integration
- **Multimodal Learning**: Handles multiple input types (tracks, flows, etc.)
- **Lightning Integration**: Built on PyTorch Lightning for scalable training
- **Configuration Management**: YAML-based configuration system
- **Model Flexibility**: Generic wrapper supporting various architectures

### Advanced Capabilities
- **Uncertainty Quantification**: Mixture of Gaussians (MoG) for aleatoric uncertainty + Monte Carlo dropout for epistemic uncertainty
- **Epistemic Sampling**: Monte Carlo dropout sampling at test time to estimate model uncertainty
- **Bayesian Optimization**: Automated hyperparameter tuning
- **Performance Monitoring**: Comprehensive logging and metrics

## Epistemic Sampling

The `EpistemicSampler` callback implements Monte Carlo dropout for epistemic uncertainty quantification:

- **Monte Carlo Dropout**: Runs multiple forward passes with dropout enabled at test time
- **Uncertainty Decomposition**: Separates aleatoric (data) uncertainty from epistemic (model) uncertainty
- **Task Support**: Works with MixtureOfGaussiansTask and GeneralizedNormalRegressionTask
- **Efficient Implementation**: Only toggles dropout layers while keeping other layers in eval mode

Usage (after integration into full SALT):
```bash
salt test --config myconfig.yaml --epistemic-sampling --epistemic-samples 25
```

## Regression Analysis and Visualization

The `plot_regress/` module provides comprehensive tools for analyzing and visualizing regression model performance:

### Core Functionality
- **Response Analysis**: Statistical analysis of model response distributions across kinematic bins
- **Uncertainty Visualization**: Plotting of Mixture of Gaussians (MoG) uncertainty components
- **Performance Metrics**: Median-sigma profile analysis with robust statistical measures
- **Jet Physics Analysis**: Specialized tools for b-jet and tau-jet regression analysis

### Key Components
- **`plotting.py`**: Main plotting framework with smart Gaussian fitting and response analysis
- **`plot_mog_uncertainty.py`**: Visualization of MoG model uncertainty components and distributions
- **`plot_mbb.py`**: Invariant mass analysis for b-jet pairs (mbb computation and visualization)
- **`plot_slim_bjet.py`**: Streamlined b-jet regression analysis
- **`plot_slim_taujet.py`**: Streamlined tau-jet regression analysis
- **`check_stddev.py`**: Standard deviation analysis and validation tools

### Statistical Analysis Features
- **Quantile-based robust statistics**: Median and spread measures using quantile methods
- **Bootstrap uncertainty estimation**: Statistical uncertainty quantification for performance metrics
- **Response binning**: Automatic binning strategies for kinematic variable analysis
- **Gaussian fitting**: Smart iterative Gaussian fitting with outlier rejection

### Mathematical Framework
The analysis implements a comprehensive statistical framework documented in `plot_median_sigma_profile_mathematical_structure.md`, including:
- Response variable construction: $R = \frac{y}{x}$ where $y$ is predicted and $x$ is truth
- Robust quantile-based statistics for bias and resolution measurement
- Bootstrap resampling for uncertainty estimation
- Kinematic binning strategies for performance evaluation across different regimes

## Configuration Examples

The project includes several pre-configured model variants:

- **GN3V00_GNR_Final.yaml**: Generalized Normal Regression with Lion optimizer
- **GN3V00_MoG_Final.yaml**: Mixture of Gaussians for uncertainty quantification
- **GN3V00_MOG_BO.yaml**: Bayesian optimization configuration

## Dependencies

Key dependencies include:
- PyTorch 2.2.1
- PyTorch Lightning 2.2.0
- ATLAS Flavor Tagging Tools 0.2.6
- Comet ML for experiment tracking
- Various scientific computing libraries (NumPy, SciPy, H5Py)

## Getting Started

**Note**: These instructions assume the code has been integrated into the full SALT framework.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run training with a specific configuration:
   ```bash
   python salt/main.py fit --config salt/configs/GN3v01/GN3V00_GNR_Final.yaml
   ```

3. Use Bayesian optimization for hyperparameter tuning:
   ```bash
   python hyperparam_tuning/bayesian_optimization.py
   ```

4. Run inference with epistemic uncertainty quantification:
   ```bash
   python salt/main.py test --config salt/configs/GN3v01/GN3V00_MoG_Final.yaml --epistemic-sampling --epistemic-samples 30
   ```

5. Analyze regression performance and create visualizations:
   ```bash
   python plot_regress/plotting.py
   python plot_regress/plot_mog_uncertainty.py
   ```

## Acknowledgments

This project builds upon the [SALT framework](https://gitlab.cern.ch/atlas-flavor-tagging-tools/algorithms/salt) developed by the ATLAS collaboration at CERN. SALT provides the foundational multimodal machine learning capabilities for high energy physics applications.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests to improve the project.
