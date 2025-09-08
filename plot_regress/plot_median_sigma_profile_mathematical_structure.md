# Mathematical Structure of the Median-Sigma Profile Analysis

## Overview

The `plot_median_sigma_profile` function implements a comprehensive statistical analysis framework for evaluating jet regression model performance through response distributions. This methodology provides robust metrics for both bias (median response) and resolution (relative spread) across different kinematic regimes.

## 1. Data Preprocessing and Binning

### 1.1 Binning Strategy
Given input data with truth variable $x_{\text{truth}}$ and predicted/reconstructed variable $y$, the analysis partitions the data into $N$ bins based on the truth variable:

$$\mathcal{B}_i = \{(x_j, y_j) : x_{\text{bins}}[i] \leq \frac{x_j}{1000} < x_{\text{bins}}[i+1]\}, \quad i = 0, 1, \ldots, N-1$$

where $x_{\text{bins}}$ is either:
- A uniform grid: $x_{\text{bins}} = \text{linspace}(\min(x_{\text{truth}}), \max(x_{\text{truth}}), N)$
- A custom array of bin edges provided by the user

### 1.2 Response Variable Construction
For each bin $\mathcal{B}_i$, the response variable is computed as:

$$R_{i,j} = \frac{y_j}{x_j}, \quad \forall (x_j, y_j) \in \mathcal{B}_i$$

where valid entries satisfy $\neg \text{isna}(x_j)$.

## 2. Statistical Measures

### 2.1 Quantile-Based Robust Statistics
The analysis employs the `quantile_relative` method to compute robust central tendency and spread measures:

#### 2.1.1 Median (50th Percentile)
$$\text{median}(R_i) = Q_{0.5}(R_i)$$

#### 2.1.2 Relative Resolution (68% Central Quantile)
$$\sigma_{\text{rel}}(R_i) = \frac{Q_{0.841}(R_i) - Q_{0.159}(R_i)}{2 \cdot \text{median}(R_i)}$$

where $Q_p(R_i)$ denotes the $p$-th quantile of the response distribution in bin $i$.

The choice of 84.1% and 15.9% quantiles corresponds to $\pm 1\sigma$ boundaries in a Gaussian distribution, making this measure robust to outliers while maintaining interpretability relative to standard deviation.

### 2.2 Mathematical Justification
The relative resolution formula normalizes the inter-quantile range by the median, providing:
- **Scale invariance**: The metric is dimensionless and comparable across different kinematic ranges
- **Robustness**: Quantile-based measures are less sensitive to outliers than mean/standard deviation
- **Physical interpretation**: Values represent fractional uncertainty in the measurement

## 3. Uncertainty Quantification via Bootstrap Resampling

### 3.1 Bootstrap Methodology
For each bin $\mathcal{B}_i$ with $n_i$ entries, uncertainty estimation proceeds as follows:

1. **Data Shuffling**: Create a randomly permuted copy of $R_i$
2. **Subsampling**: Partition into $K=10$ disjoint subsets:
   $$R_i^{(k)} = \{R_{i,j} : j \equiv k \pmod{K}\}, \quad k = 0, 1, \ldots, K-1$$
3. **Statistic Computation**: For each subset, compute:
   $$\mu_k = \text{median}(R_i^{(k)}), \quad \sigma_k = \sigma_{\text{rel}}(R_i^{(k)})$$
4. **Uncertainty Estimation**:
   $$\Delta\mu_i = \frac{\text{std}(\{\mu_k\}_{k=0}^{K-1})}{2}, \quad \Delta\sigma_i = \frac{\text{std}(\{\sigma_k\}_{k=0}^{K-1})}{2}$$

### 3.2 Error Propagation
The factor of 2 in the denominator provides half-width error bars suitable for plotting, corresponding to approximately 1-$\sigma$ uncertainties under the assumption of Gaussian bootstrap distribution.

## 4. Comparative Analysis Framework

### 4.1 Multi-Model Evaluation
The framework supports simultaneous analysis of multiple regression models. For each model $m$ and bin $i$:

$$R_{i,m} = \frac{y_{m,j}}{x_j}, \quad \text{where } y_{m,j} \text{ is the prediction from model } m$$

Statistical measures are computed independently:
$$\text{median}_m(R_{i,m}), \quad \sigma_{\text{rel},m}(R_{i,m}), \quad \Delta\mu_{i,m}, \quad \Delta\sigma_{i,m}$$

### 4.2 Reference Model Comparison
The nominal calibration (typically ATLAS standard reconstruction) serves as the reference:
$$R_{i,\text{ref}} = \frac{p_{T,\text{reco}}}{p_{T,\text{truth}}}$$

All other models are compared against this baseline to assess relative performance improvements.

## 5. Visualization and Interpretation

### 5.1 Bin Center Calculation
For plotting, bin centers are computed as:
$$x_{\text{center},i} = \frac{x_{\text{bins}}[i] + x_{\text{bins}}[i+1]}{2}$$

with bin widths:
$$w_i = x_{\text{bins}}[i+1] - x_{\text{bins}}[i]$$

### 5.2 Performance Metrics
The analysis produces two complementary plots:

1. **Median Response Profile**: $\text{median}_m(R_{i,m})$ vs. $x_{\text{center},i}$
   - Assesses systematic bias as a function of the kinematic variable
   - Ideal response should be unity across all bins

2. **Relative Resolution Profile**: $\sigma_{\text{rel},m}(R_{i,m})$ vs. $x_{\text{center},i}$
   - Quantifies measurement precision as a function of the kinematic variable
   - Lower values indicate better resolution

## 6. Statistical Robustness Properties

### 6.1 Advantages of Quantile-Based Methods
- **Outlier resistance**: Performance metrics are not dominated by tail events
- **Non-parametric**: No assumptions about underlying distribution shape
- **Computational efficiency**: $O(n \log n)$ complexity via sorting

### 6.2 Limitations and Considerations
- **Sample size sensitivity**: Bootstrap uncertainties may be underestimated for small bins
- **Discretization effects**: Bin choice affects granularity of kinematic dependence
- **Correlation structure**: Method assumes independence between bins

## 7. Implementation Details

### 7.1 Numerical Precision
- Quantiles computed using `numpy.quantile` with `method="linear"`
- Bootstrap uses fixed random seed (42) for reproducibility
- All calculations performed in double precision

### 7.2 Quality Control
- Missing values filtered via `~data_truth.isna()`
- Division by zero protected by NaN propagation
- Bin population monitoring for statistical significance

This mathematical framework provides a robust, interpretable, and computationally efficient methodology for comprehensive jet regression performance evaluation across the full kinematic spectrum of interest. 