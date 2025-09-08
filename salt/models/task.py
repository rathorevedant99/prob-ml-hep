from abc import ABC
from collections.abc import Mapping

import numpy as np
import torch
from ftag import Flavours
from numpy.lib.recfunctions import unstructured_to_structured as u2s
from torch import Tensor, nn
from torch.nn import functional as F

from salt.models import Dense
from salt.stypes import Tensors
from salt.utils.array_utils import listify
from salt.utils.class_names import CLASS_NAMES
from salt.utils.scalers import RegressionTargetScaler
from salt.utils.tensor_utils import masked_softmax
from salt.utils.union_find import get_node_assignment_jit


class TaskBase(nn.Module, ABC):
    def __init__(
        self,
        name: str,
        input_name: str,
        dense_config: dict,
        loss: nn.Module,
        weight: float = 1.0,
    ):
        """Task head base class.

        Tasks wrap a dense network, a loss, a label, and a weight.

        Parameters
        ----------
        name : str
            Arbitrary name of the task, used for logging and inference.
        input_name : str
            Which type of object is input to the task e.g. jet/track/flow.
        dense_config : dict
            Keyword arguments for [`salt.models.Dense`][salt.models.Dense],
            the dense network producing the task outputs.
        loss : nn.Module
            Loss function applied to the dense network outputs.
        weight : float
            Weight in the overall loss.
        """
        super().__init__()

        self.name = name
        self.input_name = input_name
        self.net = Dense(**dense_config)
        self.loss = loss
        self.weight = weight

    def input_name_mask(self, pad_masks: Mapping):
        return torch.cat(
            [
                torch.ones(m.shape[1], device=m.device) * (1 if (t == self.input_name) else 0)
                for t, m in pad_masks.items()
            ],
        ).bool()


class ClassificationTask(TaskBase):
    pass


class RegressionTaskBase(TaskBase, ABC):
    pass


class GaussianRegressionTask(RegressionTaskBase):
    pass


class VertexingTask(TaskBase):
    pass


class MixtureOfGaussiansTask(RegressionTaskBase):
    def __init__(
        self,
        m: int,
        ordering_loss_penalty: float = 0.01,
        var_reg_penalty: float = 0.01,
        weight_reg_penalty: float = 0.01,
        weight_entropy_penalty: float = 0.01,
        var_preferred_min: float = -5.0,
        var_preferred_max: float = -3.0,
        adaptive_regularization: bool = True,
        loss_reweighting: bool = False,
        gamma: float = 0.4,
        debug: bool = False,
        **kwargs,
    ):
        """Mixture of Gaussians regression task.

        Parameters
        ----------
        m : int
            Number of Gaussians in the mixture.
        loss_scale : float
            Overall scaling factor for the loss
        ordering_loss_penalty : float
            Weight for the ordering constraint loss
        var_reg_penalty : float
            Weight for variance regularization
        weight_reg_penalty : float
            Weight for mixture weight regularization
        weight_entropy_penalty : float
            Weight for mixture weight entropy penalty
        adaptive_regularization : bool
            If True, scale regularization terms relative to main loss magnitude
        loss_reweighting: bool
            If True, reweight the loss based on the magnitude of the pT
        gamma: float
            Exponent for the loss reweighting
        **kwargs
            Keyword arguments for RegressionTaskBase.
        """
        super().__init__(**kwargs)
        self.debug = debug

        self.m = m  # number of Gaussians in mixture
        self.ordering_loss_penalty = ordering_loss_penalty
        self.var_reg_penalty = var_reg_penalty
        self.weight_reg_penalty = weight_reg_penalty / np.log(m)
        self.weight_entropy_penalty = weight_entropy_penalty / np.log(m)
        self.adaptive_regularization = adaptive_regularization
        self.var_preferred_min = var_preferred_min
        self.var_preferred_max = var_preferred_max
        # Constants for numerical stability
        self.LOG_2PI = torch.log(torch.tensor(2.0 * torch.pi, dtype=torch.float32))
        self.MIN_LOG_VAR = -6.0
        self.MAX_LOG_VAR = 3.0
        self.MIN_MIX_LOGIT = -10.0
        self.MAX_MIX_LOGIT = 10.0
        self._reg_scale_ema = None

        self.loss_reweighting = loss_reweighting
        self.gamma = gamma

        # Initial conservative initialization - will be updated when we see data
        self.init_parameters()

    def init_parameters(self, data_min=None, data_max=None):
        """Initialize parameters with optional data-driven ranges.

        Parameters
        ----------
        data_min : float, optional
            Minimum value of target data. If None, use conservative defaults.
        data_max : float, optional
            Maximum value of target data. If None, use conservative defaults.
        """
        last_linear = None
        for layer in reversed(self.net.net):
            if isinstance(layer, nn.Linear):
                last_linear = layer
                break
        if last_linear is not None:
            with torch.no_grad():
                for i in range(len(self.targets)):
                    if data_min is not None and data_max is not None:
                        target_min = data_min
                        target_max = data_max
                    else:
                        target_min = 0.0
                        target_max = 2.0

                    # MoG - spreads means across the target range
                    means_init = torch.linspace(
                        target_min + 0.1 * (target_max - target_min),
                        target_max - 0.1 * (target_max - target_min),
                        self.m,
                    )
                    # MoG - variance initialization
                    init_var = ((target_max - target_min) / (2 * self.m)) ** 2
                    logvar_init = torch.log(torch.tensor([init_var] * self.m))
                    mix_logit_init = torch.zeros(self.m - 1)
                    output_slice = slice(
                        i * (2 * self.m + self.m - 1), (i + 1) * (2 * self.m + self.m - 1)
                    )
                    nn.init.constant_(last_linear.weight[output_slice, :], 0.0)
                    last_linear.bias[output_slice] = torch.cat([
                        means_init,
                        logvar_init,
                        mix_logit_init,
                    ])

    def nan_loss(self, loss_tensor, targets, **kwargs):
        """Custom nan_loss for MixtureOfGaussiansTask: masks out NaNs/Infs in the loss tensor and computes mean over valid entries."""
        valid_mask = ~(torch.isnan(loss_tensor) | torch.isinf(loss_tensor))
        filtered_losses = torch.where(valid_mask, loss_tensor, torch.zeros_like(loss_tensor))
        valid_counts = valid_mask.sum()
        if valid_counts > 0:
            return filtered_losses.sum() / valid_counts
        print("[DEBUG] All losses are invalid, setting loss to zero (nan_loss override)")
        return torch.tensor(0.0, device=loss_tensor.device, requires_grad=True)

    @property
    def output_names(self) -> list[str]:
        names = []
        for target in self.targets:
            names.extend([f"{self.model_name}_{target}_mean_{i}" for i in range(self.m)])  # means
            names.extend([
                f"{self.model_name}_{target}_stddev_{i}" for i in range(self.m)
            ])  # stddevs
            names.extend([
                f"{self.model_name}_{target}_weight_{i}" for i in range(self.m)
            ])  # weights
        return names

    def _get_target_params(self, preds: Tensor, target_idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """Extract parameters for a single target from network predictions.

        Parameters
        ----------
        preds : Tensor
            Network predictions
        target_idx : int
            Index of target to extract parameters for

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            means, log_vars, mix_logits for the target
        """
        params_per_target = 2 * self.m + (self.m - 1)
        start_idx = target_idx * params_per_target

        # Extract parameters for this target
        means = preds[:, start_idx : start_idx + self.m]
        log_vars = preds[:, start_idx + self.m : start_idx + 2 * self.m]
        mix_logits = preds[:, start_idx + 2 * self.m : start_idx + params_per_target]

        return means, log_vars, mix_logits

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "Mixture of Gaussians regression tasks are currently only supported for global object level predictions."
            )

        preds = self.net(x, context)
        targets = self.get_targets(targets_dict)

        loss = None
        if targets is not None:
            batch_losses = []

            for i in range(len(self.targets)):
                means, log_vars, mix_logits = self._get_target_params(preds, i)

                # Clamp log vars for stability
                raw_log_vars = log_vars
                log_vars = torch.clamp(log_vars, min=self.MIN_LOG_VAR, max=self.MAX_LOG_VAR)

                # Ensure mix_logits has correct size
                if mix_logits.shape[-1] == self.m - 1:
                    mix_logits = torch.cat([mix_logits, torch.zeros_like(mix_logits[:, :1])], dim=1)
                mix_logits = torch.clamp(mix_logits, min=self.MIN_MIX_LOGIT, max=self.MAX_MIX_LOGIT)
                assert means.shape[-1] == log_vars.shape[-1] == mix_logits.shape[-1] == self.m

                target = targets[:, i]
                invalid = torch.isnan(target)
                valid = ~invalid
                target = torch.where(
                    invalid, torch.zeros_like(target), target
                )  # prevent NaNs from propagating

                vars = torch.exp(log_vars)
                diff = target.unsqueeze(-1) - means
                log_probs = -0.5 * (self.LOG_2PI.to(diff.device) + log_vars + (diff * diff) / vars)

                log_mix_weights = torch.log_softmax(mix_logits, dim=-1)
                mix_weights = torch.softmax(mix_logits, dim=-1)

                log_likelihood = torch.logsumexp(log_mix_weights + log_probs, dim=-1)
                batch_loss = -log_likelihood[valid]

                if self.loss_reweighting:
                    pt_truth = targets_dict[self.input_name]["ptFromTruthDressedWZJet"][valid]
                    weights = (pt_truth / pt_truth.mean()).clamp(min=1e-3) ** self.gamma
                    # rescale so that mean weight ~ 1, keep vector for rest of pipeline
                    batch_loss = batch_loss * weights / weights.mean()

                if self.training:
                    # Regularization terms
                    if self.ordering_loss_penalty > 0:
                        means_diff = means[:, 1:] - means[:, :-1]
                        ordering_loss = (
                            self.ordering_loss_penalty * torch.nn.functional.relu(-means_diff).mean()
                        )
                    else:
                        ordering_loss = torch.tensor(0.0, device=means.device)

                    if self.var_reg_penalty > 0:

                        # Component-wise penalty
                        lower = F.relu(self.var_preferred_min - raw_log_vars)**2
                        upper = F.relu(raw_log_vars - self.var_preferred_max)**2
                        var_reg = self.var_reg_penalty * (lower + upper).mean()
                    else:
                        var_reg = torch.tensor(0.0, device=log_vars.device)

                    # Mixture-weight KL regularisation (against uniform)
                    uniform_weights = torch.full_like(mix_weights, 1.0 / self.m)
                    if self.weight_reg_penalty > 0:
                        weight_reg = (
                            self.weight_reg_penalty
                            * (
                                mix_weights
                                * (torch.log(mix_weights + 1e-10) - torch.log(uniform_weights + 1e-10))
                            )
                            .sum(dim=-1)
                            .mean()
                        )
                    else:
                        weight_reg = torch.tensor(0.0, device=mix_weights.device)

                    if self.weight_entropy_penalty > 0:
                        entropy = -(mix_weights * torch.log(mix_weights + 1e-10)).sum(dim=-1).mean()
                        entropy_reg = -self.weight_entropy_penalty * entropy
                    else:
                        entropy_reg = torch.tensor(0.0, device=mix_weights.device)

                    # Optional adaptive regularization
                    if self.adaptive_regularization and batch_loss.numel() > 0:
                        cur = batch_loss.mean().detach()
                        if self._reg_scale_ema is None:
                            self._reg_scale_ema = cur
                        else:
                            self._reg_scale_ema = 0.9 * self._reg_scale_ema + 0.1 * cur
                        reg_scale = (self._reg_scale_ema / 1.0).clamp(0.33, 3.0)  # tighter caps
                        ordering_loss *= reg_scale
                        var_reg      *= reg_scale
                        weight_reg   *= reg_scale
                        entropy_reg  *= reg_scale

                    nll_loss = batch_loss.mean()
                    batch_loss = batch_loss + ordering_loss + var_reg + weight_reg + entropy_reg

                    if self.debug:
                        # Collect only the regularisers whose *penalty coefficient* is non-zero
                        active_regularizers = {}
                        if self.ordering_loss_penalty > 0:
                            active_regularizers["ordering_loss"] = ordering_loss.detach()
                        if self.var_reg_penalty > 0:
                            active_regularizers["var_reg"] = var_reg.detach()
                        if self.weight_reg_penalty > 0:
                            active_regularizers["weight_reg"] = weight_reg.detach()
                        if self.weight_entropy_penalty > 0:
                            active_regularizers["entropy_reg"] = entropy_reg.detach()
                        self.metrics = {
                            f"{self.model_name}_{self.targets[i]}_nll": nll_loss.detach(),
                            **active_regularizers
                        }

                batch_losses.append(batch_loss)

            loss = torch.stack([l.mean() for l in batch_losses]).mean() * self.weight

        return preds, loss

    def run_inference(self, preds: Tensor, labels: Tensors | None = None, use_medians: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return component means, stds, weights, and predictive medians.
        - means:   (B, T, M) component means
        - stds:    (B, T, M) component stds
        - weights: (B, T, M) mixture weights
        - medians: (B, T)    mixture median per target
        """
        all_means = []
        all_stds = []
        all_weights = []
        all_medians = []

        for i in range(len(self.targets)):
            means, log_vars, mix_logits = self._get_target_params(preds, i)

            log_vars = torch.clamp(log_vars, min=self.MIN_LOG_VAR, max=self.MAX_LOG_VAR)
            mix_logits = torch.clamp(mix_logits, min=self.MIN_MIX_LOGIT, max=self.MAX_MIX_LOGIT)

            stds = torch.sqrt(torch.exp(log_vars))

            # add dummy logit for last component (ensures numerics consistent)
            mix_logits = torch.cat([mix_logits, torch.zeros_like(mix_logits[:, :1])], dim=1)
            weights = torch.softmax(mix_logits, dim=-1)

            # apply scaling if needed
            if self.target_denominators is not None and labels is not None:
                denom = labels[self.input_name][self.target_denominators[i]]
                denom = denom.unsqueeze(-1)
                means = means * denom
                stds = stds * denom
            elif self.norm_params is not None:
                means = means * self.norm_params["std"][i] + self.norm_params["mean"][i]
                stds = stds * self.norm_params["std"][i]

            all_means.append(means)
            all_stds.append(stds)
            all_weights.append(weights)

            # median via Newton solver
            if use_medians:
                B, M = means.shape
                guess = (weights * means).sum(dim=-1)

                for _ in range(50):
                    dists = torch.distributions.Normal(means, stds)
                    cdfs = dists.cdf(guess.unsqueeze(-1))
                    pdfs = dists.log_prob(guess.unsqueeze(-1)).exp()

                    F = (weights * cdfs).sum(dim=-1)
                    f = (weights * pdfs).sum(dim=-1)

                    step = (F - 0.5) / (f + 1e-8)
                    guess = guess - step

                    if step.abs().max() < 1e-4:
                        break

                all_medians.append(guess)
            else:
                all_medians.append((weights * means).sum(dim=-1))

        means = torch.stack(all_means, dim=1)
        stds = torch.stack(all_stds, dim=1)
        weights = torch.stack(all_weights, dim=1)
        medians = torch.stack(all_medians, dim=1)

        return means, stds, weights, medians

    def get_h5(self, preds: Tensor, labels: Tensors | None = None, use_medians: bool = True, jes_calibrator=None) -> np.ndarray:
        """Return main output and mixture parameters for saving to h5.
        
        Parameters
        ----------
        preds : Tensor
            Network predictions
        labels : Tensors | None
            Labels dictionary for scaling
        use_medians : bool
            Whether to use medians as main summary (default) or weighted means
        jes_calibrator : callable | None
            Optional JES calibrator function that takes reco pT and returns correction factors.
            Should have signature: correction_factor = jes_calibrator(pt_reco)
        """
        if jes_calibrator is not None and labels is not None:
            # Apply JES calibration before run_inference to correct the raw response ratios
            pt_reco = labels[self.input_name].get('pt_btagJes', None)
            if pt_reco is not None:
                pt_reco_cpu = pt_reco.cpu().numpy()
                correction_factors = jes_calibrator(pt_reco_cpu)  # (B,)
                correction_factors = torch.tensor(correction_factors, device=preds.device, dtype=preds.dtype)
                
                preds_corrected = preds.clone()
                for i in range(len(self.targets)):
                    means, log_vars, mix_logits = self._get_target_params(preds, i)
                    
                    means_corrected = means * correction_factors.unsqueeze(-1)
                    
                    params_per_target = 2 * self.m + (self.m - 1)
                    start_idx = i * params_per_target
                    preds_corrected[:, start_idx : start_idx + self.m] = means_corrected
                
                means, stds, weights, medians = self.run_inference(preds_corrected, labels)
            else:
                import warnings
                warnings.warn("JES calibrator provided but 'pt_btagJes' not found in labels. Skipping JES correction.")
                means, stds, weights, medians = self.run_inference(preds, labels)
        else:
            means, stds, weights, medians = self.run_inference(preds, labels, use_medians=use_medians)
        
        n_components = self.m
        
        mix_mean = (means * weights).sum(dim=-1)  # (B, T)
        diff_sq = (means - mix_mean.unsqueeze(-1)) ** 2  # (B, T, m)
        alea_var = (weights * (stds**2 + diff_sq)).sum(dim=-1)  # (B, T)

        main_summary = medians if use_medians else mix_mean

        main_dtype = np.dtype([(f"{self.model_name}_{target}", "f4") for target in self.targets])
        means_dtype = np.dtype([
            (f"{self.model_name}_{target}_mean_{i}", "f4")
            for target in self.targets
            for i in range(n_components)
        ])
        stds_dtype = np.dtype([
            (f"{self.model_name}_{target}_stddev_{i}", "f4")
            for target in self.targets
            for i in range(n_components)
        ])
        weights_dtype = np.dtype([
            (f"{self.model_name}_{target}_weight_{i}", "f4")
            for target in self.targets
            for i in range(n_components)
        ])
        alea_dtype = np.dtype([(f"{self.model_name}_{t}_alea", "f4") for t in self.targets])

        main_array = u2s(main_summary.float().cpu().numpy(), main_dtype)
        means_array = u2s(means.reshape(means.shape[0], -1).float().cpu().numpy(), means_dtype)
        stds_array = u2s(stds.reshape(stds.shape[0], -1).float().cpu().numpy(), stds_dtype)
        weights_array = u2s(
            weights.reshape(weights.shape[0], -1).float().cpu().numpy(), weights_dtype
        )
        alea_array = u2s(alea_var.float().cpu().numpy(), alea_dtype)

        return main_array, means_array, stds_array, weights_array, alea_array

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        means, stds, weights = self.run_inference(preds, kwargs.get("labels"))
        # Calculate weighted means
        weighted_means = (means * weights).sum(dim=-1)  # Shape: (batch_size, n_targets)

        # Flatten all outputs for ONNX export
        outputs = []
        for i in range(len(self.targets)):
            outputs.append(weighted_means[:, i].squeeze())  # weighted mean for target i
            outputs.extend([
                means[:, i, :].squeeze(),  # means for target i
                stds[:, i, :].squeeze(),  # stds for target i
                weights[:, i, :].squeeze(),  # weights for target i
            ])
        return tuple(outputs)


class GeneralizedNormalRegressionTask(RegressionTaskBase):
    def __init__(
        self,
        reg_penalty: float = 1e-4,
        adaptive_regularization: bool = True,
        debug: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)

        # Regularisation + debug
        self.reg_penalty = reg_penalty
        self.adaptive_regularization = adaptive_regularization
        self.debug = debug
        self._reg_scale_ema = None
        self.reg_on_log_shape = False

        self.loss_reweighting = getattr(self, "loss_reweighting", True)
        self.gamma = getattr(self, "gamma", 0.5)

        # Parameterisation ranges (smooth, boxed mappings)
        self.min_log_scale = -6.0
        self.max_log_scale =  0.0   # allow up to scale ~1.0 (wider than 0.37)

        # shape (beta) in [min_shape, max_shape] via sigmoid
        self.min_shape = 0.6
        self.max_shape = 6.0

        # Soft preference to keep log(scale) in a healthy band
        self.log_scale_pref_min = -5.0
        self.log_scale_pref_max = -1.0
        self.scale_pref_penalty  = 1e-3  # gets multiplied by EMA below

        # Sanity: 3 outputs per target
        expected_outputs = 3 * len(self.targets)
        if self.net.output_size != expected_outputs:
            raise ValueError(
                f"{self.name}: outputs ({self.net.output_size}) != expected ({expected_outputs}) "
                f"for {len(self.targets)} targets"
            )

        self.init_parameters()

    def _scale_from_raw(self, raw_scale: torch.Tensor) -> torch.Tensor:
        """Map raw_scale (unconstrained) -> scale using boxed log-scale."""
        s = torch.sigmoid(raw_scale)
        log_scale = self.min_log_scale + (self.max_log_scale - self.min_log_scale) * s
        return torch.exp(log_scale)

    def _shape_from_raw(self, raw_shape: torch.Tensor) -> torch.Tensor:
        """Map raw_shape (unconstrained) -> beta in [min_shape, max_shape]."""
        s = torch.sigmoid(raw_shape)
        return self.min_shape + (self.max_shape - self.min_shape) * s

    def _inv_sigmoid_box(self, y: float, a: float, b: float) -> float:
        """Inverse of y = a + (b-a)*sigmoid(x); returns raw x for a scalar y in (a,b)."""
        p = (y - a) / (b - a)
        p = float(min(max(p, 1e-4), 1 - 1e-4))
        return float(torch.log(torch.tensor(p / (1 - p))))

    def init_parameters(self, data_min=None, data_max=None):
        """Initialise last linear biases so the boxed parameters start where you intend."""
        last_linear = None
        for layer in reversed(self.net.net):
            if isinstance(layer, nn.Linear):
                last_linear = layer
                break
        if last_linear is None:
            return

        with torch.no_grad():
            for i in range(len(self.targets)):
                if data_min is not None and data_max is not None:
                    target_min, target_max = data_min, data_max
                else:
                    target_min, target_max = 0.0, 2.0

                mean_init = (target_min + target_max) / 2.0

                # Desired initial scale
                scale_init = (target_max - target_min) / 3.0  # ~0.67 for [0,2]
                log_scale_init = float(torch.log(torch.tensor(scale_init)))
                raw_scale_init = self._inv_sigmoid_box(
                    y=log_scale_init, a=self.min_log_scale, b=self.max_log_scale
                )

                # Desired initial beta around [1.5, 3.0]
                beta0 = 1.5 + 1.5 * torch.rand(())
                raw_shape_init = self._inv_sigmoid_box(
                    y=float(beta0), a=self.min_shape, b=self.max_shape
                )

                output_slice = slice(i * 3, (i + 1) * 3)
                nn.init.constant_(last_linear.weight[output_slice, :], 0.0)
                last_linear.bias[output_slice] = last_linear.bias.new_tensor(
                    [mean_init, raw_scale_init, raw_shape_init]
                )

    @property
    def output_names(self) -> list[str]:
        names = []
        for target in self.targets:
            names.extend([
                f"{self.model_name}_{target}",
                f"{self.model_name}_{target}_scale",
                f"{self.model_name}_{target}_shape",
            ])
        return names

    def _transform_params(self, raw_scale: torch.Tensor, raw_shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # NOTE: no hard clamp; use smooth boxed mappings instead
        scale = self._scale_from_raw(raw_scale)
        shape = self._shape_from_raw(raw_shape)
        return scale, shape

    def nan_loss(self, loss_tensor, targets, **kwargs):
        valid_mask = ~(torch.isnan(loss_tensor) | torch.isinf(loss_tensor))
        filtered = torch.where(valid_mask, loss_tensor, torch.zeros_like(loss_tensor))
        n = valid_mask.sum()
        if n > 0:
            return filtered.sum() / n
        print("[DEBUG] All losses invalid; setting loss to zero (nan_loss override)")
        return torch.tensor(0.0, device=loss_tensor.device, requires_grad=True)

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "Generalized normal regression tasks are supported only for global object level predictions."
            )

        preds = self.net(x, context)
        targets = self.get_targets(targets_dict)

        loss = None
        if targets is not None:
            eps = 1e-12
            # train-time stability knobs
            LOG_T_SOFT_CAP = 7.0 # cap log(|diff|/scale) so t <= ~e^7 ≈ 1096
            WINSOR_Q = 0.999 # clamp top 0.1% per-sample NLLs
            batch_losses = []

            for i in range(len(self.targets)):
                start = i * 3
                mean = preds[:, start]
                raw_scale = preds[:, start + 1]
                raw_shape = preds[:, start + 2]

                # Param transforms (boxed, smooth)
                scale, shape = self._transform_params(raw_scale, raw_shape)

                # Mask invalid targets
                target = targets[:, i]
                invalid = torch.isnan(target)
                valid = ~invalid
                target = torch.where(invalid, torch.zeros_like(target), target)

                # GN NLL: stable power; TRAIN uses soft tail cap
                diff = target - mean
                t = torch.abs(diff) / (scale + eps) + eps
                log_t = torch.log(t)
                if self.training:
                    log_t = torch.clamp(log_t, max=LOG_T_SOFT_CAP)
                shape_power = torch.exp(shape * log_t)

                nll = (
                    torch.log(2.0 * scale + eps)
                    + torch.lgamma(1.0 / (shape + eps))
                    - torch.log(shape + eps)
                    + shape_power
                )

                this_loss = nll[valid]

                # Optional pT reweighting (parity with MoG)
                if self.loss_reweighting and this_loss.numel() > 0:
                    try:
                        pt_truth = targets_dict[self.input_name]["ptFromTruthDressedWZJet"][valid] 
                        w = (pt_truth / (pt_truth.mean() + eps)).clamp_min(1e-3) ** self.gamma
                        this_loss = this_loss * w / (w.mean() + eps)
                    except Exception:
                        pass

                # TRAIN-ONLY robust reduction: winsorize extreme per-sample NLLs
                if self.training and this_loss.numel() >= 16:
                    q = torch.quantile(this_loss.detach(), WINSOR_Q)
                    this_loss = torch.clamp(this_loss, max=q)

                # Scalar batch NLL
                batch_nll = this_loss.mean() if this_loss.numel() > 0 else torch.tensor(0.0, device=preds.device)

                # soft preference around a healthy log-scale band (prevents α-collapse)
                log_scale = torch.log(scale + eps)
                lower = F.relu(self.log_scale_pref_min - log_scale) ** 2
                upper = F.relu(log_scale - self.log_scale_pref_max) ** 2
                scale_pref = (lower + upper).mean()

                # Base regularisation (keep beta freer by default)
                reg_term = torch.tensor(0.0, device=preds.device)
                if self.training and self.reg_penalty > 0:
                    reg_term = self.reg_penalty * (torch.log(scale + eps) ** 2).mean()
                    if self.reg_on_log_shape:
                        reg_term = reg_term + self.reg_penalty * (torch.log(shape + eps) ** 2).mean()

                # Adaptive multiplier (slow EMA to avoid batch-to-batch swings)
                if self.adaptive_regularization and this_loss.numel() > 0:
                    cur = batch_nll.detach()
                    if self._reg_scale_ema is None:
                        self._reg_scale_ema = cur
                    else:
                        self._reg_scale_ema = 0.99 * self._reg_scale_ema + 0.01 * cur
                    mult = self._reg_scale_ema.clamp(0.33, 3.0)
                else:
                    mult = torch.tensor(1.0, device=preds.device)

                batch_scale_pref = self.scale_pref_penalty * scale_pref * mult
                batch_reg = reg_term * mult

                # Final per-target batch scalar
                batch_total = batch_nll + batch_reg + batch_scale_pref

                if self.debug:
                    self.metrics = {
                        "gnr_loss": batch_total.detach(),
                        "gnr_nll": batch_nll.detach(),
                        "reg_term": batch_reg.detach(),
                        "scale_pref": (self.scale_pref_penalty * scale_pref).detach(),
                        "scale_mean": scale.mean().detach(),
                        "shape_mean": shape.mean().detach(),
                        "frac_small_scale": (scale < 0.01).float().mean().detach(),
                        "log_t_max": log_t.max().detach(),
                    }

                batch_losses.append(batch_total)

            # mean over targets
            loss = torch.stack(batch_losses).mean() * self.weight

        return preds, loss

    def run_inference(
        self, preds: torch.Tensor, labels: Tensors | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return means, scales, shapes after parameter transforms."""
        B = preds.shape[0]
        T = len(self.targets)
        params = preds.view(B, T, 3)

        means = params[..., 0]
        raw_scales = params[..., 1]
        raw_shapes = params[..., 2]

        scales = self._scale_from_raw(raw_scales)
        shapes = self._shape_from_raw(raw_shapes)

        if self.target_denominators is not None and labels is not None:
            for i in range(T):
                denom = labels[self.input_name][self.target_denominators[i]]
                means[:, i] *= denom
                scales[:, i] *= denom
        elif self.norm_params is not None:
            for i in range(T):
                means[:, i]  = means[:, i] * self.norm_params["std"][i] + self.norm_params["mean"][i]
                scales[:, i] = scales[:, i] * self.norm_params["std"][i]

        return means, scales, shapes

    def get_h5(self, preds: Tensor, labels: Tensors | None = None) -> np.ndarray:
        means, scales, shapes = self.run_inference(preds, labels)

        means_np = means.float().cpu().numpy()
        scales_np = scales.float().cpu().numpy()
        shapes_np = shapes.float().cpu().numpy()

        means_dtype = np.dtype([(f"{self.model_name}_{target}", "f4") for target in self.targets])
        scales_dtype = np.dtype([
            (f"{self.model_name}_{target}_scale", "f4") for target in self.targets
        ])
        shapes_dtype = np.dtype([
            (f"{self.model_name}_{target}_shape", "f4") for target in self.targets
        ])

        # Convert to structured arrays
        means_array = u2s(means_np, means_dtype)
        scales_array = u2s(scales_np, scales_dtype)
        shapes_array = u2s(shapes_np, shapes_dtype)

        return means_array, scales_array, shapes_array

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        means, scales, shapes = self.run_inference(preds, kwargs.get("labels"))
        outputs = []
        for i in range(len(self.targets)):
            outputs.append(means[:, i].squeeze())
            outputs.append(scales[:, i].squeeze())
            outputs.append(shapes[:, i].squeeze())
        return tuple(outputs)
