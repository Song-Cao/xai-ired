import itertools
from typing import Literal

import numpy as np
from jaxtyping import Bool, Float, Int
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from tqdm.auto import tqdm


class ReplicateNormalizer(BaseEstimator, TransformerMixin):
    """Aligns replicate measurements by minimizing squared deviations from the mean.

    This transformer implements the DiMSum normalization procedure, fitting scale and shift
    parameters for each replicate to minimize differences between replicates for the same variant.
    Optionally centers wild-type measurements at zero.

    Args:
        center_wt: Whether to center wild-type values at zero.
        anchor_replicate: Index of replicate to use as anchor for scaling. If None, no anchoring is performed.

    Attributes:
        scale_: Scale factor for each replicate.
        shift_: Shift value for each replicate.
    """

    def __init__(
        self,
        center_wt: bool = True,
        anchor_replicate: int | None = 0,
        random_state: int | None = None,
    ):
        self.center_wt = center_wt
        self.anchor_replicate = anchor_replicate
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    @property
    def params(self) -> dict[str, np.ndarray]:
        """Returns the fitted scale and shift parameters.

        Returns:
            dict: Dictionary containing scale_ and shift_ parameters.
        """
        check_is_fitted(self, ["scale_", "shift_"])
        return {
            "scale_": self.scale_,
            "shift_": self.shift_,
        }

    def get_params(self, deep: bool = False):
        """Get parameters for this estimator.

        Args:
            deep: Unused.
        """
        return self.params

    def fit(
        self,
        X: Float[ArrayLike, "N R"],
        y: None = None,
        wt_mask: Bool[ArrayLike, "N"] | None = None,
    ) -> "ReplicateNormalizer":
        """Fit the scale and shift parameters for each replicate.

        Args:
            X: Fitness scores for each variant (rows) and replicate (columns).
            y: Ignored. Kept for sklearn API compatibility.
            wt_mask: Boolean mask identifying wild-type variants.

        Returns:
            self: Returns self.
        """
        X = np.asarray(X)
        _N, _R = X.shape  # N = number of variants, R = number of replicates

        # Define objective function to minimize squared deviations from the mean
        target_mean = np.mean(X, axis=1, keepdims=True)

        def objective(params):
            scales = params[:_R]
            shifts = params[_R:]
            transformed = X * scales + shifts
            return np.sum((transformed - target_mean) ** 2)

        # Initial parameters: all scales=1, all shifts=0
        initial_params = np.concatenate(
            [
                self.rng.normal(loc=1.0, scale=0.1, size=_R).clip(0.2, 5.0),
                self.rng.lognormal(size=_R) * 0.1,
            ]
        )

        # Optimize to find best scale and shift values (enforcing positive scales)
        original_value = objective(initial_params)
        result = minimize(
            objective,
            initial_params,
            method="L-BFGS-B",
            bounds=[(0.1, None)] * _R + [(None, None)] * _R,
        )
        new_value = objective(result.x)

        if new_value > original_value:
            raise ValueError("Optimization failed to improve the objective function.")

        # Extract optimized parameters
        self.scale_ = result.x[:_R]
        self.shift_ = result.x[_R:]
        self.original_objective_value_ = original_value
        self.new_objective_value_ = new_value

        # Normalize scales to anchor replicate if specified
        if self.anchor_replicate is not None:
            self.scale_ = self.scale_ / self.scale_[self.anchor_replicate]

        # Center wild-type at zero if requested
        if self.center_wt and wt_mask is not None and np.any(wt_mask):
            wt_fitness_norm = X[wt_mask] * self.scale_ + self.shift_
            self.shift_ -= wt_fitness_norm.mean()

        return self

    def transform(self, X: Float[ArrayLike, "N R"]) -> Float[np.ndarray, "N R"]:
        """Apply the learned normalization to fitness data.

        Args:
            X: Fitness scores to normalize.

        Returns:
            ndarray: Normalized fitness scores.
        """
        check_is_fitted(self, ["scale_", "shift_"])
        X = np.asarray(X)
        return X * self.scale_ + self.shift_

    def fit_transform(
        self,
        X: Float[ArrayLike, "N R"],
        y: None = None,
        wt_mask: Bool[ArrayLike, "N"] | None = None,
        **fit_params,
    ) -> Float[np.ndarray, "N R"]:
        """Fit to data, then transform it.

        Args:
            X: Fitness scores for each variant and replicate.
            y: Ignored.
            wt_mask: Boolean mask identifying wild-type variants.

        Returns:
            ndarray: Normalized fitness scores.
        """
        return self.fit(X, y, wt_mask=wt_mask).transform(X)

    def transform_single(self, fitness_raw: float, replica_idx: int) -> float:
        """Transform a single fitness value for a specific replicate.

        Args:
            fitness_raw: Raw fitness value to transform.
            replica_idx: Index of the replicate to use for transformation.

        Returns:
            float: Transformed fitness value.
        """
        return fitness_raw * self.scale_[replica_idx] + self.shift_[replica_idx]


class DimsumErrorModel(BaseEstimator):
    """Fits a DiMSum error model to estimate variance in fitness measurements.

    This estimator models the error variance in fitness measurements based on input and output
    counts, optimizing parameters to match observed variance between replicates. Optionally
    performs bootstrap estimation to improve parameter stability.

    Args:
        n_bootstraps: Number of bootstrap iterations for parameter estimation. If 0,
            no bootstrapping is performed.
        n_samples_per_bootstrap: Number of samples to use in each bootstrap.
        random_state: Random seed for reproducibility.

    Attributes:
        params_: Dict containing fitted parameters for each replicate.
        traces_: Dict containing bootstrap traces for each parameter (if bootstrapping enabled).
    """

    def __init__(
        self,
        n_bootstraps: int = 100,
        n_samples_per_bootstrap: int = 10_000,
        random_state: int | None = None,
        input_regularization: float = 0.0,
        output_regularization: float = 0.0,
        replicate_error_lower_bound: float = 1e-4,
        optimizer: Literal["trust-constr", "BFGS", "L-BFGS-B"] = "trust-constr",
    ):
        self.n_bootstraps = n_bootstraps
        self.n_samples_per_bootstrap = n_samples_per_bootstrap
        self.random_state = random_state
        self.input_regularization = input_regularization
        self.output_regularization = output_regularization
        self.optimizer = optimizer
        self.rng = np.random.default_rng(random_state)
        self.replicate_error_lower_bound = replicate_error_lower_bound

    def check_is_fitted(self):
        """Verify that the model has been fitted."""
        check_is_fitted(self, ["params_"])

    def _optimize_params(
        self,
        fitness_matrix: Float[ArrayLike, "N R"],
        input_counts: Float[ArrayLike, "N R"],
        output_counts: Float[ArrayLike, "N R"],
        variant_weights: Float[ArrayLike, "N"],
        replicate_subsets: list[tuple[int, ...]],
        input_regularization: float,
        output_regularization: float,
        optimizer: Literal["trust-constr", "L-BFGS-B"],
    ) -> Float[np.ndarray, "3 R"]:
        """Optimize error model parameters for given data.

        Args:
            fitness_matrix: Array of fitness measurements, shape (n_variants, n_replicates).
            input_counts: Array of input gate counts, shape (n_variants, n_replicates).
            output_counts: Array of output gate counts, shape (n_variants, n_replicates).
            variant_weights: Array of weights for each variant, shape (n_variants,).
            replicate_subsets: List of tuple combinations of replicate indices.

        Returns:
            Array of optimized parameters, shape (3, R).
        """
        _N, _R = (
            fitness_matrix.shape
        )  # N = number of variants, R = number of replicates

        def loss_function(theta: Float[ArrayLike, "3*R"]):
            """Calculate loss for given parameter values."""
            input_scale, output_scale, additive_term = theta.reshape(3, _R)

            subset_losses = []
            regularization_losses = []
            for subset in replicate_subsets:
                subset_indices = np.array(subset)
                # Calculate empirical variance across replicates in this subset
                empirical_variance = fitness_matrix[:, subset_indices].var(
                    axis=1, ddof=1
                )  # (N)

                # Calculate predicted variance using error model
                predicted_variance = (
                    input_scale[subset_indices] / input_counts[:, subset_indices]
                    + output_scale[subset_indices] / output_counts[:, subset_indices]
                    + additive_term[subset_indices]
                ).mean(axis=1)  # (N)

                # Weighted squared residuals
                squared_residuals = (
                    empirical_variance - predicted_variance
                ) ** 2  # (N)
                # Larger subsets get more weight
                subset_losses.append(
                    len(subset_indices) ** 2
                    * np.mean(variant_weights * squared_residuals)
                )

            # Regularization to keep scale parameters similar within each type
            regularization_losses.append(
                input_regularization * np.sum(np.abs(input_scale - input_scale.mean()))
            )
            regularization_losses.append(
                output_regularization
                * np.sum(np.abs(output_scale - output_scale.mean()))
            )

            return np.sum(subset_losses) + np.sum(regularization_losses)

        # Initial parameter guesses and bounds
        noise = self.rng.lognormal(size=(3, _R))
        initial_parameters = np.r_[
            (np.ones(_R) + 5 * noise[0]).clip(1.0, 100.0),  # input scale
            (np.ones(_R) + 5 * noise[1]).clip(1.0, 100.0),  # output scale
            (np.zeros(_R) + 0.1 * noise[2]).clip(0.0, 100.0),  # additive term
        ]
        parameter_bounds = (
            [(1.0, 100.0)] * (2 * _R)  # scale bounds for input and output
            + [(self.replicate_error_lower_bound, 100.0)] * _R  # error bounds
        )

        # Optimize parameters
        summary = {}
        try:
            solution = minimize(
                loss_function,
                initial_parameters,
                bounds=parameter_bounds,
                method=optimizer,
            )
            summary |= {
                "method": optimizer,
                "success": solution.success,
                "message": solution.message,
                "nit": solution.nit,
                "nfev": solution.nfev,
                "initial_value": loss_function(initial_parameters),
                "final_value": solution.fun,
                "initial_params": initial_parameters,
            }

            if not solution.success:
                raise ValueError(f"Optimization failed: {solution.message}")

        except ValueError:
            # ... fallback optimization
            solution = minimize(
                loss_function,
                initial_parameters,
                bounds=parameter_bounds,
                method="L-BFGS-B",
            )
            summary |= {
                "value": solution.fun,
                "method": "L-BFGS-B",
                "success": solution.success,
                "message": solution.message,
                "nit": solution.nit,
                "nfev": solution.nfev,
                "x": solution.x,
                "initial_value": loss_function(initial_parameters),
                "initial_params": initial_parameters,
            }

        if not solution.success:
            raise ValueError(f"Optimization failed: {solution.message}")

        # Extract fitted parameters
        params = solution.x.reshape(3, _R)

        return params, summary

    def fit(
        self,
        fitness_matrix: Float[ArrayLike, "N R"],
        input_counts: Float[ArrayLike, "N R"],
        output_counts: Float[ArrayLike, "N R"],
        nham: Int[ArrayLike, "N"],
        wt_mask: Bool[ArrayLike, "N"] | None = None,
    ):
        """Fit DiMSum error model parameters.

        Args:
            fitness_matrix: Array of fitness measurements, shape (n_variants, n_replicates).
            input_counts: Array of input gate counts, shape (n_variants, n_replicates).
            output_counts: Array of output gate counts, shape (n_variants, n_replicates).
            variant_weights: Array of weights for each variant, shape (n_variants,).
            wt_mask: Boolean mask identifying wild-type variants.
            nham: Array of Hamming distances, shape (n_variants,).

        Returns:
            self: The fitted estimator.
        """
        # TODO: Potentially correct inverse count terms based on fitness normalization factors (https://github.com/lehner-lab/DiMSum/blob/ed9b448bdf4c9ff886867f6436d643d48b6060ad/R/dimsum__fit_error_model_bootstrap.R#L60-L63)

        _N, _R = (
            fitness_matrix.shape
        )  # N = number of variants, R = number of replicates

        # Calculate variant weights for optimization
        poisson_variance = (1.0 / input_counts) + (
            1.0 / output_counts
        )  # assumes fitness score is log-enrichment
        # ... add wild type component if wt_mask is provided
        if wt_mask is not None and np.any(wt_mask):
            # ... assumes fitness scores are measured v.s. wild type
            poisson_variance[~wt_mask] = (1.0 / input_counts[wt_mask]) + (
                1.0 / output_counts[wt_mask]
            )
        mean_count_based_variance = (poisson_variance**2).mean(axis=1)

        hamming_distance_counts = np.unique(nham, return_counts=True)[1]
        distance_divisor = np.sqrt(
            np.maximum(hamming_distance_counts[nham], np.sqrt(_N))
        )

        # ... combine to get per-variant weighting factors
        per_variant_weight = (1.0 / mean_count_based_variance / distance_divisor).clip(
            0.1, 10.0
        )

        # Generate all subsets of replicates of size 2 or more
        replicate_subsets = [
            s for k in range(2, _R + 1) for s in itertools.combinations(range(_R), k)
        ]

        if self.n_bootstraps > 0:
            # Fit parameters with bootstrapping
            self._bootstrap_optimize_params(
                fitness_matrix,
                input_counts,
                output_counts,
                per_variant_weight,
                replicate_subsets,
                _N,
            )
        else:
            # Fit parameters without bootstrapping
            self.params_, self.summary_ = self._optimize_params(
                fitness_matrix,
                input_counts,
                output_counts,
                per_variant_weight,
                replicate_subsets,
                self.input_regularization,
                self.output_regularization,
                optimizer=self.optimizer,
            )
            self.summary_per_bootstrap_ = None

        return self

    def _bootstrap_optimize_params(
        self,
        fitness_matrix,
        input_counts,
        output_counts,
        inverse_weighted_variance,
        replicate_subsets,
        n_variants,
    ):
        """Perform bootstrap estimation of parameters.

        Args:
            fitness_matrix: Array of fitness measurements.
            input_counts: Array of input gate counts.
            output_counts: Array of output gate counts.
            inverse_weighted_variance: Weights for each variant.
            replicate_subsets: List of replicate subset combinations.
            n_variants: Number of variants.
        """
        _B, _N, _R = self.n_bootstraps, *fitness_matrix.shape

        self.params_per_bootstrap_ = np.empty(
            (_B, 3, _R), dtype=np.float64
        )  # (B, 3, R)
        self.summary_per_bootstrap_ = np.empty(_B, dtype=dict)
        for b in tqdm(
            range(self.n_bootstraps),
            desc="Bootstrapping",
            total=self.n_bootstraps,
            leave=False,
        ):
            # Resample indices with replacement
            bootstrap_indices = self.rng.choice(
                n_variants,
                size=min(self.n_samples_per_bootstrap, n_variants),
                replace=True,
            )

            # Get bootstrapped data
            bootstrap_fitness = fitness_matrix[bootstrap_indices]
            bootstrap_input_counts = input_counts[bootstrap_indices]
            bootstrap_output_counts = output_counts[bootstrap_indices]
            bootstrap_weights = inverse_weighted_variance[bootstrap_indices]

            # Fit model on bootstrapped data
            bootstrap_params, bootstrap_summary = self._optimize_params(
                bootstrap_fitness,
                bootstrap_input_counts,
                bootstrap_output_counts,
                bootstrap_weights,
                replicate_subsets,
                self.input_regularization,
                self.output_regularization,
                optimizer=self.optimizer,
            )
            # Store bootstrap results
            self.params_per_bootstrap_[b] = bootstrap_params
            self.summary_per_bootstrap_[b] = bootstrap_summary
        # Update parameters with bootstrap mean
        self.params_ = np.mean(self.params_per_bootstrap_, axis=0)

    def predict_single_replicate(
        self,
        input_counts: Float[ArrayLike, "N"],
        output_counts: Float[ArrayLike, "N"],
        replicate_idx: int,
    ) -> Float[np.ndarray, "N"]:
        """Predict fitness standard deviation for variants from replicate `replicate_idx`.

        Args:
            input_counts: Input gate counts.
            output_counts: Output gate counts.
            replicate_idx: Index of the replicate to predict fitness standard deviation for.
        """
        self.check_is_fitted()
        input_scale, output_scale, additive_term = self.params_[:, replicate_idx]
        return np.sqrt(
            input_scale / input_counts + output_scale / output_counts + additive_term
        )

    def predict(
        self,
        input_counts: Float[ArrayLike, "N R"],
        output_counts: Float[ArrayLike, "N R"],
    ) -> Float[np.ndarray, "N R"]:
        """Predict fitness standard deviation for each variant and replicate.

        Args:
            input_counts: Input gate counts per replicate, shape (n_variants, n_replicates).
            output_counts: Output gate counts per replicate, shape (n_variants, n_replicates).

        Returns:
            Predicted error variance for each variant and replicate, shape (n_variants, n_replicates).
        """
        self.check_is_fitted()
        input_scale, output_scale, additive_term = self.params_
        return np.sqrt(
            input_scale / input_counts + output_scale / output_counts + additive_term
        )

    def get_params(self, deep: bool = False):
        """Get parameters for this estimator.

        Args:
            deep: Unused.

        Returns:
            Dictionary mapping parameter names to their values.
        """
        return {
            "input_scale": self.params_[0],
            "output_scale": self.params_[1],
            "additive_term": self.params_[2],
        }
