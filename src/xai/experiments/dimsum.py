import itertools

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class ReplicateNormalizer(BaseEstimator, TransformerMixin):
    """
    Aligns replicate measurements by minimizing squared deviations from the mean.

    This transformer implements the DiMSum normalization procedure, fitting scale and shift
    parameters for each replicate to minimize differences between replicates for the same variant.
    Optionally centers wild-type measurements at zero.

    Parameters
    ----------
    center_wt : bool, default=True
        Whether to center wild-type values at zero.

    Attributes
    ----------
    scale_ : ndarray of shape (n_replicates,)
        Scale factor for each replicate.
    shift_ : ndarray of shape (n_replicates,)
        Shift value for each replicate.
    """

    def __init__(self, center_wt=True, anchor_replicate: int | None = 0):
        self.center_wt = center_wt
        self.anchor_replicate = anchor_replicate

    @property
    def params(self):
        check_is_fitted(self, ["scale_", "shift_"])
        return {
            "scale_": self.scale_,
            "shift_": self.shift_,
        }

    def fit(self, X, y=None, wt_mask=None):
        """
        Fit the scale and shift parameters for each replicate.

        Parameters
        ----------
        X : array-like of shape (n_variants, n_replicates)
            Fitness scores for each variant (rows) and replicate (columns).
        y : None
            Ignored. Kept for sklearn API compatibility.
        wt_mask : array-like of shape (n_variants,), default=None
            Boolean mask identifying wild-type variants.

        Returns
        -------
        self : object
            Returns self.
        """
        X = np.asarray(X)
        n_variants, n_replicates = X.shape

        # Define objective function to minimize squared deviations from the mean
        target_mean = np.mean(X, axis=1, keepdims=True)

        def objective(params):
            scales = params[:n_replicates]
            shifts = params[n_replicates:]
            transformed = X * scales + shifts
            return np.sum((transformed - target_mean) ** 2)

        # Initial parameters: all scales=1, all shifts=0
        initial_params = np.concatenate([np.ones(n_replicates), np.zeros(n_replicates)])

        # Optimize to find best scale and shift values (enforcing positive scales)
        original_value = objective(initial_params)
        result = minimize(
            objective,
            initial_params,
            method="L-BFGS-B",
            bounds=[(0.1, None)] * n_replicates + [(None, None)] * n_replicates,
        )
        new_value = objective(result.x)

        if new_value > original_value:
            raise ValueError("Optimization failed to improve the objective function.")

        # Extract optimized parameters
        self.scale_ = result.x[:n_replicates]
        self.shift_ = result.x[n_replicates:]
        self.original_objective_value_ = original_value
        self.new_objective_value_ = new_value

        # Normalize scales to anchor replicate if specified
        if self.anchor_replicate is not None:
            self.scale_ = self.scale_ / self.scale_[self.anchor_replicate]

        # Center wild-type at zero if requested
        if self.center_wt and wt_mask is not None and np.any(wt_mask):
            transformed = self.transform(X)
            wt_mean = np.mean(transformed[wt_mask])
            self.shift_ -= wt_mean

        return self

    def transform(self, X):
        """
        Apply the learned normalization to fitness data.

        Parameters
        ----------
        X : array-like of shape (n_variants, n_replicates)
            Fitness scores to normalize.

        Returns
        -------
        X_normalized : ndarray of shape (n_variants, n_replicates)
            Normalized fitness scores.
        """
        check_is_fitted(self, ["scale_", "shift_"])
        X = np.asarray(X)
        return X * self.scale_ + self.shift_

    def fit_transform(self, X, y=None, wt_mask=None, **fit_params):
        """
        Fit to data, then transform it.

        Parameters
        ----------
        X : array-like of shape (n_variants, n_replicates)
            Fitness scores for each variant and replicate.
        y : None
            Ignored.
        wt_mask : array-like of shape (n_variants,), default=None
            Boolean mask identifying wild-type variants.

        Returns
        -------
        X_normalized : ndarray of shape (n_variants, n_replicates)
            Normalized fitness scores.
        """
        return self.fit(X, y, wt_mask=wt_mask).transform(X)

    def transform_single(self, fitness_raw: float, replica_idx: int):
        return fitness_raw * self.scale_[replica_idx] + self.shift_[replica_idx]

