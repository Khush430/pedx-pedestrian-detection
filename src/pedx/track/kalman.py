"""Kalman filter for constant-velocity box tracking.

The state is 8-dimensional — ``[cx, cy, a, h, vcx, vcy, va, vh]`` — where ``a`` is the aspect
ratio ``w / h`` and ``h`` is the box height. This parameterisation (from SORT/DeepSORT, and
used unchanged by ByteTrack) is chosen deliberately over ``[x1, y1, x2, y2]``:

* **Height is the natural scale variable for a pedestrian.** A walking person's height in
  pixels changes smoothly with distance, whereas corner coordinates change with both distance
  *and* pose, adding noise the filter would have to absorb.
* **Aspect ratio is nearly constant** for an upright person, so treating it as a slowly
  varying state with small process noise is well matched to reality.

Uncertainty is also scaled by height, which matters in a crowded scene containing both a
30 px distant figure and a 400 px near one: a fixed positional variance would be far too
loose for the former and far too tight for the latter.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg


class KalmanBoxFilter:
    """A constant-velocity Kalman filter over ``[cx, cy, a, h]`` observations."""

    #: Positional standard deviation as a fraction of box height.
    std_weight_position: float = 1.0 / 20
    #: Velocity standard deviation as a fraction of box height.
    std_weight_velocity: float = 1.0 / 160

    def __init__(self, dt: float = 1.0) -> None:
        ndim = 4

        # State transition: position += velocity * dt, velocity unchanged.
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # Observation: we measure position only, never velocity.
        self._update_mat = np.eye(ndim, 2 * ndim)

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Create a track state from a first detection ``[cx, cy, a, h]``.

        Initial velocity is zero with *large* uncertainty: a new track's direction of travel
        is genuinely unknown, and encoding that honestly lets the first few associations
        correct it quickly instead of fighting an overconfident prior.
        """
        mean = np.r_[measurement, np.zeros(4)]

        height = measurement[3]
        std = np.array(
            [
                2 * self.std_weight_position * height,
                2 * self.std_weight_position * height,
                1e-2,  # aspect ratio is tightly constrained
                2 * self.std_weight_position * height,
                10 * self.std_weight_velocity * height,
                10 * self.std_weight_velocity * height,
                1e-5,  # aspect ratio barely changes
                10 * self.std_weight_velocity * height,
            ]
        )
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Advance the state one time step."""
        height = mean[3]
        std_pos = np.array(
            [
                self.std_weight_position * height,
                self.std_weight_position * height,
                1e-2,
                self.std_weight_position * height,
            ]
        )
        std_vel = np.array(
            [
                self.std_weight_velocity * height,
                self.std_weight_velocity * height,
                1e-5,
                self.std_weight_velocity * height,
            ]
        )
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map the state distribution into measurement space."""
        height = mean[3]
        std = np.array(
            [
                self.std_weight_position * height,
                self.std_weight_position * height,
                1e-1,
                self.std_weight_position * height,
            ]
        )
        innovation_cov = np.diag(np.square(std))

        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T
        return projected_mean, projected_cov + innovation_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Correct the state with an observed ``[cx, cy, a, h]``.

        The Kalman gain is obtained by Cholesky solve rather than by inverting the
        innovation covariance: it is both faster and numerically stabler, which matters
        because a near-singular covariance is common for a track that has been coasting
        through an occlusion without measurements.
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            (covariance @ self._update_mat.T).T,
            check_finite=False,
        ).T

        innovation = measurement - projected_mean
        new_mean = mean + innovation @ kalman_gain.T
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        """Squared Mahalanobis distance from the state to each measurement.

        Used to reject associations that are geometrically implausible regardless of IoU.
        In a dense crowd, two different people can sit at high IoU, and motion consistency
        is the only remaining signal that separates them.
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        if only_position:
            projected_mean = projected_mean[:2]
            projected_cov = projected_cov[:2, :2]
            measurements = measurements[:, :2]

        cholesky_factor = np.linalg.cholesky(projected_cov)
        d = measurements - projected_mean
        z = scipy.linalg.solve_triangular(
            cholesky_factor, d.T, lower=True, check_finite=False, overwrite_b=True
        )
        return np.sum(z * z, axis=0)


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    """``[x1, y1, x2, y2]`` -> ``[cx, cy, aspect, height]``, the filter's observation space."""
    box = np.asarray(box, dtype=np.float64)
    w = max(box[2] - box[0], 1e-6)
    h = max(box[3] - box[1], 1e-6)
    return np.array([box[0] + w / 2.0, box[1] + h / 2.0, w / h, h])


def xyah_to_xyxy(state: np.ndarray) -> np.ndarray:
    """``[cx, cy, aspect, height]`` -> ``[x1, y1, x2, y2]``."""
    state = np.asarray(state, dtype=np.float64)
    h = max(state[3], 1e-6)
    w = max(state[2] * h, 1e-6)
    return np.array(
        [state[0] - w / 2.0, state[1] - h / 2.0, state[0] + w / 2.0, state[1] + h / 2.0]
    )
