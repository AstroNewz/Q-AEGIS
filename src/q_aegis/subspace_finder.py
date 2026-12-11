"""Product SU(2) frames for coherence retention during a calibrated idle."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .noise_models import Calibration, local_contractions


_PAULI = np.asarray([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


@dataclass(frozen=True)
class FrameFit:
    rotvec: NDArray[np.float64]
    converged: bool


def frame_unitaries(rotvec: NDArray) -> NDArray:
    """Exponentiate -i (r · sigma)/2 for each local rotation vector."""
    angles = np.linalg.norm(rotvec, axis=-1)[..., None, None]
    generators = np.einsum("...a,abc->...bc", rotvec, _PAULI)
    return np.cos(angles / 2) * np.eye(2) - 0.5j * np.sinc(angles / (2 * np.pi)) * generators


def plane_survival(rotvec: NDArray, contractions: NDArray) -> NDArray:
    """Mean input-output Pauli overlap on the encoded logical X and Y axes."""
    axes = Rotation.from_rotvec(rotvec).as_matrix()[..., :2]
    return 0.5 * np.einsum("qa,qab,qab->q", contractions, axes, axes)


def optimize_frames(calibration: Calibration) -> FrameFit:
    contractions = local_contractions(calibration)
    start = np.zeros_like(contractions)
    # A Y-axis tilt leaves logical Y fixed when either physical longitudinal plane is optimal.
    start[:, 1] = 0.35

    def objective(vector: NDArray) -> float:
        return -float(plane_survival(vector.reshape(start.shape), contractions).mean())

    result = minimize(objective, start.ravel(), method="BFGS", options={"gtol": 1e-8})
    if result.fun > objective(np.zeros(start.size)):
        return FrameFit(np.zeros_like(start), False)
    return FrameFit(result.x.reshape(start.shape), bool(result.success))
