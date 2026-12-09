from pathlib import Path
import numpy as np


class NumpyPCA:
    def __init__(self, npz_path: str | Path) -> None:
        with np.load(npz_path) as data:
            self.components = data["components"]  # shape: (n_components, n_features)
            self.mean = data["mean"]  # shape: (n_features,)
            self.whiten = bool(data["whiten"])
            self.scale = np.sqrt(data["explained_variance"]) if self.whiten else None

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_centered = x - self.mean
        x_transformed = x_centered @ self.components.T
        if self.scale is not None:
            x_transformed /= self.scale
        return x_transformed
