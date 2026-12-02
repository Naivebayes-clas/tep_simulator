"""PCA reconstruction error — classic TEP baseline."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class PCABaseline:
    def __init__(self, n_components: int = 10):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)
        self.threshold = None

    def fit(self, X: np.ndarray):
        self.scaler.fit(X)
        Xs = self.scaler.transform(X)
        self.pca.fit(Xs)
        err = self._recon_err(Xs)
        self.threshold = float(np.percentile(err, 99))
        return self

    def _recon_err(self, Xs: np.ndarray) -> np.ndarray:
        Xr = self.pca.inverse_transform(self.pca.transform(Xs))
        return np.mean((Xs - Xr) ** 2, axis=1)

    def predict_anomaly(self, X: np.ndarray) -> np.ndarray:
        return (self.scores(X) > self.threshold).astype(int)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return self._recon_err(self.scaler.transform(X))   
