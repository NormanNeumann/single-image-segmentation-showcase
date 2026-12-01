import cv2
import numpy as np
from sklearn.cluster import KMeans
from config import CONTEXT_RADIUS_FRACTION, K, POSITION_WEIGHT, RANDOM_STATE


def cluster_neighborhoods(labels, radius, random_state):
    """Cluster local appearance frequencies pooled at fine and coarse scales."""
    if not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("context radius must be a nonnegative integer")
    if radius == 0:
        return labels
    features = neighborhood_features(labels, radius)
    ids = KMeans(n_clusters=K, random_state=random_state).fit_predict(features)
    return ids.reshape(labels.shape).astype(np.uint8)


def neighborhood_features(labels, radius, appearance_count=K):
    """Return one fine/coarse frequency vector per feature-grid position."""
    h, w = labels.shape
    one_hot = np.eye(appearance_count, dtype=np.float32)[labels]
    pooled = []
    for r in (max(1, radius // 3), radius):
        size = 2 * r + 1
        histogram = cv2.blur(one_hot, (size, size), borderType=cv2.BORDER_REFLECT_101)
        pooled.append(histogram.reshape(h * w, appearance_count))
    return np.column_stack(pooled)

def cluster_pixels(fmap, output_size, position_weight=POSITION_WEIGHT, random_state=RANDOM_STATE,
                   context_radius=None):
    """Group appearances, then cluster neighborhood histograms before label upsampling."""
    if not np.isfinite(position_weight) or position_weight < 0:
        raise ValueError("position_weight must be finite and nonnegative")

    channels, h, w = fmap.shape
    if context_radius is None:
        context_radius = round(min(h, w) * CONTEXT_RADIUS_FRACTION)
    features = fmap.reshape(channels, -1).T
    if position_weight > 0:
        # RMS distance from the feature mean keeps the weight in relative units.
        spread = np.sqrt(fmap.var(axis=(1, 2)).sum())
        scale = position_weight * spread
        x = np.linspace(0, scale, w, dtype=fmap.dtype)
        y = np.linspace(0, scale, h, dtype=fmap.dtype)
        features = np.column_stack((features, np.tile(x, h), np.repeat(y, w)))

    km = KMeans(n_clusters=K, random_state=random_state).fit(features)
    labels = km.labels_.reshape(h, w).astype(np.uint8)
    labels = cluster_neighborhoods(labels, context_radius, random_state)
    return cv2.resize(labels, output_size, interpolation=cv2.INTER_NEAREST)
