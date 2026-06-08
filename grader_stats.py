import numpy as np
from typing import Dict, Tuple

class ColorStatisticsExtractor:
    """
    Extracts statistical parameters (means, covariance, thresholds) from LAB color space
    images to compute Monge-Kantorovich Linear transfer parameters.
    """
    SKIN_A_CENTER = 16.0
    SKIN_A_SPREAD = 8.0
    SKIN_B_CENTER = 20.0
    SKIN_B_SPREAD = 10.0
    SKIN_RATIO_THRESHOLD = 0.15
    SHADOW_PERCENTILE = 20
    HIGHLIGHT_PERCENTILE = 80
    MKL_VARIANCE_FLOOR = 5.0
    CHROMA_SHIFT_CAP_SKIN = 8.0
    CHROMA_SHIFT_CAP_DEFAULT = 15.0

    def __init__(self):
        """
        Initializes the extractor.
        """
        pass

    @staticmethod
    def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        """
        Evaluate smooth cubic interpolation mask weight.
        """
        t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
        return t * t * (3 - 2 * t)

    def _get_adaptive_thresholds(self, L: np.ndarray, shadow_percentile=None, highlight_percentile=None) -> Tuple[float, float]:
        """
        Compute exposure-aware adaptive luminance thresholds based on percentiles.
        """
        sp = shadow_percentile if shadow_percentile is not None else self.SHADOW_PERCENTILE
        hp = highlight_percentile if highlight_percentile is not None else self.HIGHLIGHT_PERCENTILE
        L_flat = L.flatten()
        shadow_thresh = float(np.clip(np.percentile(L_flat, sp) / 100.0, 0.15, 0.45))
        highlight_thresh = float(np.clip(np.percentile(L_flat, hp) / 100.0, 0.55, 0.85))
        return shadow_thresh, highlight_thresh

    def _compute_zone_weights(self, L: np.ndarray, shadow_thresh: float = 0.4, highlight_thresh: float = 0.6) -> Dict[str, np.ndarray]:
        """
        Compute luminance-based zone weight masks for shadows, midtones, and highlights.
        """
        norm_L = np.clip(L / 100.0, 0, 1)
        gap = highlight_thresh - shadow_thresh
        hw = min(0.1, gap * 0.4)
        weights = {
            'shadows':    1.0 - self.smoothstep(shadow_thresh - hw, shadow_thresh + hw, norm_L),
            'highlights': self.smoothstep(highlight_thresh - hw, highlight_thresh + hw, norm_L),
        }
        weights['midtones'] = np.clip(1.0 - weights['shadows'] - weights['highlights'], 0, 1)
        return weights

    def _compute_skin_weights(self, lab_flat: np.ndarray, skin_a_center=None, skin_a_spread=None, skin_b_center=None, skin_b_spread=None) -> np.ndarray:
        """
        Extract skin tone probability weight array based on chrominance bounds.
        """
        a_c = skin_a_center if skin_a_center is not None else self.SKIN_A_CENTER
        a_s = skin_a_spread if skin_a_spread is not None else self.SKIN_A_SPREAD
        b_c = skin_b_center if skin_b_center is not None else self.SKIN_B_CENTER
        b_s = skin_b_spread if skin_b_spread is not None else self.SKIN_B_SPREAD
        a, b = lab_flat[:, 1], lab_flat[:, 2]
        dist2 = ((a - a_c) / a_s) ** 2 + ((b - b_c) / b_s) ** 2
        return np.clip(np.exp(-0.5 * dist2), 0.0, 1.0)

    def _detect_skin_ratio(self, lab_flat: np.ndarray, **kwargs) -> float:
        """
        Determine the ratio of pixels matching general skin tone thresholds.
        """
        a_c, a_s, b_c, b_s = self._get_skin_params(kwargs)
        skin_w = self._compute_skin_weights(lab_flat, a_c, a_s, b_c, b_s)
        return float(np.mean(skin_w > 0.15))

    def _weighted_cov(self, data: np.ndarray, weights: np.ndarray, means: np.ndarray, sum_weights: float) -> np.ndarray:
        """
        Compute the weighted covariance matrix of data.
        """
        diff = data - means
        return (diff.T * weights) @ diff / sum_weights

    def _regularize_cov(self, cov: np.ndarray, lam: float = 0.02) -> np.ndarray:
        """
        Regularize a covariance matrix using small scale identity addition.
        """
        scale = np.trace(cov) / cov.shape[0]
        return (1.0 - lam) * cov + lam * scale * np.eye(cov.shape[0])

    def _zone_covariance(self, lab_flat: np.ndarray, flat_w: np.ndarray, means_raw: np.ndarray, sum_w: float, skin_pixel_w: np.ndarray, skin_ratio: float, lam: float = 0.02, skin_suppression: float = 0.7, skin_threshold: float = 0.15) -> np.ndarray:
        """
        Calculate covariance structure in the zone with skin tone adjustment.
        """
        if skin_ratio > skin_threshold:
            skin_suppression_val = 1.0 - skin_suppression * skin_pixel_w
            adjusted_w = flat_w * skin_suppression_val
            adjusted_sum = float(np.sum(adjusted_w))
            cov = self._weighted_cov(lab_flat, adjusted_w, means_raw, adjusted_sum) if adjusted_sum > 1e-6 else self._weighted_cov(lab_flat, flat_w, means_raw, sum_w)
        else:
            cov = self._weighted_cov(lab_flat, flat_w, means_raw, sum_w)
        return self._regularize_cov(cov, lam)

    def _degenerate_zone_stats(self) -> Dict:
        """
        Generate default fallback statistic structures for inactive zones.
        """
        return {
            'means': np.array([50.0, 0.0, 0.0]), 'cov': np.eye(3),
            'l_std': 1.0, 'sum_w': 0.0, 'skin_ratio': 0.0
        }

    def _get_skin_params(self, kwargs: dict) -> Tuple[float, float, float, float]:
        """
        Retrieve skin chrominance center and spread bounds.
        """
        a_c = kwargs.get('skin_a_center', self.SKIN_A_CENTER)
        a_s = kwargs.get('skin_a_spread', self.SKIN_A_SPREAD)
        b_c = kwargs.get('skin_b_center', self.SKIN_B_CENTER)
        b_s = kwargs.get('skin_b_spread', self.SKIN_B_SPREAD)
        return a_c, a_s, b_c, b_s

    def _compute_single_zone_stat(self, lab_flat: np.ndarray, weight: np.ndarray, **kwargs) -> Dict:
        """
        Compute mean, standard deviation, and covariance metrics of a single zone.
        """
        flat_w = weight.flatten().astype(np.float64)
        sum_w = float(np.sum(flat_w))
        if sum_w < 1e-6:
            return self._degenerate_zone_stats()
        means_raw = np.sum(lab_flat * flat_w[:, np.newaxis], axis=0) / sum_w
        skin_pixel_w = self._compute_skin_weights(lab_flat, *self._get_skin_params(kwargs))
        skin_ratio = float(np.mean(skin_pixel_w > 0.15))
        damp_skin = kwargs.get('chroma_damp_skin', 0.70)
        damp_def = kwargs.get('chroma_damp_default', 0.85)
        s_threshold = kwargs.get('skin_ratio_threshold', self.SKIN_RATIO_THRESHOLD)
        chroma_damp = damp_skin if skin_ratio > s_threshold else damp_def
        means = means_raw * np.array([1.0, chroma_damp, chroma_damp])
        cov = self._zone_covariance(lab_flat, flat_w, means_raw, sum_w, skin_pixel_w, skin_ratio, kwargs.get('mkl_regularization', 0.02), kwargs.get('skin_suppression_factor', 0.7), s_threshold)
        l_std = float(np.sqrt(np.sum(flat_w * (lab_flat[:, 0] - means_raw[0]) ** 2) / sum_w) + 1e-6)
        return {'means': means, 'cov': cov, 'l_std': l_std, 'sum_w': sum_w, 'skin_ratio': skin_ratio}

    def _compute_zone_stats(self, lab: np.ndarray, weights: Dict[str, np.ndarray], **kwargs) -> Dict:
        """
        Calculate metrics statistics in shadows, midtones, and highlights.
        """
        L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        lab_flat = np.stack([L.flatten(), a.flatten(), b.flatten()], axis=1).astype(np.float64)
        p_low, p_high = np.percentile(lab_flat, 1, axis=0), np.percentile(lab_flat, 99, axis=0)
        lab_flat = np.clip(lab_flat, p_low, p_high)
        return {z: self._compute_single_zone_stat(lab_flat, weights[z], **kwargs) for z in ['shadows', 'midtones', 'highlights']}

    def _compute_mkl_transfer_matrix(self, cov_target: np.ndarray, cov_reference: np.ndarray, mkl_variance_floor: float) -> np.ndarray:
        """
        Compute the 3x3 MKL linear color transfer matrix between covariance spaces.
        """
        eig_val_t, eig_vec_t = np.linalg.eigh(cov_target)
        eig_val_t = np.maximum(eig_val_t, mkl_variance_floor)
        sqrt_t = np.sqrt(eig_val_t)
        val_t = np.diag(sqrt_t)
        inv_t = np.diag(1.0 / (sqrt_t + 1e-12))
        mat_c = val_t @ eig_vec_t.T @ cov_reference @ eig_vec_t @ val_t
        eig_val_c, eig_vec_c = np.linalg.eigh(mat_c)
        eig_val_c = np.maximum(np.real(eig_val_c), 0)
        val_c = np.diag(np.sqrt(eig_val_c))
        transfer_matrix = eig_vec_t @ inv_t @ eig_vec_c @ val_c @ eig_vec_c.T @ inv_t @ eig_vec_t.T
        return np.real(transfer_matrix).astype(np.float64)

    def _dampen_mkl_for_skin(self, transfer_matrix: np.ndarray, skin_ratio: float, skin_ratio_threshold: float) -> np.ndarray:
        """
        Dampen off-diagonal color transfer variables in high skin ratio zones.
        """
        if skin_ratio < skin_ratio_threshold:
            return transfer_matrix
        damp_strength = np.clip((skin_ratio - skin_ratio_threshold) / 0.85, 0, 1) * 0.7
        identity = np.eye(3)
        deviation = transfer_matrix - identity
        damp_mask = np.array([
            [damp_strength * 0.3, damp_strength, damp_strength],
            [damp_strength, damp_strength * 0.3, damp_strength],
            [damp_strength, damp_strength, damp_strength * 0.3],
        ])
        return identity + deviation * (1.0 - damp_mask)

    def _degenerate_process_zone(self) -> Tuple[Dict, Dict]:
        """
        Generate default fallback color transfer outputs.
        """
        stat_zone = {
            'l_mean': 50.0, 'a_mean': 0.0, 'b_mean': 0.0,
            'l_std': 1.0, 'mkl_matrix': [1, 0, 0, 0, 1, 0, 0, 0, 1]
        }
        ref_zone = {'l_mean': 50.0, 'a_mean': 0.0, 'b_mean': 0.0}
        return stat_zone, ref_zone

    def _calc_ref_zone_means(self, t_z: Dict, r_z: Dict, skin_ratio: float, skin_ratio_threshold: float, chroma_shift_cap_skin: float, chroma_shift_cap_default: float) -> Dict:
        """
        Compute reference target destination color values with skin shift clamping.
        """
        skin_heavy = skin_ratio > skin_ratio_threshold
        cap = chroma_shift_cap_skin if skin_heavy else chroma_shift_cap_default
        da = np.clip(r_z['means'][1] - t_z['means'][1], -cap, cap)
        db = np.clip(r_z['means'][2] - t_z['means'][2], -cap, cap)
        l_shift = np.clip(r_z['means'][0] - t_z['means'][0], -8.0, 8.0) if skin_heavy else r_z['means'][0] - t_z['means'][0]
        return {
            'l_mean': float(t_z['means'][0] + l_shift),
            'a_mean': float(t_z['means'][1] + da),
            'b_mean': float(t_z['means'][2] + db),
        }

    def _process_zone_stat(self, t_z: Dict, r_z: Dict, mkl_variance_floor=None, chroma_shift_cap_skin=None, chroma_shift_cap_default=None, skin_ratio_threshold=None) -> Tuple[Dict, Dict]:
        """
        Compute MKL matrix and means mapping for a single zone.
        """
        m_vf = mkl_variance_floor if mkl_variance_floor is not None else self.MKL_VARIANCE_FLOOR
        c_sc_s = chroma_shift_cap_skin if chroma_shift_cap_skin is not None else self.CHROMA_SHIFT_CAP_SKIN
        c_sc_d = chroma_shift_cap_default if chroma_shift_cap_default is not None else self.CHROMA_SHIFT_CAP_DEFAULT
        s_rt = skin_ratio_threshold if skin_ratio_threshold is not None else self.SKIN_RATIO_THRESHOLD
        
        if t_z['sum_w'] < 1e-6 or r_z['sum_w'] < 1e-6:
            return self._degenerate_process_zone()
        skin_ratio = t_z.get('skin_ratio', 0)
        mkl = self._compute_mkl_transfer_matrix(t_z['cov'], r_z['cov'], m_vf)
        mkl_damp = self._dampen_mkl_for_skin(mkl, skin_ratio, s_rt)
        stat_zone = {
            'l_mean': float(t_z['means'][0]), 'a_mean': float(t_z['means'][1]),
            'b_mean': float(t_z['means'][2]), 'l_std': t_z['l_std'],
            'mkl_matrix': mkl_damp.flatten().tolist()
        }
        ref_zone = self._calc_ref_zone_means(t_z, r_z, skin_ratio, s_rt, c_sc_s, c_sc_d)
        return stat_zone, ref_zone
