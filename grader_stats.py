import logging
from typing import Dict, Tuple
import numpy as np

# Import ColorSpaceConverter and smoothstep
from color_space import ColorSpaceConverter, smoothstep

logger = logging.getLogger("ColorGraderColab")

class ColorStatisticsExtractor:
    def __init__(self, grader):
        self.grader = grader

    def _get_param(self, name: str, override=None):
        """
        Get value from override parameter if provided, otherwise fallback to the grader instance.
        """
        return override if override is not None else getattr(self.grader, name)

    def _extract_zones_stats_from_lab(self, lab: np.ndarray, sh: float, hi: float, **kwargs) -> Dict:
        """
        Extract zone statistics helper from LAB image and thresholds.
        """
        weights = self._compute_zone_weights(lab[:, :, 0], sh, hi)
        return self._compute_zone_stats(lab, weights, **kwargs)

    def _get_thresholds_and_zones(self, lab: np.ndarray, **kwargs) -> Tuple[float, float, Dict]:
        """
        Extract thresholds and zone stats helper to shorten extract_lab_statistics.
        """
        sh, hi = self._get_adaptive_thresholds(
            lab[:, :, 0],
            shadow_percentile=kwargs.get('shadow_percentile'),
            highlight_percentile=kwargs.get('highlight_percentile')
        )
        zs = self._extract_zones_stats_from_lab(lab, sh, hi, **kwargs)
        return sh, hi, zs

    def extract_lab_statistics(self, target: np.ndarray, reference: np.ndarray, **kwargs) -> Dict:
        """
        Extract style transfer stats mapping target to reference.
        """
        self._validate_image_ranges(target, reference)
        t_lab = ColorSpaceConverter.rgb_to_lab(target)
        r_lab = ColorSpaceConverter.rgb_to_lab(reference)
        sh, hi, t_zs = self._get_thresholds_and_zones(t_lab, **kwargs)
        _, _, r_zs = self._get_thresholds_and_zones(r_lab, **kwargs)
        stats = {'shadow_threshold': sh, 'highlight_threshold': hi}
        for zone in ['shadows', 'midtones', 'highlights']:
            s_z, r_z = self._process_zone_stat(t_zs[zone], r_zs[zone], **kwargs)
            stats[zone] = s_z
            stats[f'{zone}_ref'] = r_z
        return stats

    def _validate_image_ranges(self, target: np.ndarray, reference: np.ndarray):
        """
        Confirm image data values are loaded in expected formats.
        """
        for name, img in [('target', target), ('reference', reference)]:
            if img.max() > 1.0:
                raise ValueError(
                    f"{name} image values exceed 1.0 (max={img.max():.2f}). "
                    "Expected linear RGB in [0, 1] range."
                )

    def _get_adaptive_thresholds(self, L: np.ndarray, shadow_percentile: float = None, highlight_percentile: float = None) -> Tuple[float, float]:
        """
        Compute exposure-aware adaptive luminance thresholds.
        """
        L_flat = L.flatten()
        sh_pct = self._get_param('shadow_percentile', shadow_percentile)
        hi_pct = self._get_param('highlight_percentile', highlight_percentile)
        shadow_thresh = float(np.clip(np.percentile(L_flat, sh_pct) / 100.0, 0.15, 0.45))
        highlight_thresh = float(np.clip(np.percentile(L_flat, hi_pct) / 100.0, 0.55, 0.85))
        return shadow_thresh, highlight_thresh

    def _compute_zone_weights(self, L: np.ndarray, shadow_thresh: float = 0.4, highlight_thresh: float = 0.6) -> Dict[str, np.ndarray]:
        """
        Compute luminance-based zone weight masks for shadows, midtones, highlights.
        """
        norm_L = np.clip(L / 100.0, 0, 1)
        gap = highlight_thresh - shadow_thresh
        hw = min(0.1, gap * 0.4)
        weights = {
            'shadows':    1.0 - smoothstep(shadow_thresh - hw, shadow_thresh + hw, norm_L),
            'highlights': smoothstep(highlight_thresh - hw, highlight_thresh + hw, norm_L),
        }
        weights['midtones'] = np.clip(1.0 - weights['shadows'] - weights['highlights'], 0, 1)
        return weights

    def _compute_zone_stats(self, lab: np.ndarray, weights: Dict[str, np.ndarray], **kwargs) -> Dict:
        """
        Calculate metrics statistics in shadows, midtones, and highlights.
        """
        L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        lab_flat = np.stack([L.flatten(), a.flatten(), b.flatten()], axis=1).astype(np.float64)
        p_low, p_high = np.percentile(lab_flat, 1, axis=0), np.percentile(lab_flat, 99, axis=0)
        lab_flat = np.clip(lab_flat, p_low, p_high)
        return {z: self._compute_single_zone_stat(lab_flat, weights[z], **kwargs) for z in ['shadows', 'midtones', 'highlights']}

    def _select_chroma_damp(self, skin_ratio: float, skin_ratio_threshold: float = None) -> float:
        """
        Determine the chroma damping policy factor based on skin ratio.
        """
        ratio_t = self._get_param('skin_ratio_threshold', skin_ratio_threshold)
        return 0.70 if skin_ratio > ratio_t else 0.85

    def _detect_skin_ratio(self, lab_flat: np.ndarray, skin_a_center: float = None, skin_a_spread: float = None, skin_b_center: float = None, skin_b_spread: float = None) -> float:
        """
        Detect the overall ratio of skin tones in a flat LAB image.
        """
        skin_pixel_w = self._compute_skin_weights(
            lab_flat,
            skin_a_center=skin_a_center,
            skin_a_spread=skin_a_spread,
            skin_b_center=skin_b_center,
            skin_b_spread=skin_b_spread
        )
        return float(np.mean(skin_pixel_w > 0.15))

    def _compute_single_zone_stat(self, lab_flat: np.ndarray, weight: np.ndarray, **kwargs) -> Dict:
        """
        Compute mean, standard deviation and covariance metrics of a single zone.
        """
        flat_w = weight.flatten().astype(np.float64)
        sum_w = float(np.sum(flat_w))
        if sum_w < 1e-6:
            return self._degenerate_zone_stats()
        means_raw = np.sum(lab_flat * flat_w[:, np.newaxis], axis=0) / sum_w
        skin_ratio = self._detect_skin_ratio(
            lab_flat,
            skin_a_center=kwargs.get('skin_a_center'),
            skin_a_spread=kwargs.get('skin_a_spread'),
            skin_b_center=kwargs.get('skin_b_center'),
            skin_b_spread=kwargs.get('skin_b_spread')
        )
        chroma_damp = self._select_chroma_damp(skin_ratio, kwargs.get('skin_ratio_threshold'))
        means = means_raw * np.array([1.0, chroma_damp, chroma_damp])
        cov = self._zone_covariance(lab_flat, flat_w, means_raw, sum_w, skin_ratio, **kwargs)
        l_std = float(np.sqrt(np.sum(flat_w * (lab_flat[:, 0] - means_raw[0]) ** 2) / sum_w) + 1e-6)
        return {'means': means, 'cov': cov, 'l_std': l_std, 'sum_w': sum_w, 'skin_ratio': skin_ratio}

    def _degenerate_zone_stats(self) -> Dict:
        """
        Generate default fallback statistic structures for inactive zones.
        """
        return {
            'means': np.array([50.0, 0.0, 0.0]), 'cov': np.eye(3),
            'l_std': 1.0, 'sum_w': 0.0, 'skin_ratio': 0.0
        }

    def _compute_skin_weights(self, lab_flat: np.ndarray, skin_a_center: float = None, skin_a_spread: float = None, skin_b_center: float = None, skin_b_spread: float = None) -> np.ndarray:
        """
        Extract skin tone probability weight array based on chrominance bounds.
        """
        a, b = lab_flat[:, 1], lab_flat[:, 2]
        a_c = self._get_param('skin_a_center', skin_a_center)
        a_s = self._get_param('skin_a_spread', skin_a_spread)
        b_c = self._get_param('skin_b_center', skin_b_center)
        b_s = self._get_param('skin_b_spread', skin_b_spread)
        dist2 = ((a - a_c) / a_s) ** 2 + ((b - b_c) / b_s) ** 2
        return np.clip(np.exp(-0.5 * dist2), 0.0, 1.0)

    def _zone_covariance(self, lab_flat: np.ndarray, flat_w: np.ndarray, means_raw: np.ndarray, sum_w: float, skin_ratio: float, **kwargs) -> np.ndarray:
        """
        Calculate covariance structure in the zone with skin tone adjustment.
        """
        ratio_t = self._get_param('skin_ratio_threshold', kwargs.get('skin_ratio_threshold'))
        if skin_ratio > ratio_t:
            skin_pixel_w = self._compute_skin_weights(
                lab_flat,
                skin_a_center=kwargs.get('skin_a_center'),
                skin_a_spread=kwargs.get('skin_a_spread'),
                skin_b_center=kwargs.get('skin_b_center'),
                skin_b_spread=kwargs.get('skin_b_spread')
            )
            skin_suppression = 1.0 - 0.7 * skin_pixel_w
            adjusted_w = flat_w * skin_suppression
            adjusted_sum = float(np.sum(adjusted_w))
            cov = self._weighted_cov(lab_flat, adjusted_w, means_raw, adjusted_sum) if adjusted_sum > 1e-6 else self._weighted_cov(lab_flat, flat_w, means_raw, sum_w)
        else:
            cov = self._weighted_cov(lab_flat, flat_w, means_raw, sum_w)
        return self._regularize_cov(cov)

    def _weighted_cov(self, data: np.ndarray, weights: np.ndarray, means: np.ndarray, sum_weights: float) -> np.ndarray:
        """
        Compute the weighted covariance matrix of data.
        """
        diff = data - means
        return (diff.T * weights) @ diff / sum_weights

    def _regularize_cov(self, cov: np.ndarray) -> np.ndarray:
        """
        Regularize a covariance matrix using small scale identity addition.
        """
        lam = 0.02
        scale = np.trace(cov) / cov.shape[0]
        return (1.0 - lam) * cov + lam * scale * np.eye(cov.shape[0])

    def _process_zone_stat(self, t_z: Dict, r_z: Dict, **kwargs) -> Tuple[Dict, Dict]:
        """
        Compute MKL matrix and means mapping for a single zone.
        """
        if t_z['sum_w'] < 1e-6 or r_z['sum_w'] < 1e-6:
            return self._degenerate_process_zone()
        skin_ratio = t_z.get('skin_ratio', 0)
        mkl = self._compute_mkl_transfer_matrix(t_z['cov'], r_z['cov'], kwargs.get('mkl_variance_floor'))
        mkl_damp = self._dampen_mkl_for_skin(mkl, skin_ratio, kwargs.get('skin_ratio_threshold'))
        stat_zone = {
            'l_mean': float(t_z['means'][0]), 'a_mean': float(t_z['means'][1]),
            'b_mean': float(t_z['means'][2]), 'l_std': t_z['l_std'],
            'mkl_matrix': mkl_damp.flatten().tolist()
        }
        ref_zone = self._calc_ref_zone_means(
            t_z, r_z, skin_ratio,
            skin_ratio_threshold=kwargs.get('skin_ratio_threshold'),
            chroma_shift_cap_skin=kwargs.get('chroma_shift_cap_skin'),
            chroma_shift_cap_default=kwargs.get('chroma_shift_cap_default')
        )
        return stat_zone, ref_zone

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

    def _compute_mkl_transfer_matrix(self, cov_t: np.ndarray, cov_r: np.ndarray, mkl_variance_floor: float = None) -> np.ndarray:
        """
        Compute the 3x3 MKL linear color transfer matrix between covariance spaces.
        """
        val_t, vec_t = np.linalg.eigh(cov_t)
        var_f = self._get_param('mkl_variance_floor', mkl_variance_floor)
        sqrt_t = np.sqrt(np.maximum(val_t, var_f))
        diag_t, inv_t = np.diag(sqrt_t), np.diag(1.0 / (sqrt_t + 1e-12))
        mat_c = diag_t @ vec_t.T @ cov_r @ vec_t @ diag_t
        val_c, vec_c = np.linalg.eigh(mat_c)
        val_c = np.diag(np.sqrt(np.maximum(np.real(val_c), 0)))
        mat_tr = vec_t @ inv_t @ vec_c @ val_c @ vec_c.T @ inv_t @ vec_t.T
        res = np.real(mat_tr).astype(np.float64)
        if not np.all(np.isfinite(res)):
            logger.warning("MKL transfer matrix contains non-finite values; using identity.")
            return np.eye(3)
        return res

    def _dampen_mkl_for_skin(self, transfer_matrix: np.ndarray, skin_ratio: float, skin_ratio_threshold: float = None) -> np.ndarray:
        """
        Dampen off-diagonal color transfer variables in high skin ratio zones.
        """
        ratio_t = self._get_param('skin_ratio_threshold', skin_ratio_threshold)
        if skin_ratio < ratio_t:
            return transfer_matrix
        damp_strength = np.clip((skin_ratio - ratio_t) / 0.85, 0, 1) * 0.7
        identity = np.eye(3)
        deviation = transfer_matrix - identity
        damp_mask = np.array([
            [damp_strength * 0.3, damp_strength, damp_strength],
            [damp_strength, damp_strength * 0.3, damp_strength],
            [damp_strength, damp_strength, damp_strength * 0.3],
        ])
        return identity + deviation * (1.0 - damp_mask)

    def _calc_ref_zone_means(self, t_z: Dict, r_z: Dict, skin_ratio: float, skin_ratio_threshold: float = None, chroma_shift_cap_skin: float = None, chroma_shift_cap_default: float = None) -> Dict:
        """
        Compute reference target destination color values with skin shift clamping.
        """
        ratio_t = self._get_param('skin_ratio_threshold', skin_ratio_threshold)
        cap_skin = self._get_param('chroma_shift_cap_skin', chroma_shift_cap_skin)
        cap_default = self._get_param('chroma_shift_cap_default', chroma_shift_cap_default)
        skin_heavy = skin_ratio > ratio_t
        cap = cap_skin if skin_heavy else cap_default
        da = np.clip(r_z['means'][1] - t_z['means'][1], -cap, cap)
        db = np.clip(r_z['means'][2] - t_z['means'][2], -cap, cap)
        l_shift = np.clip(r_z['means'][0] - t_z['means'][0], -8.0, 8.0) if skin_heavy else r_z['means'][0] - t_z['means'][0]
        return {
            'l_mean': float(t_z['means'][0] + l_shift),
            'a_mean': float(t_z['means'][1] + da),
            'b_mean': float(t_z['means'][2] + db),
        }
