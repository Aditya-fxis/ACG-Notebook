import logging
from typing import Dict, Tuple, List
import numpy as np

# Import helper functions
from helper import srgb_to_linear, linear_to_srgb
from color_space import to_lab, lab_to_rgb
from grader_stats import ColorStatisticsExtractor

# Setup logger
logger = logging.getLogger("ColorGraderColab")

class ColorGrader:
    """
    Color grader using luminance-zone 3x3 MKL transfer in LAB color space.
    """
    def __init__(self):
        """
        Initializes the color grader and its statistical extractor dependency.
        """
        self.stats_extractor = ColorStatisticsExtractor()

    def to_lab(self, img: np.ndarray) -> np.ndarray:
        """
        Converts a linear RGB image to CIELAB space.
        """
        return to_lab(img)

    def _to_lab(self, img: np.ndarray) -> np.ndarray:
        """
        Internal backward-compatible alias for to_lab.
        """
        return to_lab(img)

    def lab_to_rgb(self, lab: np.ndarray) -> np.ndarray:
        """
        Converts a CIELAB image back to linear RGB space.
        """
        return lab_to_rgb(lab)

    def _lab_to_rgb(self, lab: np.ndarray) -> np.ndarray:
        """
        Internal backward-compatible alias for lab_to_rgb.
        """
        return lab_to_rgb(lab)

    @staticmethod
    def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        """
        Evaluates a smooth cubic interpolation mask weight for blending.
        """
        t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
        return t * t * (3 - 2 * t)

    def _get_zone_mean(self, stats: dict, zone_key: str) -> np.ndarray:
        """
        Retrieves the 3D LAB mean color vector for a specific luminance zone.
        """
        z = stats[zone_key]
        return np.array([z['l_mean'], z['a_mean'], z['b_mean']])

    def _blend_zone_means(self, stats: dict, sw: np.ndarray, mw: np.ndarray, hw: np.ndarray, is_ref: bool) -> np.ndarray:
        """
        Linearly interpolates the 3D zone mean vectors for each pixel based on its shadow, midtone, and highlight weights.
        """
        sfx = '_ref' if is_ref else ''
        sh_m = self._get_zone_mean(stats, f'shadows{sfx}')
        md_m = self._get_zone_mean(stats, f'midtones{sfx}')
        hi_m = self._get_zone_mean(stats, f'highlights{sfx}')
        return (sw[:, np.newaxis] * sh_m + mw[:, np.newaxis] * md_m + hw[:, np.newaxis] * hi_m)

    def _get_blended_mkl_params(self, stats: dict, norm_L: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolates the MKL transfer matrices and mean adjustments at every pixel based on lightness (L).
        """
        sh_t, hi_t = stats['shadow_threshold'], stats['highlight_threshold']
        sw = self.smoothstep(sh_t + 0.1, sh_t - 0.1, norm_L)
        hw = self.smoothstep(hi_t - 0.1, hi_t + 0.1, norm_L)
        mw = np.clip(1.0 - sw - hw, 0.0, 1.0)
        m_sh = np.array(stats['shadows']['mkl_matrix']).reshape(3, 3)
        m_md = np.array(stats['midtones']['mkl_matrix']).reshape(3, 3)
        m_hi = np.array(stats['highlights']['mkl_matrix']).reshape(3, 3)
        blended_M = (sw[:, np.newaxis, np.newaxis] * m_sh +
                     mw[:, np.newaxis, np.newaxis] * m_md +
                     hw[:, np.newaxis, np.newaxis] * m_hi)
        target_mean = self._blend_zone_means(stats, sw, mw, hw, False)
        ref_mean = self._blend_zone_means(stats, sw, mw, hw, True)
        return blended_M, target_mean, ref_mean

    def _apply_skin_protection(self, lab_flat: np.ndarray, blended_lab: np.ndarray, L: np.ndarray, skin_protection: float, hue_low_start: float = 10.0, hue_low_end: float = 25.0, hue_high_start: float = 65.0, hue_high_end: float = 80.0, **kwargs) -> np.ndarray:
        """
        Protects skin tone pixels from extreme chrominance modifications by blending back the original colors.
        """
        a_c, b_c = lab_flat[:, 1], lab_flat[:, 2]
        chroma_c = np.sqrt(a_c**2 + b_c**2)
        hue_angle = np.degrees(np.arctan2(b_c, a_c))
        hue_low = self.smoothstep(hue_low_start, hue_low_end, hue_angle)
        hue_high = 1.0 - self.smoothstep(hue_high_start, hue_high_end, hue_angle)
        skin_w = hue_low * hue_high * self.smoothstep(kwargs.get('skin_chroma_low', 2.0), kwargs.get('skin_chroma_high', 8.0), chroma_c) * self.smoothstep(kwargs.get('skin_a_low', 0.0), kwargs.get('skin_a_high', 5.0), a_c)
        prot = skin_w * skin_protection
        l_pres = kwargs.get('skin_l_preserve', 0.5)
        out_lab = blended_lab.copy()
        out_lab[:, 1] = (1.0 - prot) * blended_lab[:, 1] + prot * lab_flat[:, 1]
        out_lab[:, 2] = (1.0 - prot) * blended_lab[:, 2] + prot * lab_flat[:, 2]
        out_lab[:, 0] = (1.0 - prot * l_pres) * blended_lab[:, 0] + (prot * l_pres) * L
        return out_lab

    def _apply_highlight_desat(self, lab_flat: np.ndarray, rolloff: float = 85.0, **kwargs) -> np.ndarray:
        """
        Rolls off saturation smoothly in the extreme brightness ranges to prevent digital clipping.
        """
        max_factor = kwargs.get('desat_max_factor', 0.6)
        t_hi = np.clip((lab_flat[:, 0] - rolloff) / (100.0 - rolloff + 1e-9), 0, 1)
        scale = 1.0 - t_hi * max_factor
        out_lab = lab_flat.copy()
        out_lab[:, 1] *= scale
        out_lab[:, 2] *= scale
        return out_lab

    def _apply_film_curve(self, graded_linear: np.ndarray, film_curve: float, **kwargs) -> np.ndarray:
        """
        Applies a cinematic contrast S-curve mapping function to the final linear RGB pixels.
        """
        if film_curve <= 0.0:
            return graded_linear
        scale = kwargs.get('film_curve_scale', 0.15)
        g = np.power(np.clip(graded_linear, 0, 1), 1.0 / 2.2)
        s = g - film_curve * scale * np.sin(2 * np.pi * g)
        return np.power(np.clip(s, 0, 1), 2.2)

    def _get_optional_kwargs(self, kwargs: dict) -> Tuple[dict, dict]:
        """
        Extract optional skin protection and desaturation parameters from kwargs.
        """
        skin_keys = [
            'hue_low_start', 'hue_low_end', 'hue_high_start', 'hue_high_end',
            'skin_chroma_low', 'skin_chroma_high', 'skin_a_low', 'skin_a_high', 'skin_l_preserve'
        ]
        skin_kwargs = {k: kwargs[k] for k in skin_keys if k in kwargs}
        desat_keys = ['rolloff', 'desat_max_factor']
        desat_kwargs = {k: kwargs[k] for k in desat_keys if k in kwargs}
        return skin_kwargs, desat_kwargs

    def apply_reference_grade(self, target_linear: np.ndarray, stats: dict, chroma_strength: float = 0.65, skin_protection: float = 0.75, preserve_luminance: bool = True, film_curve: float = 0.20, **kwargs) -> np.ndarray:
        """
        Applies the overall MKL mapping style transfer sequence from the target to reference.
        """
        h, w, c = target_linear.shape
        target_lab = self.to_lab(target_linear)
        lab_flat = target_lab.reshape(-1, 3)
        L = lab_flat[:, 0]
        blended_M, target_mean, ref_mean = self._get_blended_mkl_params(stats, np.clip(L / 100.0, 0.1, 0.9))
        matched_lab = np.einsum('nij,nj->ni', blended_M, lab_flat - target_mean) + ref_mean
        blended_lab = lab_flat + chroma_strength * (matched_lab - lab_flat)
        skin_kwargs, desat_kwargs = self._get_optional_kwargs(kwargs)
        protected_lab = self._apply_skin_protection(lab_flat, blended_lab, L, skin_protection, **skin_kwargs)
        desat_lab = self._apply_highlight_desat(protected_lab, **desat_kwargs)
        if preserve_luminance:
            desat_lab[:, 0] = L
        graded_linear = self.lab_to_rgb(desat_lab.reshape(h, w, 3))
        return self._apply_film_curve(graded_linear, film_curve)

    def _calc_mkl_step(self, lab_flat, sw, mw, hw, m_sh, m_md, m_hi, t_sh, t_md, t_hi, r_sh, r_md, r_hi, chroma_strength, h, w):
        """
        Helper that processes an individual MKL step component mapping layer.
        """
        M = sw[:, np.newaxis, np.newaxis] * m_sh + mw[:, np.newaxis, np.newaxis] * m_md + hw[:, np.newaxis, np.newaxis] * m_hi
        t_mean = sw[:, np.newaxis] * t_sh + mw[:, np.newaxis] * t_md + hw[:, np.newaxis] * t_hi
        r_mean = sw[:, np.newaxis] * r_sh + mw[:, np.newaxis] * r_md + hw[:, np.newaxis] * r_hi
        centered = lab_flat - t_mean
        matched = np.einsum('nij,nj->ni', M, centered) + r_mean
        blended = lab_flat + chroma_strength * (matched - lab_flat)
        return self.lab_to_rgb(blended.reshape(h, w, 3))

    def _compute_post_mkl_steps(self, steps, lab_flat, L, chroma_strength, skin_protection, preserve_luminance, film_curve, h, w, **kwargs):
        """
        Computes the later pipeline sequence (skin protection, desaturation, curve) for stepwise tracking.
        """
        blended_lab = self.to_lab(steps['full_mkl']).reshape(-1, 3)
        skin_kwargs, desat_kwargs = self._get_optional_kwargs(kwargs)
        protected_lab = self._apply_skin_protection(lab_flat, blended_lab, L, skin_protection, **skin_kwargs)
        steps['skin_protection'] = self.lab_to_rgb(protected_lab.reshape(h, w, 3))
        desat_lab = self._apply_highlight_desat(protected_lab, **desat_kwargs)
        steps['highlight_desat'] = self.lab_to_rgb(desat_lab.reshape(h, w, 3))
        final_lab = desat_lab.copy()
        if preserve_luminance:
            final_lab[:, 0] = L
        steps['luminance_preservation'] = self.lab_to_rgb(final_lab.reshape(h, w, 3))
        steps['film_curve'] = self._apply_film_curve(steps['luminance_preservation'], film_curve)

    def _compute_stepwise_stages(self, steps, lab_flat, L, norm_L, sw, mw, hw, stats, chroma_strength, skin_protection, preserve_luminance, film_curve, h, w, **kwargs):
        """
        Executes sequence components logic individually for visual rendering analysis.
        """
        m_sh = np.array(stats['shadows']['mkl_matrix']).reshape(3, 3)
        m_md = np.array(stats['midtones']['mkl_matrix']).reshape(3, 3)
        m_hi = np.array(stats['highlights']['mkl_matrix']).reshape(3, 3)
        t_sh, t_md, t_hi = self._get_zone_mean(stats, 'shadows'), self._get_zone_mean(stats, 'midtones'), self._get_zone_mean(stats, 'highlights')
        r_sh, r_md, r_hi = self._get_zone_mean(stats, 'shadows_ref'), self._get_zone_mean(stats, 'midtones_ref'), self._get_zone_mean(stats, 'highlights_ref')
        I = np.eye(3)
        steps['highlight_only'] = self._calc_mkl_step(lab_flat, sw, mw, hw, I, I, m_hi, t_sh, t_md, t_hi, t_sh, t_md, r_hi, chroma_strength, h, w)
        steps['highlight_midtone'] = self._calc_mkl_step(lab_flat, sw, mw, hw, I, m_md, m_hi, t_sh, t_md, t_hi, t_sh, r_md, r_hi, chroma_strength, h, w)
        steps['full_mkl'] = self._calc_mkl_step(lab_flat, sw, mw, hw, m_sh, m_md, m_hi, t_sh, t_md, t_hi, r_sh, r_md, r_hi, chroma_strength, h, w)
        self._compute_post_mkl_steps(steps, lab_flat, L, chroma_strength, skin_protection, preserve_luminance, film_curve, h, w, **kwargs)

    def apply_reference_grade_stepwise(
        self, target_linear: np.ndarray, stats: dict, chroma_strength: float = 0.65,
        skin_protection: float = 0.75, preserve_luminance: bool = True, film_curve: float = 0.20,
        **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Evaluates and tracks intermediate results in the grading pipeline sequence.
        """
        h, w, c = target_linear.shape
        steps = {'original': target_linear.copy()}
        target_lab = self.to_lab(target_linear)
        lab_flat = target_lab.reshape(-1, 3)
        L = lab_flat[:, 0]
        norm_L = np.clip(L / 100.0, 0.1, 0.9)
        sh_t, hi_t = stats['shadow_threshold'], stats['highlight_threshold']
        sw = self.smoothstep(sh_t + 0.1, sh_t - 0.1, norm_L)
        hw = self.smoothstep(hi_t - 0.1, hi_t + 0.1, norm_L)
        mw = np.clip(1.0 - sw - hw, 0.0, 1.0)
        self._compute_stepwise_stages(steps, lab_flat, L, norm_L, sw, mw, hw, stats, chroma_strength, skin_protection, preserve_luminance, film_curve, h, w, **kwargs)
        return steps

    def _process_all_zones(self, stats: dict, t_zs: dict, r_zs: dict, **kwargs):
        """
        Processes MKL transfer parameters across all zones.
        """
        m_vf = kwargs.get('mkl_variance_floor', self.stats_extractor.MKL_VARIANCE_FLOOR)
        c_sc_s = kwargs.get('chroma_shift_cap_skin', self.stats_extractor.CHROMA_SHIFT_CAP_SKIN)
        c_sc_d = kwargs.get('chroma_shift_cap_default', self.stats_extractor.CHROMA_SHIFT_CAP_DEFAULT)
        s_rt = kwargs.get('skin_ratio_threshold', self.stats_extractor.SKIN_RATIO_THRESHOLD)
        for zone in ['shadows', 'midtones', 'highlights']:
            s_z, r_z = self.stats_extractor._process_zone_stat(t_zs[zone], r_zs[zone], m_vf, c_sc_s, c_sc_d, s_rt)
            stats[zone] = s_z
            stats[f'{zone}_ref'] = r_z

    def extract_lab_statistics(self, target: np.ndarray, reference: np.ndarray, **kwargs) -> Dict:
        """
        Leverages the statistics extractor to calculate reference parameters.
        """
        self._validate_image_ranges(target, reference)
        t_lab, r_lab = self.to_lab(target), self.to_lab(reference)
        sp = kwargs.get('shadow_percentile', self.stats_extractor.SHADOW_PERCENTILE)
        hp = kwargs.get('highlight_percentile', self.stats_extractor.HIGHLIGHT_PERCENTILE)
        sh, hi = self.stats_extractor._get_adaptive_thresholds(t_lab[:, :, 0], sp, hp)
        r_sh, r_hi = self.stats_extractor._get_adaptive_thresholds(r_lab[:, :, 0], sp, hp)
        t_w = self.stats_extractor._compute_zone_weights(t_lab[:, :, 0], sh, hi)
        r_w = self.stats_extractor._compute_zone_weights(r_lab[:, :, 0], r_sh, r_hi)
        t_zs = self.stats_extractor._compute_zone_stats(t_lab, t_w, **kwargs)
        r_zs = self.stats_extractor._compute_zone_stats(r_lab, r_w, **kwargs)
        stats = {'shadow_threshold': sh, 'highlight_threshold': hi}
        self._process_all_zones(stats, t_zs, r_zs, **kwargs)
        return stats

    def _check_max_val(self, name: str, val: float):
        """
        Warns if an image's maximum pixel value exceeds standard linear ranges.
        """
        if val > 1.0:
            logger.warning(f"ColorGrader: {name} image values > 1.0. Expected linear RGB [0,1]. Got max={val:.2f}")

    def _validate_image_ranges(self, target: np.ndarray, reference: np.ndarray):
        """
        Ensures target and reference linear RGB inputs are in range.
        """
        if {target.ndim, reference.ndim} != {3}:
            raise ValueError("Images must have 3 dimensions (H, W, C).")
        if {target.shape[2], reference.shape[2]} != {3}:
            raise ValueError("Images must have 3 color channels.")
        self._check_max_val('target', float(target.max()))
        self._check_max_val('reference', float(reference.max()))
