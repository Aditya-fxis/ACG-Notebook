import logging
from typing import Dict, Tuple, List
import numpy as np

from helper import srgb_to_linear, linear_to_srgb
from color_space import ColorSpaceConverter, smoothstep

# Setup logger
logger = logging.getLogger("ColorGraderColab")

class ColorGrader:
    """
    Color grader using luminance-zone 3x3 MKL transfer in LAB color space.
    """
    _DEFAULTS = {
        'mkl_variance_floor': 5.0,
        'chroma_shift_cap_skin': 8.0,
        'chroma_shift_cap_default': 15.0,
        'skin_ratio_threshold': 0.15,
        'shadow_percentile': 20,
        'highlight_percentile': 80,
        'skin_a_center': 16.0,
        'skin_a_spread': 8.0,
        'skin_b_center': 20.0,
        'skin_b_spread': 10.0,
        'skin_hue_low_start': 10.0,
        'skin_hue_low_end': 25.0,
        'skin_hue_high_start': 65.0,
        'skin_hue_high_end': 80.0,
        'highlight_rolloff': 85.0
    }

    def __init__(self, **kwargs):
        """
        Initialize ColorGrader with default and overridden instance attributes.
        """
        for k, v in self._DEFAULTS.items():
            setattr(self, k, v)
        for k, v in kwargs.items():
            setattr(self, k.lower(), v)

    def to_lab(self, img: np.ndarray) -> np.ndarray:
        """
        Convert a linear RGB image to CIELAB space.
        """
        return ColorSpaceConverter.rgb_to_lab(img)

    def _to_lab(self, img: np.ndarray) -> np.ndarray:
        """
        Backward-compatible alias for to_lab.
        """
        return self.to_lab(img)

    @staticmethod
    def _inv_f(v: np.ndarray, d: float) -> np.ndarray:
        """
        Evaluate inverse function component for CIELAB to XYZ mapping.
        """
        return ColorSpaceConverter._inv_f(v, d)

    def lab_to_rgb(self, lab: np.ndarray) -> np.ndarray:
        """
        Convert a CIELAB image to linear RGB space.
        """
        return ColorSpaceConverter.lab_to_rgb(lab)

    def _lab_to_rgb(self, lab: np.ndarray) -> np.ndarray:
        """
        Backward-compatible alias for lab_to_rgb.
        """
        return self.lab_to_rgb(lab)

    # --- Grading Core Helper Functions ---
    def _get_zone_mean(self, stats: dict, zone_key: str) -> np.ndarray:
        """
        Extract a zone's mean LAB values.
        """
        z = stats[zone_key]
        return np.array([z['l_mean'], z['a_mean'], z['b_mean']])

    def _blend_zone_means(self, stats: dict, sw: np.ndarray, mw: np.ndarray, hw: np.ndarray, is_ref: bool) -> np.ndarray:
        """
        Interpolate target or reference means across shadows, midtones, and highlights.
        """
        suffix = '_ref' if is_ref else ''
        sh_m = self._get_zone_mean(stats, f'shadows{suffix}')
        md_m = self._get_zone_mean(stats, f'midtones{suffix}')
        hi_m = self._get_zone_mean(stats, f'highlights{suffix}')
        return (sw[:, np.newaxis] * sh_m +
                mw[:, np.newaxis] * md_m +
                hw[:, np.newaxis] * hi_m)

    def _get_blended_mkl_params(self, stats: dict, norm_L: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Blend 3x3 MKL linear transform matrices and 1x3 zone means based on L weight.
        """
        sh_t, hi_t = stats['shadow_threshold'], stats['highlight_threshold']
        sw = smoothstep(sh_t + 0.1, sh_t - 0.1, norm_L)
        hw = smoothstep(hi_t - 0.1, hi_t + 0.1, norm_L)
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

    def _resolve_hue_bounds(self, hue_low_start, hue_low_end, hue_high_start, hue_high_end):
        """
        Helper to resolve optional hue parameters with defaults.
        """
        return (
            hue_low_start  if hue_low_start  is not None else self.skin_hue_low_start,
            hue_low_end    if hue_low_end    is not None else self.skin_hue_low_end,
            hue_high_start if hue_high_start is not None else self.skin_hue_high_start,
            hue_high_end   if hue_high_end   is not None else self.skin_hue_high_end,
        )

    def _compute_skin_blend_weight(self, lab_flat: np.ndarray, hue_low_start: float = None, hue_low_end: float = None, hue_high_start: float = None, hue_high_end: float = None) -> np.ndarray:
        """
        Compute skin tone probability weight array based on hue, redness, and chroma.
        """
        h_l_s, h_l_e, h_h_s, h_h_e = self._resolve_hue_bounds(
            hue_low_start, hue_low_end, hue_high_start, hue_high_end
        )
        a_c, b_c = lab_flat[:, 1], lab_flat[:, 2]
        chroma_c = np.sqrt(a_c**2 + b_c**2)
        hueAngle = np.degrees(np.arctan2(b_c, a_c))
        hueLow = smoothstep(h_l_s, h_l_e, hueAngle)
        hueHigh = 1.0 - smoothstep(h_h_s, h_h_e, hueAngle)
        chroma_factor = smoothstep(2.0, 8.0, chroma_c)
        redness_factor = smoothstep(0.0, 5.0, a_c)
        return hueLow * hueHigh * chroma_factor * redness_factor

    def _apply_skin_protection(self, lab_flat: np.ndarray, blended_lab: np.ndarray, L: np.ndarray, skin_protection: float, hue_low_start: float = None, hue_low_end: float = None, hue_high_start: float = None, hue_high_end: float = None) -> np.ndarray:
        """
        Protect human skin tone values from extreme chrominance modifications.
        """
        skin_w = self._compute_skin_blend_weight(lab_flat, hue_low_start, hue_low_end, hue_high_start, hue_high_end)
        prot = skin_w * skin_protection
        out_lab = blended_lab.copy()
        out_lab[:, 1] = (1.0 - prot) * blended_lab[:, 1] + prot * lab_flat[:, 1]
        out_lab[:, 2] = (1.0 - prot) * blended_lab[:, 2] + prot * lab_flat[:, 2]
        out_lab[:, 0] = (1.0 - prot * 0.5) * blended_lab[:, 0] + (prot * 0.5) * L
        return out_lab


    def _apply_highlight_desat(self, lab_flat: np.ndarray, rolloff: float = None) -> np.ndarray:
        """
        Apply white roll-off desaturating highlights to avoid clipping bounds.
        """
        r_val = rolloff if rolloff is not None else self.highlight_rolloff
        t_hi = np.clip((lab_flat[:, 0] - r_val) / (100.0 - r_val), 0, 1)
        scale = 1.0 - t_hi * 0.6
        out_lab = lab_flat.copy()
        out_lab[:, 1] *= scale
        out_lab[:, 2] *= scale
        return out_lab

    def _apply_film_curve(self, graded_linear: np.ndarray, film_curve: float) -> np.ndarray:
        """
        Apply S-curve filmic contrast grading.
        """
        if film_curve <= 0.0:
            return graded_linear
        g = np.power(np.clip(graded_linear, 0, 1), 1.0 / 2.2)
        s = g - film_curve * 0.15 * np.sin(2 * np.pi * g)
        return np.power(np.clip(s, 0, 1), 2.2)

    def _apply_mkl_transfer(self, lab_flat: np.ndarray, M: np.ndarray, t_mean: np.ndarray, r_mean: np.ndarray, chroma_strength: float) -> np.ndarray:
        """
        Apply Monge-Kantorovich Linear transfer on flat LAB coordinates.
        """
        centered = lab_flat - t_mean
        matched = np.einsum('nij,nj->ni', M, centered) + r_mean
        return lab_flat + chroma_strength * (matched - lab_flat)

    # --- OCP-Compliant Pipeline Stages ---
    def _apply_mkl_stage(self, lab_flat: np.ndarray, config: dict, context: dict) -> np.ndarray:
        stats = context['stats']
        norm_L = np.clip(context['L'] / 100.0, 0.1, 0.9)
        blended_M, target_mean, ref_mean = self._get_blended_mkl_params(stats, norm_L)
        return self._apply_mkl_transfer(
            lab_flat, blended_M, target_mean, ref_mean, config.get('chroma_strength', 0.65)
        )

    def _apply_skin_protection_stage(self, lab_flat: np.ndarray, config: dict, context: dict) -> np.ndarray:
        return self._apply_skin_protection(
            context['orig_lab_flat'], lab_flat, context['L'], config.get('skin_protection', 0.75)
        )

    def _apply_highlight_desat_stage(self, lab_flat: np.ndarray, config: dict, context: dict) -> np.ndarray:
        return self._apply_highlight_desat(lab_flat)

    def _apply_luminance_preservation_stage(self, lab_flat: np.ndarray, config: dict, context: dict) -> np.ndarray:
        if config.get('preserve_luminance', True):
            out = lab_flat.copy()
            out[:, 0] = context['L']
            return out
        return lab_flat

    def _get_pipeline_stages(self) -> List[Tuple[str, callable]]:
        """
        Return the sequential steps of the grading pipeline to comply with OCP.
        """
        return [
            ('mkl_transfer', self._apply_mkl_stage),
            ('skin_protection', self._apply_skin_protection_stage),
            ('highlight_desat', self._apply_highlight_desat_stage),
            ('luminance_preservation', self._apply_luminance_preservation_stage)
        ]

    def apply_reference_grade(self, target_linear: np.ndarray, stats: dict, **kwargs) -> np.ndarray:
        """
        Apply style grading parameters mapping target linear image.
        """
        h, w, c = target_linear.shape
        orig_lab_flat = self.to_lab(target_linear).reshape(-1, 3)
        context = {
            'orig_lab_flat': orig_lab_flat,
            'L': orig_lab_flat[:, 0],
            'h': h,
            'w': w,
            'stats': stats
        }
        current = orig_lab_flat
        for name, stage_func in self._get_pipeline_stages():
            current = stage_func(current, kwargs, context)
        graded_linear = self.lab_to_rgb(current.reshape(h, w, 3))
        return self._apply_film_curve(graded_linear, kwargs.get('film_curve', 0.20))

    def _calc_mkl_step(self, lab_flat, sw, mw, hw, m_sh, m_md, m_hi, t_sh, t_md, t_hi, r_sh, r_md, r_hi, chroma_strength, h, w):
        """
        Helper to run custom zone-blend MKL step and return RGB image.
        """
        M = sw[:, np.newaxis, np.newaxis] * m_sh + mw[:, np.newaxis, np.newaxis] * m_md + hw[:, np.newaxis, np.newaxis] * m_hi
        t_mean = sw[:, np.newaxis] * t_sh + mw[:, np.newaxis] * t_md + hw[:, np.newaxis] * t_hi
        r_mean = sw[:, np.newaxis] * r_sh + mw[:, np.newaxis] * r_md + hw[:, np.newaxis] * r_hi
        blended = self._apply_mkl_transfer(lab_flat, M, t_mean, r_mean, chroma_strength)
        return self.lab_to_rgb(blended.reshape(h, w, 3))

    def _compute_stepwise_stages(self, steps, lab_flat, L, stats, h, w, **config):
        """
        Execute MKL sub-stages for the stepwise process.
        """
        sh_t, hi_t = stats['shadow_threshold'], stats['highlight_threshold']
        norm_L = np.clip(L / 100.0, 0.1, 0.9)
        sw = smoothstep(sh_t + 0.1, sh_t - 0.1, norm_L)
        hw = smoothstep(hi_t - 0.1, hi_t + 0.1, norm_L)
        mw = np.clip(1.0 - sw - hw, 0.0, 1.0)
        m_sh, m_md, m_hi = [np.array(stats[z]['mkl_matrix']).reshape(3, 3) for z in ['shadows', 'midtones', 'highlights']]
        t_sh, t_md, t_hi = [self._get_zone_mean(stats, z) for z in ['shadows', 'midtones', 'highlights']]
        r_sh, r_md, r_hi = [self._get_zone_mean(stats, f'{z}_ref') for z in ['shadows', 'midtones', 'highlights']]
        I, chroma_strength = np.eye(3), config.get('chroma_strength', 0.65)
        steps['highlight_only'] = self._calc_mkl_step(lab_flat, sw, mw, hw, I, I, m_hi, t_sh, t_md, t_hi, t_sh, t_md, r_hi, chroma_strength, h, w)
        steps['highlight_midtone'] = self._calc_mkl_step(lab_flat, sw, mw, hw, I, m_md, m_hi, t_sh, t_md, t_hi, t_sh, r_md, r_hi, chroma_strength, h, w)
        steps['full_mkl'] = self._calc_mkl_step(lab_flat, sw, mw, hw, m_sh, m_md, m_hi, t_sh, t_md, t_hi, r_sh, r_md, r_hi, chroma_strength, h, w)


    def apply_reference_grade_stepwise(self, target_linear: np.ndarray, stats: dict, **kwargs) -> Dict[str, np.ndarray]:
        """
        Apply style grading parameters mapping target linear image step-by-step.
        """
        h, w, c = target_linear.shape
        orig_lab_flat = self.to_lab(target_linear).reshape(-1, 3)
        context = {
            'orig_lab_flat': orig_lab_flat,
            'L': orig_lab_flat[:, 0],
            'h': h,
            'w': w,
            'stats': stats
        }
        steps = {'original': target_linear.copy()}
        self._compute_stepwise_stages(steps, orig_lab_flat, context['L'], stats, h, w, **kwargs)
        
        current_lab = self.to_lab(steps['full_mkl']).reshape(-1, 3)
        stages = [
            ('skin_protection', self._apply_skin_protection_stage),
            ('highlight_desat', self._apply_highlight_desat_stage),
            ('luminance_preservation', self._apply_luminance_preservation_stage)
        ]
        for name, stage_func in stages:
            current_lab = stage_func(current_lab, kwargs, context)
            steps[name] = self.lab_to_rgb(current_lab.reshape(h, w, 3))
        
        steps['film_curve'] = self._apply_film_curve(steps['luminance_preservation'], kwargs.get('film_curve', 0.20))
        return steps

