"""
reference_grading_helper.py
===========================
Backward-compatible wrapper entry point that imports and exposes all logic
for the AI Reference Color Grading Pipeline.
"""

from helper import (
    srgb_to_linear,
    linear_to_srgb,
    load_image_from_pil,
    load_image_from_source,
    save_and_convert_to_pil,
    unpack_upload,
    adjust_image,
    lab_to_rgb_patch
)

from grader import ColorGrader
from grader_stats import ColorStatisticsExtractor
from color_space import to_lab, lab_to_rgb
from dashboard import ColorGradingDashboard

def apply_reference_grade(target_linear, stats, grader, *args, **kwargs):
    """
    Applies the full reference color grading pipeline to the target image.
    Delegates to ColorGrader.apply_reference_grade.
    """
    return grader.apply_reference_grade(target_linear, stats, *args, **kwargs)

def apply_reference_grade_stepwise(target_linear, stats, grader, *args, **kwargs):
    """
    Applies the reference color grading pipeline step-by-step, returning intermediate results.
    Delegates to ColorGrader.apply_reference_grade_stepwise.
    """
    return grader.apply_reference_grade_stepwise(target_linear, stats, *args, **kwargs)

def _get_blended_mkl_params(stats, norm_L, *args, grader=None, **kwargs):
    """
    Computes blended Monge-Kantorovich Linear transfer parameters based on luminance zones.
    """
    g = grader if grader is not None else ColorGrader()
    return g._get_blended_mkl_params(stats, norm_L, *args, **kwargs)

def _apply_skin_protection(lab_flat, blended_lab, L, skin_protection, *args, grader=None, **kwargs):
    """
    Applies protection to detected skin tones by blending them back toward their original colors.
    """
    g = grader if grader is not None else ColorGrader()
    return g._apply_skin_protection(lab_flat, blended_lab, L, skin_protection, *args, **kwargs)

def _apply_highlight_desat(lab_flat, *args, rolloff=85.0, grader=None, **kwargs):
    """
    Desaturates extremely bright pixels (highlights) to avoid color clipping near pure white.
    """
    g = grader if grader is not None else ColorGrader()
    return g._apply_highlight_desat(lab_flat, rolloff, *args, **kwargs)

def _apply_film_curve(graded_linear, film_curve, *args, grader=None, **kwargs):
    """
    Applies a cinematic S-curve to the graded image to enhance contrast in shadows and highlights.
    """
    g = grader if grader is not None else ColorGrader()
    return g._apply_film_curve(graded_linear, film_curve, *args, **kwargs)
