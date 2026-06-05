"""
reference_grading_helper.py
===========================
Backward-compatible wrapper entry point that imports and exposes all logic
for the AI Reference Color Grading Pipeline.
All implementation code has been divided into modular files: helper.py, grader.py, and dashboard.py.
"""

# 1. Imports from helper.py (Utilities & Image adjustments)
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

# 2. Imports from grader.py (Computational grading models)
from grader import (
    ColorGrader
)
from grader_stats import (
    ColorStatisticsExtractor
)

def apply_reference_grade(target_linear, stats, grader, *args, **kwargs):
    """
    Backward-compatible module wrapper for apply_reference_grade method on ColorGrader.
    """
    return grader.apply_reference_grade(target_linear, stats, *args, **kwargs)

def apply_reference_grade_stepwise(target_linear, stats, grader, *args, **kwargs):
    """
    Backward-compatible module wrapper for apply_reference_grade_stepwise method on ColorGrader.
    """
    return grader.apply_reference_grade_stepwise(target_linear, stats, *args, **kwargs)

# --- Backward-compatible wrappers for internal helper functions called directly in notebook cells ---

def _get_blended_mkl_params(stats, norm_L, grader=None, *args, **kwargs):
    """
    Wrapper delegating to ColorGrader._get_blended_mkl_params.
    """
    g = grader if grader is not None else ColorGrader()
    return g._get_blended_mkl_params(stats, norm_L, *args, **kwargs)

def _apply_skin_protection(lab_flat, blended_lab, L, skin_protection, grader=None, *args, **kwargs):
    """
    Wrapper delegating to ColorGrader._apply_skin_protection.
    """
    g = grader if grader is not None else ColorGrader()
    return g._apply_skin_protection(lab_flat, blended_lab, L, skin_protection, *args, **kwargs)

def _apply_highlight_desat(lab_flat, rolloff=None, grader=None, *args, **kwargs):
    """
    Wrapper delegating to ColorGrader._apply_highlight_desat.
    """
    g = grader if grader is not None else ColorGrader()
    return g._apply_highlight_desat(lab_flat, rolloff, *args, **kwargs)

def _apply_film_curve(graded_linear, film_curve, grader=None, *args, **kwargs):
    """
    Wrapper delegating to ColorGrader._apply_film_curve.
    """
    g = grader if grader is not None else ColorGrader()
    return g._apply_film_curve(graded_linear, film_curve, *args, **kwargs)

# 3. Imports from dashboard.py (Interactive widgets dashboard)
from dashboard import (
    ColorGradingDashboard
)
