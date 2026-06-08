import io
import os
import urllib.request
import urllib.error
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# IPython and widget imports
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    HAS_WIDGETS = True
except ImportError:
    class MockWidgets:
        def __getattr__(self, name):
            return object
    widgets = MockWidgets()
    def display(*args, **kwargs): pass
    def clear_output(*args, **kwargs): pass
    HAS_WIDGETS = False

# Import dependencies from helper and grader modules
from helper import (
    load_image_from_pil,
    load_image_from_source,
    save_and_convert_to_pil,
    unpack_upload,
    linear_to_srgb,
    adjust_image
)
from grader import ColorGrader

# Check for Google Colab environment and imports
try:
    from google.colab import files
    HAS_COLAB_FILES = True
except ImportError:
    HAS_COLAB_FILES = False

class ColorGradingDashboard:
    """
    Interactive color grading dashboard panels controller.
    """
    def __init__(self, grader=None):
        """
        Initialize the color grading dashboard components.
        """
        self.grader = grader if grader is not None else ColorGrader()
        self._init_widgets()
        self._setup_layout()
        self._bind_events()

    def _init_uploaders(self):
        """
        Instantiate image uploader elements.
        """
        self.uploader_target = widgets.FileUpload(
            description='Target (Ungraded)', accept='image/*', multiple=False, layout=widgets.Layout(width='250px')
        )
        self.uploader_ref = widgets.FileUpload(
            description='Reference (Style)', accept='image/*', multiple=False, layout=widgets.Layout(width='250px')
        )

    def _init_sliders(self):
        """
        Instantiate interactive configuration sliders.
        """
        self.slider_chroma = widgets.FloatSlider(
            value=0.65, min=0.0, max=1.0, step=0.01, description='Chroma Shift:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_skin = widgets.FloatSlider(
            value=0.75, min=0.0, max=1.0, step=0.01, description='Skin Protection:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_curve = widgets.FloatSlider(
            value=0.20, min=0.0, max=0.5, step=0.01, description='Film Curve:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_rolloff = widgets.FloatSlider(
            value=85.0, min=50.0, max=100.0, step=1.0, description='Hl Rolloff:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_skin_l = widgets.FloatSlider(
            value=0.5, min=0.0, max=1.0, step=0.05, description='Skin L Pres:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_skin_chroma_low = widgets.FloatSlider(
            value=2.0, min=0.0, max=10.0, step=0.5, description='Skin Chr Low:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_skin_chroma_high = widgets.FloatSlider(
            value=8.0, min=5.0, max=25.0, step=0.5, description='Skin Chr High:', layout=widgets.Layout(margin='5px 0px')
        )
        self.slider_mkl_reg = widgets.FloatSlider(
            value=0.02, min=0.001, max=0.1, step=0.001, description='MKL Reg:', layout=widgets.Layout(margin='5px 0px'), readout_format='.3f'
        )
        self.slider_damp_skin = widgets.FloatSlider(
            value=0.70, min=0.5, max=1.0, step=0.05, description='Damp Skin:', layout=widgets.Layout(margin='5px 0px')
        )

    def _init_controls(self):
        """
        Instantiate trigger buttons and output console widgets.
        """
        self.chk_preserve_lum = widgets.Checkbox(
            value=True, description='Preserve Luminance (keeps target exposure, maps chrominance only)', layout=widgets.Layout(margin='10px 0px')
        )
        self.btn_grade = widgets.Button(
            description='Apply Color Grade', button_style='primary', icon='magic', layout=widgets.Layout(width='200px', height='40px')
        )
        self.btn_download = widgets.Button(
            description='Download Graded Image', button_style='success', icon='download', layout=widgets.Layout(width='200px', height='40px', visibility='hidden')
        )
        self.out_dashboard = widgets.Output()

    def _init_widgets(self):
        """
        Assemble and configure child widgets components.
        """
        self._init_uploaders()
        self._init_sliders()
        self._init_controls()

    def _create_grading_box(self):
        """
        Create color grading options layout container.
        """
        advanced_box = widgets.VBox([
            self.slider_rolloff, self.slider_skin_l,
            self.slider_skin_chroma_low, self.slider_skin_chroma_high,
            self.slider_mkl_reg, self.slider_damp_skin
        ])
        accordion = widgets.Accordion(children=[advanced_box])
        accordion.set_title(0, 'Advanced Tuning')
        return widgets.VBox([
            widgets.HTML("<h4>Color Grading Pipeline Options</h4>"),
            self.slider_chroma, self.slider_skin, self.slider_curve, self.chk_preserve_lum,
            accordion
        ], layout=widgets.Layout(border='1px solid #ddd', padding='10px', margin='10px 0px'))

    def _setup_layout(self):
        """
        Organize sub-widgets into layouts.
        """
        grading_box = self._create_grading_box()
        self.panel = widgets.VBox([
            widgets.HTML("<h3>AI Reference Color Grading Interactive Dashboard</h3>"),
            widgets.HTML("<p style='color:gray;margin-top:-10px;'>Upload files, modify grading options, and click Grade.</p>"),
            widgets.HBox([self.uploader_target, self.uploader_ref]),
            widgets.HBox([grading_box], layout=widgets.Layout(gap='20px')),
            widgets.HBox([self.btn_grade, self.btn_download], layout=widgets.Layout(gap='15px')),
            widgets.HTML("<hr style='margin: 15px 0;'/>"),
            self.out_dashboard
        ])

    def _bind_events(self):
        """
        Register widget event listeners.
        """
        self.btn_grade.on_click(self.on_grade_clicked)
        self.btn_download.on_click(self.on_download_clicked)

    def display_dashboard(self):
        """
        Render dashboard controls panel in active IPython output.
        """
        display(self.panel)
        self.on_grade_clicked(None)

    def on_download_clicked(self, b):
        """
        Download final saved high-resolution graded image output.
        """
        with self.out_dashboard:
            if HAS_COLAB_FILES:
                files.download("graded_output.png")
            else:
                print("Google Colab files module not available. Output is saved locally as 'graded_output.png'.")

    def _get_target_image(self, pil_target) -> Tuple[np.ndarray, np.ndarray]:
        """
        Obtain target image source buffers.
        """
        if pil_target is not None:
            print("Loaded uploaded target image.")
            return load_image_from_pil(pil_target, 512), load_image_from_pil(pil_target, None)
        if os.path.exists("test_target.jpg"):
            print("Using local 'test_target.jpg' as target...")
            return load_image_from_source("test_target.jpg", 512), load_image_from_source("test_target.jpg", None)
        print("Downloading default target photo...")
        url = "https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=500"
        return load_image_from_source(url, 512), load_image_from_source(url, None)

    def _get_ref_image(self, pil_ref) -> np.ndarray:
        """
        Obtain reference styling image source buffer.
        """
        if pil_ref is not None:
            print("Loaded uploaded reference image.")
            return load_image_from_pil(pil_ref, 512)
        if os.path.exists("test_ref.jpg"):
            print("Using local 'test_ref.jpg' as reference...")
            return load_image_from_source("test_ref.jpg", 512)
        print("Downloading default reference photo...")
        url = "https://images.unsplash.com/photo-1509198397868-475647b2a1e5?w=500"
        return load_image_from_source(url, 512)

    def _load_images(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load target and reference images from uploaders or default fallbacks.
        """
        pil_target = unpack_upload(self.uploader_target.value)
        pil_ref = unpack_upload(self.uploader_ref.value)
        target_low, target_full = self._get_target_image(pil_target)
        ref_low = self._get_ref_image(pil_ref)
        return target_low, target_full, ref_low

    def _display_results(self, target_low: np.ndarray, ref_low: np.ndarray, preview_low: np.ndarray):
        """
        Render comparison figures showing results.
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(linear_to_srgb(target_low))
        axes[0].set_title("Adjusted Target")
        axes[0].axis('off')
        axes[1].imshow(linear_to_srgb(ref_low))
        axes[1].set_title("Reference Image")
        axes[1].axis('off')
        axes[2].imshow(linear_to_srgb(preview_low))
        axes[2].set_title("Graded Output")
        axes[2].axis('off')
        plt.tight_layout()
        plt.show()

    def _grade_and_save(self, tgt_full_adj: np.ndarray, stats: dict, **kwargs):
        """
        Helper method to apply color grade to full resolution image and save.
        """
        print(f"Applying color grade to target: {tgt_full_adj.shape[1]}x{tgt_full_adj.shape[0]}")
        graded_full = self.grader.apply_reference_grade(
            tgt_full_adj, stats,
            chroma_strength=self.slider_chroma.value,
            skin_protection=self.slider_skin.value,
            preserve_luminance=self.chk_preserve_lum.value,
            film_curve=self.slider_curve.value,
            **kwargs
        )
        save_and_convert_to_pil(graded_full).save("graded_output.png")
        print("Saved high-resolution output successfully as 'graded_output.png'")

    def _run_grading_pipeline(self):
        """
        Load images, calculate statistics, grade target and generate outputs.
        """
        target_low, target_full, ref_low = self._load_images()
        opts = {
            'skin_chroma_low': self.slider_skin_chroma_low.value,
            'skin_chroma_high': self.slider_skin_chroma_high.value,
            'skin_l_preserve': self.slider_skin_l.value,
            'mkl_regularization': self.slider_mkl_reg.value,
            'chroma_damp_skin': self.slider_damp_skin.value,
            'rolloff': self.slider_rolloff.value
        }
        stats = self.grader.extract_lab_statistics(target_low, ref_low, **opts)
        self._grade_and_save(target_full, stats, **opts)
        preview = self.grader.apply_reference_grade(
            target_low, stats,
            chroma_strength=self.slider_chroma.value,
            skin_protection=self.slider_skin.value,
            preserve_luminance=self.chk_preserve_lum.value,
            film_curve=self.slider_curve.value,
            **opts
        )
        self._display_results(target_low, ref_low, preview)
        self.btn_download.layout.visibility = 'visible'

    def on_grade_clicked(self, b):
        """
        Process user request to run the reference style transfer pipeline.
        """
        self.btn_grade.disabled = True
        self.btn_grade.description = 'Processing...'
        self.btn_download.layout.visibility = 'hidden'
        with self.out_dashboard:
            clear_output(wait=True)
            try:
                self._run_grading_pipeline()
            except (urllib.error.URLError, FileNotFoundError, OSError, ValueError) as err:
                print(f"Error processing assets or network resource: {err}")
        self.btn_grade.disabled = False
        self.btn_grade.description = 'Apply Color Grade'

