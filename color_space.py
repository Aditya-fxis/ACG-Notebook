import numpy as np

def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """
    Evaluate smooth cubic interpolation mask weight.
    """
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class ColorSpaceConverter:
    """
    Utility class for color space transformations between RGB, XYZ, and CIELAB.
    """
    # D65 white point for LAB color space
    D65 = np.array([0.95047, 1.00000, 1.08883])

    # RGB to XYZ transformation matrix (sRGB primaries, D65 white point)
    M_RGB2XYZ = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    M_RGB2XYZ.flags.writeable = False

    M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ)
    M_XYZ2RGB.flags.writeable = False

    @staticmethod
    def _inv_f(v: np.ndarray, d: float) -> np.ndarray:
        """
        Evaluate inverse function component for CIELAB to XYZ mapping.
        """
        return np.where(v > d, v ** 3, 3 * d ** 2 * (v - 4.0 / 29.0))

    @classmethod
    def rgb_to_lab(cls, img: np.ndarray) -> np.ndarray:
        """
        Convert a linear RGB image to CIELAB space.
        """
        h, w = img.shape[:2]
        xyz = np.clip(img, 0, None).reshape(-1, 3) @ cls.M_RGB2XYZ.T
        n = xyz / cls.D65
        d = 6.0 / 29.0
        f = np.where(n > d**3, np.cbrt(n), n / (3 * d**2) + 4.0 / 29.0)
        L = 116 * f[:, 1] - 16
        a = 500 * (f[:, 0] - f[:, 1])
        b = 200 * (f[:, 1] - f[:, 2])
        return np.stack([L, a, b], -1).reshape(h, w, 3).astype(np.float32)

    @classmethod
    def lab_to_rgb(cls, lab: np.ndarray) -> np.ndarray:
        """
        Convert a CIELAB image to linear RGB space.
        """
        h, w = lab.shape[:2]
        f = lab.reshape(-1, 3)
        L, a, b = f[:, 0], f[:, 1], f[:, 2]
        fy = (L + 16.0) / 116.0
        fx = a / 500.0 + fy
        fz = fy - b / 200.0
        d = 6.0 / 29.0
        xyz = np.stack([
            cls._inv_f(fx, d) * cls.D65[0],
            cls._inv_f(fy, d) * cls.D65[1],
            cls._inv_f(fz, d) * cls.D65[2]
        ], -1)
        rgb = xyz @ cls.M_XYZ2RGB.T
        return np.clip(rgb, 0, 1).reshape(h, w, 3)
