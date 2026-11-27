"""Classical image-processing algorithms implemented from scratch with NumPy; no OpenCV image-processing functions.

Input images: uint8 ndarray, gray HxW or BGR HxWx3. Linear filters
and derivatives return float64 to keep precision and sign. Convert to uint8 only when saving an image.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _image(image, color=None):
    """Check the image convention before computing."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.size == 0:
        raise ValueError('Expected a nonempty uint8 image')
    valid = image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)
    if not valid or (color is True and image.ndim != 3) or (color is False and image.ndim != 2):
        raise ValueError('Expected HxW gray or HxWx3 BGR image with the required channels')


def to_uint8(values):
    """Round and clip to the valid range before casting, to avoid uint8 overflow."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def bgr_to_gray(image):
    _image(image, color=True)
    b, g, r = np.moveaxis(image.astype(np.float64), -1, 0)
    return to_uint8(.114 * b + .587 * g + .299 * r)


def linear_transform(image, alpha=1.2, beta=-30):
    _image(image)
    # Cast before multiplying/adding so the result does not wrap modulo 256.
    return to_uint8(alpha * image.astype(np.float64) + beta)


def gamma_transform(image, gamma=.6):
    _image(image)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and positive')
    return to_uint8(255 * (image.astype(np.float64) / 255) ** gamma)


def equalize_histogram(image):
    _image(image, color=False)
    hist = np.bincount(image.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    minimum = cdf[np.flatnonzero(hist)[0]]
    if minimum == image.size:
        return image.copy()  # Constant image: avoid dividing by 0 and keep the image unchanged.
    # OpenCV subtracts the smallest nonzero CDF value; this differs from the plain CDF formula in the slides.
    scale = np.float32(255.0 / (image.size - minimum))
    lut = to_uint8((cdf - minimum).astype(np.float32) * scale)
    return lut[image]


def _size(size):
    if len(size) != 2 or any(not isinstance(v, (int, np.integer)) or v <= 0 for v in size):
        raise ValueError('size must be positive integer (width, height)')
    return size


def resize_nearest(image, size):
    """Index convention of cv2.INTER_NEAREST: floor(x_d * W_s / W_d)."""
    _image(image)
    width, height = _size(size)
    y = np.minimum(np.floor(np.arange(height) * image.shape[0] / height).astype(int), image.shape[0] - 1)
    x = np.minimum(np.floor(np.arange(width) * image.shape[1] / width).astype(int), image.shape[1] - 1)
    return image[y[:, None], x[None, :]].copy()


def _bilinear(image, x, y, border):
    """Four-neighbour interpolation; each neighbour has its own border handling."""
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - x0, y - y0
    result = np.zeros(x.shape + image.shape[2:], dtype=np.float64)
    for xx, yy, weight in (
        (x0, y0, (1-dx)*(1-dy)), (x0+1, y0, dx*(1-dy)),
        (x0, y0+1, (1-dx)*dy), (x0+1, y0+1, dx*dy),
    ):
        values = image[np.clip(yy, 0, image.shape[0]-1), np.clip(xx, 0, image.shape[1]-1)].astype(float)
        if border == 'constant':
            valid = (xx >= 0) & (xx < image.shape[1]) & (yy >= 0) & (yy < image.shape[0])
            values *= valid[..., None] if image.ndim == 3 else valid
        result += values * (weight[..., None] if image.ndim == 3 else weight)
    return to_uint8(result)


def resize_bilinear(image, size):
    _image(image)
    width, height = _size(size)
    # Pixel centres: inverse mapping with half-pixel offsets; resize uses a replicated border.
    x = (np.arange(width) + .5) * image.shape[1] / width - .5
    y = (np.arange(height) + .5) * image.shape[0] / height - .5
    xx, yy = np.meshgrid(x, y)
    return _bilinear(image, xx, yy, 'replicate')


def rotation_matrix(center, angle):
    """Forward 2x3 matrix; a positive angle is counter-clockwise on the image."""
    cx, cy = center
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s, (1-c)*cx-s*cy], [-s, c, s*cx+(1-c)*cy]])


def warp_affine(image, matrix, size):
    """Source-to-destination matrix; inverse mapping + bilinear, constant border 0."""
    _image(image)
    width, height = _size(size)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError('matrix must be finite 2x3')
    inverse = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))
    yy, xx = np.indices((height, width), dtype=float)
    sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
    sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
    return _bilinear(image, sx, sy, 'constant')


def _kernel_size(k):
    if not isinstance(k, (int, np.integer)) or k < 1 or k % 2 != 1:
        raise ValueError('kernel size must be a positive odd integer')


def correlate(image, kernel):
    """2D correlation with reflect padding (OpenCV BORDER_REFLECT_101).

    Loops only over the kernel coefficients; the summation over the whole image uses NumPy. This is
    correlation (the kernel is not flipped), matching the OpenCV filter2D/Sobel convention.
    """
    _image(image, color=False)
    kernel = np.asarray(kernel, dtype=float)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError('kernel must be square')
    k = kernel.shape[0]
    _kernel_size(k)
    p = k // 2
    padded = np.pad(image.astype(float), p, mode='reflect')
    height, width = image.shape
    out = np.zeros(image.shape, dtype=float)
    for row in range(k):
        for col in range(k):
            out += kernel[row, col] * padded[row:row+height, col:col+width]
    return out


def mean_filter(image, k=5):
    _kernel_size(k)
    return correlate(image, np.full((k, k), 1.0 / (k*k)))


def gaussian_kernel(k=5, sigma=1.2):
    _kernel_size(k)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    axis = np.arange(k, dtype=float) - k//2
    kernel = np.exp(-(axis[:, None]**2 + axis[None, :]**2) / (2*sigma*sigma))
    return kernel / kernel.sum()  # Normalize so the weights sum to 1.


def gaussian_filter(image, k=5, sigma=1.2):
    return correlate(image, gaussian_kernel(k, sigma))


def median_filter(image, k=5):
    _image(image, color=False)
    _kernel_size(k)
    # OpenCV medianBlur uses BORDER_REPLICATE; do not use reflect here.
    padded = np.pad(image, k//2, mode='edge')
    windows = sliding_window_view(padded, (k, k))
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


def sobel(image):
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    return correlate(image, kernel_x), correlate(image, kernel_x.T)


def laplacian(image):
    # Ksize=1 in cv2.Laplacian corresponds to this four-neighbour stencil.
    return correlate(image, [[0, 1, 0], [1, -4, 1], [0, 1, 0]])
