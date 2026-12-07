import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure


class Preprocessing:
    def transform_intensity(self, image, config):
        result = image.astype(np.float32) / float(np.iinfo(image.dtype).max)
        method = config['intensity']
        if method == 'original':
            return result
        if method == 'stretch':
            low, high = np.percentile(result, config['percentiles'])
            if high <= low:
                return np.zeros_like(result)
            return np.clip((result - low) / (high - low), 0, 1).astype(np.float32)
        if method == 'equalize':
            return exposure.equalize_hist(result, nbins=4096).astype(np.float32)
        if method == 'clahe':
            return exposure.equalize_adapthist(
                result, kernel_size=config['clahe_kernel'],
                clip_limit=config['clip_limit'], nbins=256).astype(np.float32)
        raise ValueError('Bilinmeyen yoğunluk dönüşümü: ' + method)

    def filter_image(self, image, config):
        method = config['filter']
        size = config['filter_size']
        if method == 'none':
            return image.copy()
        if method == 'gaussian':
            return cv2.GaussianBlur(image, (size, size), sigmaX=config['sigma'],
                                    borderType=cv2.BORDER_REFLECT_101)
        if method == 'median':
            return ndi.median_filter(image, size=size, mode='reflect')
        if method == 'sharpen':
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            response = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
            return np.clip(response, 0, 1)
        raise ValueError('Bilinmeyen filtre: ' + method)
