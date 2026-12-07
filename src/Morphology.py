import cv2
import numpy as np
from scipy import ndimage as ndi


class Morphology:
    def apply_morphology(self, mask, config):
        result = mask.astype(np.uint8)
        size = config['morph_size']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        operations = {'erosion': cv2.MORPH_ERODE, 'dilation': cv2.MORPH_DILATE,
                      'opening': cv2.MORPH_OPEN, 'closing': cv2.MORPH_CLOSE}
        for operation in config['morphology']:
            result = cv2.morphologyEx(result, operations[operation], kernel,
                                    borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if config['fill_holes']:
            result = ndi.binary_fill_holes(result)
        return result.astype(bool)
