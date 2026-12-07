import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, segmentation


class Segmentation:
    def segment_image(self, image, config):
        if config['segmentation'] == 'otsu':
            threshold = filters.threshold_otsu(image, nbins=4096)
        elif config['segmentation'] == 'fixed':
            threshold = config['threshold']
        elif config['segmentation'] == 'adaptive':
            threshold = filters.threshold_local(
                image, config['block_size'], method='gaussian',
                offset=config['offset'], mode='reflect')
        else:
            raise ValueError('Bilinmeyen segmentasyon: ' + config['segmentation'])
        return image > threshold

    def remove_small_regions(self, labels, minimum):
        sizes = np.bincount(labels.ravel())
        keep = sizes >= minimum
        keep[0] = False
        result = labels.copy()
        result[~keep[labels]] = 0
        return result

    def label_cells(self, mask, config):
        labels = measure.label(mask, connectivity=2)
        labels = self.remove_small_regions(labels, config['min_area'])
        if config['watershed'] and np.any(labels):
            clean_mask = labels > 0
            distance = ndi.distance_transform_edt(clean_mask)
            coordinates = feature.peak_local_max(
                distance, min_distance=config['peak_distance'], threshold_abs=1,
                labels=labels, exclude_border=False)
            markers = np.zeros(mask.shape, dtype=np.int32)
            for index, (y, x) in enumerate(coordinates, start=1):
                markers[y, x] = index
            labels = segmentation.watershed(
                -distance, markers, mask=clean_mask, connectivity=np.ones((3, 3)))
            labels = self.remove_small_regions(labels, config['min_area'])
        return labels
