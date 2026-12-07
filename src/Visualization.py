from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from skimage import exposure, measure, segmentation
from .Data import Data
from .Experiments import Experiments
from .Preprocessing import Preprocessing


class Visualization:
    def __init__(self):
        self._data = Data()
        self._experiments = Experiments()
        self._preprocessing = Preprocessing()

    def save_figure(self, figure, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches='tight')

    def overlay_labels(self, axis, image, labels, title):
        shown = exposure.rescale_intensity(image.astype(float), out_range=(0, 1))
        axis.imshow(segmentation.mark_boundaries(shown, labels, color=(1, 0.2, 0.1)))
        for serial, region in enumerate(measure.regionprops(labels), start=1):
            y, x = region.centroid
            axis.text(x, y, str(serial), color='yellow', fontsize=5, ha='center')
        axis.set_title(title, fontsize=8)
        axis.axis('off')

    def plot_intensity_comparison(self, image, base_config):
        methods = ['original', 'stretch', 'equalize', 'clahe']
        figure, axes = plt.subplots(2, 4, figsize=(12, 5))
        titles = ['Özgün / tip üst sınırı', 'Stretch p1–p99.5',
                  'HE / 4096 kutu', 'CLAHE / 64, clip=0.01']
        for column, method in enumerate(methods):
            config = deepcopy(base_config)
            config['intensity'] = method
            result = self._preprocessing.transform_intensity(image, config)
            axes[0, column].imshow(result, cmap='gray')
            axes[0, column].set_title(titles[column], fontsize=8)
            axes[0, column].axis('off')
            axes[1, column].hist(result.ravel(), bins=128, range=(0, 1), log=True)
            axes[1, column].set_xlabel('Yoğunluk [0,1]')
        figure.tight_layout()
        return figure

    def plot_segmentation_comparison(self, image, configs, experiment_ids):
        columns = 4
        rows = int(np.ceil(len(experiment_ids) / columns))
        figure, axes = plt.subplots(rows, columns, figsize=(12, rows * 3.3), squeeze=False)
        short = {'erosion': 'er', 'dilation': 'di', 'opening': 'op', 'closing': 'cl'}
        for axis, name in zip(axes.flat, experiment_ids):
            config = configs[name]
            count, stages = self._experiments.run_pipeline(image, config, True)
            operations = '→'.join(short[value] for value in config['morphology']) or 'yok'
            watershed = 'yok'
            if config['watershed']:
                watershed = 'd=' + str(config['peak_distance'])
            title = (f"{name}: {config['segmentation']} / {config['filter']} {config['filter_size']}\n"
                     f"{operations} SE{config['morph_size']} / WS {watershed}\nn={count}")
            self.overlay_labels(axis, image, stages[-1], title)
        for axis in list(axes.flat)[len(experiment_ids):]:
            axis.axis('off')
        figure.subplots_adjust(wspace=.25, hspace=.4)
        return figure

    def plot_stages(self, image, config):
        count, stages = self._experiments.run_pipeline(image, config, True)
        operations = '→'.join(config['morphology']) or 'yok'
        titles = ['Özgün', f"{config['intensity']} / {config['percentiles']}",
                  f"{config['filter']} / k={config['filter_size']}",
                  config['segmentation'], 'Morfoloji: ' + operations, f'Etiket / n={count}']
        figure, axes = plt.subplots(2, 3, figsize=(11, 7))
        for index, (axis, output, title) in enumerate(zip(axes.flat, [image] + stages, titles)):
            if index == 5:
                self.overlay_labels(axis, image, output, title)
            else:
                axis.imshow(output, cmap='gray')
                axis.set_title(title, fontsize=9)
                axis.axis('off')
        figure.tight_layout()
        return figure

    def plot_development_review(self, rows, references, final, data_root, page):
        development = [row for row in rows if row['group'] == 'development']
        selected = development[page * 5:page * 5 + 5]
        figure, axes = plt.subplots(len(selected), 3, figsize=(10, len(selected) * 3), squeeze=False)
        for index, row in enumerate(selected):
            image = self._data.read_image(data_root, row)
            truth = self._data.read_development_labels(data_root, row)
            title = row['filename'] + f" TRA n={references[int(row['frame'])]}"
            self.overlay_labels(axes[index, 0], image, truth, title)
            for column, method in enumerate(('baseline', 'final'), start=1):
                count, stages = self._experiments.run_pipeline(image, final[method], True)
                self.overlay_labels(axes[index, column], image, stages[-1], method + f' n={count}')
        figure.tight_layout()
        return figure

    def annotation_diagnostics(self, rows, config, data_root):
        audit = []
        for row in rows:
            if row['group'] != 'development':
                continue
            image = self._data.read_image(data_root, row)
            truth = self._data.read_development_labels(data_root, row)
            count, stages = self._experiments.run_pipeline(image, config, True)
            labels = stages[-1]
            regions = measure.regionprops(truth)
            marker_labels = []
            for region in regions:
                y, x = region.centroid
                marker_labels.append(int(labels[int(round(y)), int(round(x))]))
            positives = [value for value in marker_labels if value > 0]
            audit.append(dict(filename=row['filename'], reference=len(regions), prediction=count,
                reference_centers_on_background=marker_labels.count(0),
                shared_positive_center_labels=len(positives) - len(set(positives)),
                note='Tanısal merkez kontrolü; koyu hücre içi delikler etkiler. Kaçırılan hücre, IoU veya Dice ölçümü değildir.'))
        return audit

    def plot_temporal(self, results, include_reference=True):
        figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for block, axis in enumerate(axes, start=1):
            subset = [row for row in results if int(row['block']) == block]
            frames = [int(row['frame']) for row in subset]
            series = [('baseline_prediction', 'Baseline'), ('final_prediction', 'Nihai')]
            if include_reference:
                series.insert(0, ('reference', 'Gerçek'))
            for name, label in series:
                axis.plot(frames, [int(row[name]) for row in subset], marker='o', label=label)
            axis.set_title(f'Blok {block}' + ('' if include_reference else ' — referans kapalı'))
            axis.set_xticks(frames)
            axis.set_xlabel('Kare')
            axis.set_ylabel('Hücre sayısı')
            axis.legend(fontsize=7)
            axis.grid(alpha=.2)
        figure.tight_layout()
        return figure

    def plot_test_examples(self, results, config, data_root):
        ordered = sorted(results, key=lambda row: (int(row['final_absolute_error']), int(row['frame'])))
        examples = [ordered[0], ordered[-1], ordered[len(ordered) // 2]]
        figure, axes = plt.subplots(1, 3, figsize=(11, 4))
        for axis, row in zip(axes, examples):
            image = self._data.read_image(data_root, dict(sequence='02', filename=row['filename']))
            count, stages = self._experiments.run_pipeline(image, config, True)
            if count != int(row['final_prediction']):
                raise RuntimeError('Kilitli tahmin yeniden üretilemedi')
            title = f"{row['filename']} gerçek={row['reference']}\ntahmin={count}, hata={row['final_absolute_error']}"
            self.overlay_labels(axis, image, stages[-1], title)
        figure.tight_layout()
        return figure

    def plot_pipeline(self, config):
        figure, axis = plt.subplots(figsize=(8, 3.6))
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 5)
        axis.axis('off')
        labels = ['Özgün gri görüntü\n1024×1024',
                  f"{config['intensity']}\np{config['percentiles'][0]}–p{config['percentiles'][1]}",
                  f"{config['filter']}\n{config['filter_size']}×{config['filter_size']} kernel",
                  f"{config['segmentation']} → 8-komşu etiket\nAlan ≥ {config['min_area']} piksel",
                  'Benzersiz pozitif\netiket sayısı']
        positions = [(0.2, 3), (3.6, 3), (7, 3), (7, .5), (3.6, .5)]
        for text, (x, y) in zip(labels, positions):
            axis.add_patch(FancyBboxPatch((x, y), 2.7, 1.1, boxstyle='round,pad=0.08',
                                          facecolor='#e6eef7', edgecolor='#446987'))
            axis.text(x + 1.35, y + .55, text, ha='center', va='center', fontsize=9)
        arrows = [((2.9, 3.55), (3.55, 3.55)), ((6.3, 3.55), (6.95, 3.55)),
                  ((8.35, 2.95), (8.35, 1.65)), ((6.95, 1.05), (6.35, 1.05))]
        for start, end in arrows:
            axis.annotate('', xy=end, xytext=start,
                          arrowprops=dict(arrowstyle='->', color='#446987', lw=1.7))
        return figure
