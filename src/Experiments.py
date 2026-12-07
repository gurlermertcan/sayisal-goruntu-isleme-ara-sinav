from time import perf_counter
import json

import numpy as np
from .Data import Data
from .Evaluation import Evaluation
from .Morphology import Morphology
from .Preprocessing import Preprocessing
from .Segmentation import Segmentation


class Experiments:
    def __init__(self):
        self._data = Data()
        self._evaluation = Evaluation()
        self._morphology = Morphology()
        self._preprocessing = Preprocessing()
        self._segmentation = Segmentation()

    def run_pipeline(self, image, config, return_stages=False):
        transformed = self._preprocessing.transform_intensity(image, config)
        filtered = self._preprocessing.filter_image(transformed, config)
        mask = self._segmentation.segment_image(filtered, config)
        cleaned = self._morphology.apply_morphology(mask, config)
        labels = self._segmentation.label_cells(cleaned, config)
        count = self._data.count_positive_ids(labels)
        if return_stages:
            return count, [transformed, filtered, mask, cleaned, labels]
        return count

    def timed_count(self, image, config, repeats=3):
        if repeats < 1:
            raise ValueError('En az bir süre tekrarı gerekli')
        self.run_pipeline(image, config)
        durations, counts = [], []
        for repeat in range(repeats):
            start = perf_counter()
            counts.append(self.run_pipeline(image, config))
            durations.append((perf_counter() - start) * 1000)
        if len(set(counts)) != 1:
            raise RuntimeError('Tekrarlarda tahmin değişti')
        return counts[0], float(np.median(durations))

    def evaluate_configuration(self, rows, references, config, data_root, repeats=3):
        predictions, truth, times, details = [], [], [], []
        for row in rows:
            if row['group'] == 'test' or row['sequence'] != '01':
                raise ValueError('Bu karşılaştırma yalnız geliştirme/doğrulama içindir')
            image = self._data.read_image(data_root, row)
            count, elapsed = self.timed_count(image, config, repeats)
            reference = references[int(row['frame'])]
            predictions.append(count)
            truth.append(reference)
            times.append(elapsed)
            details.append(dict(experiment=config['id'], filename=row['filename'],
                frame=int(row['frame']), group=row['group'], reference=reference,
                prediction=count, absolute_error=abs(count - reference), time_ms=elapsed))
        summary = self._evaluation.metrics(predictions, truth)
        summary['mean_time_ms'] = float(np.mean(times))
        return summary, details

    def run_experiments(self, rows, references, configs, data_root, repeats=3):
        development = [row for row in rows if row['group'] == 'development']
        results, details = [], []
        for name, config in configs.items():
            summary, per_frame = self.evaluate_configuration(
                development, references, config, data_root, repeats)
            result = dict(experiment=name, parent=config['parent'], change=config['change'],
                intensity=config['intensity'], filter=config['filter'],
                segmentation=config['segmentation'], morphology='+'.join(config['morphology']),
                parameters=json.dumps(config, ensure_ascii=False), **summary)
            results.append(result)
            details.extend(per_frame)
        by_id = {row['experiment']: row for row in results}
        for row in results:
            parent = row['parent']
            delta = 0.0
            if parent:
                delta = row['mae'] - by_id[parent]['mae']
            row['mae_delta_vs_parent'] = delta
        return results, details

    def select_candidates(self, configs, development_results):
        families = {'global': [], 'adaptive': [], 'watershed': []}
        for result in development_results:
            config = configs[result['experiment']]
            if config['watershed']:
                family = 'watershed'
            elif config['segmentation'] == 'adaptive':
                family = 'adaptive'
            else:
                family = 'global'
            families[family].append(result)
        candidates = []
        for family, eligible in families.items():
            if not eligible:
                raise ValueError('Bu ailede aday yok: ' + family)
            chosen = min(eligible, key=lambda row: (
                float(row['mae']), float(row['rmse']), row['experiment']))
            candidates.append(configs[chosen['experiment']])
        return candidates

    def validate_candidates(self, rows, references, candidates, data_root, repeats=3):
        validation = [row for row in rows if row['group'] == 'validation']
        results, details = [], []
        for config in candidates:
            summary, per_frame = self.evaluate_configuration(
                validation, references, config, data_root, repeats)
            complexity = int(config['intensity'] != 'original')
            complexity += int(config['filter'] != 'none')
            complexity += len(config['morphology'])
            complexity += int(config['fill_holes']) + int(config['watershed'])
            results.append(dict(pipeline=config['id'], complexity=complexity, **summary))
            details.extend(per_frame)
        chosen = self.select_final(results)
        for result in results:
            result['selected'] = result['pipeline'] == chosen['pipeline']
        return results, details, chosen['pipeline']

    def select_final(self, validation_results):
        return min(validation_results, key=lambda row: (
            float(row['mae']), float(row['rmse']), float(row['mean_time_ms']),
            int(row['complexity'])))
