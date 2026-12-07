from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import re
import subprocess
import zipfile

import numpy as np
import tifffile
from .Data import Data


class Evaluation:
    def __init__(self):
        self._data = Data()

    def metrics(self, predictions, references):
        if len(predictions) != len(references) or not len(predictions):
            raise ValueError('Boş olmayan, eş uzunlukta tahmin ve referans gerekli')
        errors = np.array(predictions, dtype=float) - np.array(references, dtype=float)
        return dict(mae=float(np.mean(np.abs(errors))),
                    rmse=float(np.sqrt(np.mean(errors ** 2))),
                    bias=float(np.mean(errors)), exact_accuracy=float(np.mean(errors == 0)))

    def file_hash(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def verify_local_lock(self, project_root):
        root = Path(project_root)
        manifest = self._data.read_json(root / 'artifacts' / 'lock_manifest.json')
        for name, expected in manifest['sha256'].items():
            if self.file_hash(root / name) != expected:
                raise RuntimeError('Kilitli dosya değişmiş: ' + name)
        return manifest

    def _git(self, project_root, *arguments):
        result = subprocess.run(['git', '-C', str(project_root), *arguments], check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout.decode('utf-8').strip()

    def verify_github_lock(self, project_root):
        root = Path(project_root)
        manifest = self.verify_local_lock(root)
        receipt_path = root / 'artifacts' / 'github_lock_receipt.json'
        if not receipt_path.exists():
            raise RuntimeError('GitHub kilit kaydı yok. Test referansları kapalı kalır.')
        receipt = self._data.read_json(receipt_path)
        commit, branch = receipt['commit'], receipt['branch']
        if not re.fullmatch(r'[0-9a-f]{40}', commit):
            raise RuntimeError('Geçersiz kilit commit kimliği')
        remote = self._git(root, 'remote', 'get-url', 'origin')
        if not re.fullmatch(r'(https://github\.com/|git@github\.com:)[\w.-]+/[\w.-]+(?:\.git)?', remote):
            raise RuntimeError('origin bir GitHub deposu değil')
        remote_head = self._git(root, 'ls-remote', 'origin', 'refs/heads/' + branch).split()
        if not remote_head:
            raise RuntimeError('GitHub dalı bulunamadı')
        self._git(root, 'fetch', '--quiet', 'origin', 'refs/heads/' + branch)
        self._git(root, 'merge-base', '--is-ancestor', commit, remote_head[0])
        locked_names = list(manifest['sha256']) + ['artifacts/lock_manifest.json']
        for name in locked_names:
            blob = subprocess.run(['git', '-C', str(root), 'show', commit + ':' + name],
                                  check=True, stdout=subprocess.PIPE).stdout
            if blob != (root / name).read_bytes():
                raise RuntimeError('GitHub kilit commitinde farklı dosya: ' + name)
        tracked = self._git(root, 'ls-tree', '-r', '--name-only', commit).splitlines()
        for name in tracked:
            path = Path(name)
            forbidden_suffixes = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.pdf', '.zip', '.npz'}
            if path.suffix.lower() in forbidden_suffixes or 'data' in path.parts:
                raise RuntimeError('GitHub commitinde veri/görsel dosyası var: ' + name)
            if path.suffix == '.ipynb':
                notebook = json.loads(self._git(root, 'show', commit + ':' + name))
                for cell in notebook['cells']:
                    if cell.get('outputs'):
                        raise RuntimeError('GitHub notebook çıktıları temizlenmeli: ' + name)
        return receipt

    def record_uploaded_lock(self, project_root, branch):
        root = Path(project_root)
        self.verify_local_lock(root)
        target = root / 'artifacts' / 'github_lock_receipt.json'
        if target.exists():
            return self.verify_github_lock(root)
        commit = self._git(root, 'rev-parse', 'HEAD')
        remote_head = self._git(root, 'ls-remote', 'origin', 'refs/heads/' + branch).split()
        if not remote_head or remote_head[0] != commit:
            raise RuntimeError('HEAD henüz GitHub dalına yüklenmemiş')
        receipt = dict(commit=commit, branch=branch, origin=self._git(root, 'remote', 'get-url', 'origin'))
        self._data.write_json(target, receipt)
        return self.verify_github_lock(root)

    def lock_test_predictions(self, project_root, data_root, rows, final):
        root = Path(project_root)
        artifacts = root / 'artifacts'
        target = artifacts / 'test_predictions_locked.csv'
        if target.exists():
            return self._data.read_csv(target)
        if (artifacts / 'test_results.csv').exists() or (artifacts / 'test_evaluation_audit.json').exists():
            raise RuntimeError('Test geçmişi varken yeni tahmin kilidi oluşturulmaz')
        from .Experiments import Experiments
        experiments = Experiments()
        predictions = []
        for row in rows:
            if row['group'] != 'test':
                continue
            image = self._data.read_image(data_root, row)
            baseline, baseline_time = experiments.timed_count(image, final['baseline'], final['timing']['repeats'])
            count, elapsed = experiments.timed_count(image, final['final'], final['timing']['repeats'])
            predictions.append(dict(filename=row['filename'], frame=int(row['frame']),
                sequence=row['sequence'], block=row['block'], seed=final['seed'],
                baseline_prediction=baseline, final_prediction=count,
                baseline_time_ms=baseline_time, final_time_ms=elapsed))
        if len(predictions) != 15:
            raise ValueError('Tam 15 test tahmini gerekli')
        self._data.write_csv(target, predictions)
        return predictions

    def evaluate_test(self, project_root):
        root = Path(project_root)
        receipt = self.verify_github_lock(root)
        artifacts = root / 'artifacts'
        results_path = artifacts / 'test_results.csv'
        if results_path.exists():
            return self._data.read_csv(results_path), self._data.read_csv(artifacts / 'test_metrics.csv')
        audit_path = artifacts / 'test_evaluation_audit.json'
        if audit_path.exists():
            raise RuntimeError('Önceki test okuma girişimi kayıtlı; otomatik tekrar durduruldu')
        audit = dict(verified_lock_commit=receipt['commit'],
            reference_access_started_at=datetime.now(timezone.utc).isoformat(),
            state='reference_access_started', note='Bu kayıt yeni bir kilitle sıfırlanamaz.')
        self._data.write_json(audit_path, audit)
        predictions = self._data.read_csv(artifacts / 'test_predictions_locked.csv')
        results = []
        with zipfile.ZipFile(root / 'data' / 'Fluo-N2DH-GOWT1.zip') as archive:
            for row in predictions:
                name = f"Fluo-N2DH-GOWT1/02_GT/TRA/man_track{int(row['frame']):03d}.tif"
                labels = tifffile.imread(io.BytesIO(archive.read(name)))
                reference = self._data.count_positive_ids(labels)
                baseline = int(row['baseline_prediction'])
                final = int(row['final_prediction'])
                results.append(dict(frame=int(row['frame']), filename=row['filename'],
                    block=int(row['block']), reference=reference,
                    baseline_prediction=baseline, final_prediction=final,
                    baseline_absolute_error=abs(baseline - reference),
                    final_absolute_error=abs(final - reference),
                    baseline_time_ms=float(row['baseline_time_ms']),
                    final_time_ms=float(row['final_time_ms'])))
        summaries = []
        references = [row['reference'] for row in results]
        for method in ('baseline', 'final'):
            counts = [row[method + '_prediction'] for row in results]
            summary = self.metrics(counts, references)
            summary['mean_time_ms'] = float(np.mean([row[method + '_time_ms'] for row in results]))
            summaries.append(dict(method=method, **summary))
        self._data.write_csv(results_path, results)
        self._data.write_csv(artifacts / 'test_metrics.csv', summaries)
        audit['state'] = 'completed'
        self._data.write_json(audit_path, audit)
        return results, summaries
