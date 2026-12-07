from pathlib import Path
import csv
import hashlib
import json
import urllib.request
import zipfile

import numpy as np
import tifffile


class Data:
    def read_csv(self, path):
        with Path(path).open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))

    def write_csv(self, path, rows):
        if not rows:
            raise ValueError('Boş sonuç tablosu yazılmadı')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def read_json(self, path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def write_json(self, path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

    def read_image(self, data_root, row):
        if row['sequence'] not in ('01', '02'):
            raise ValueError('Ham görüntü sekansı 01 veya 02 olmalı')
        filename = row['filename']
        if Path(filename).name != filename or not filename.startswith('t'):
            raise ValueError('Ham kare dosya adı bekleniyor')
        image = tifffile.imread(Path(data_root) / row['sequence'] / filename)
        if image.ndim != 2 or not np.issubdtype(image.dtype, np.integer):
            raise ValueError('İki boyutlu tamsayı gri görüntü bekleniyor')
        return image

    def frame_numbers(self, data_root, sequence):
        files = (Path(data_root) / sequence).glob('t*.tif')
        return sorted(int(path.stem[1:]) for path in files)

    def choose_frames(self, data_root, seed, gap=5, max_attempts=10000):
        rng = np.random.default_rng(seed)
        first = np.array(self.frame_numbers(data_root, '01'))
        second = self.frame_numbers(data_root, '02')
        if len(first) < 15 or len(second) < 25:
            raise ValueError('Kare seçimi için yeterli veri yok')
        for attempt in range(max_attempts):
            validation = np.sort(rng.choice(first, size=5, replace=False))
            eligible = []
            for frame in first:
                if all(abs(int(frame) - int(value)) >= gap + 1 for value in validation):
                    eligible.append(int(frame))
            if len(eligible) >= 10:
                development = sorted(rng.choice(eligible, size=10, replace=False).tolist())
                break
        else:
            raise ValueError(f'{max_attempts} deterministik denemede geliştirme seçilemedi')
        starts = []
        for start in second:
            if all(start + offset in second for offset in range(5)):
                starts.append(start)
        if len(starts) < 3:
            raise ValueError('Üç farklı beşli blok başlangıcı bulunamadı')
        for block_attempt in range(max_attempts):
            chosen_starts = sorted(rng.choice(starts, size=3, replace=False).tolist())
            valid = True
            for index in range(2):
                previous_end = chosen_starts[index] + 4
                if chosen_starts[index + 1] - previous_end < gap + 1:
                    valid = False
            if valid:
                break
        else:
            raise ValueError(f'{max_attempts} deterministik denemede test blokları seçilemedi')
        rows = []
        for group, frames in [('development', development), ('validation', validation)]:
            for frame in frames:
                rows.append(dict(filename=f't{frame:03d}.tif', frame=int(frame),
                                 sequence='01', group=group, block='', seed=seed))
        for block, start in enumerate(chosen_starts, start=1):
            for frame in range(start, start + 5):
                rows.append(dict(filename=f't{frame:03d}.tif', frame=frame,
                                 sequence='02', group='test', block=block, seed=seed))
        self.verify_frames(rows, gap)
        audit = dict(seed=seed, development_attempt=attempt + 1, test_attempt=block_attempt + 1,
                     rule=f'abs(dev-val)>={gap+1}; next_start-prev_end>={gap+1}',
                     validation_first=True, numpy_version=np.__version__)
        return rows, audit

    def verify_frames(self, rows, gap=5):
        groups = {}
        for name in ('development', 'validation', 'test'):
            groups[name] = [row for row in rows if row['group'] == name]
        if [len(groups[name]) for name in groups] != [10, 5, 15]:
            raise ValueError('Geliştirme/doğrulama/test sayıları 10/5/15 olmalı')
        identities = {(row['sequence'], int(row['frame'])) for row in rows}
        if len(identities) != 30:
            raise ValueError('Seçilen kareler çakışıyor')
        for row in rows:
            expected = '02' if row['group'] == 'test' else '01'
            if row['sequence'] != expected:
                raise ValueError('Veri grubunun sekansı yanlış')
        for development in groups['development']:
            for validation in groups['validation']:
                if abs(int(development['frame']) - int(validation['frame'])) < gap + 1:
                    raise ValueError('Geliştirme/doğrulama zamansal boşluğu yetersiz')
        previous_end = None
        for block in ('1', '2', '3'):
            frames = sorted(int(row['frame']) for row in groups['test']
                            if str(row['block']) == block)
            if len(frames) != 5 or frames != list(range(frames[0], frames[0] + 5)):
                raise ValueError('Her test bloğu beş ardışık kare olmalı')
            if previous_end is not None and frames[0] - previous_end < gap + 1:
                raise ValueError('Test blokları arasında yeterli boşluk yok')
            previous_end = frames[-1]

    def count_positive_ids(self, labels):
        return int(np.count_nonzero(np.unique(labels) > 0))

    def read_development_labels(self, data_root, row):
        if row['sequence'] != '01' or row['group'] == 'test':
            raise ValueError('Test referansı yalnız değerlendirme kapısından sonra okunabilir')
        filename = f"man_track{int(row['frame']):03d}.tif"
        return tifffile.imread(Path(data_root) / '01_GT' / 'TRA' / filename)

    def development_references(self, data_root, rows):
        references, details = {}, []
        for row in rows:
            if row['group'] == 'test':
                continue
            labels = self.read_development_labels(data_root, row)
            ids = np.unique(labels)
            count = self.count_positive_ids(labels)
            references[int(row['frame'])] = count
            details.append(dict(filename=row['filename'], group=row['group'], reference=count,
                positive_ids=';'.join(str(value) for value in ids if value > 0),
                note='TRA kimlik sayısı; piksel segmentasyon gerçeği değildir'))
        return references, details

    def inspect_images(self, data_root, rows):
        statistics = []
        for row in rows:
            if row['group'] == 'test':
                continue
            image = self.read_image(data_root, row)
            statistics.append(dict(filename=row['filename'], group=row['group'],
                width=image.shape[1], height=image.shape[0], dtype=str(image.dtype),
                minimum=int(image.min()), maximum=int(image.max()),
                p01=float(np.percentile(image, 1)), p99=float(np.percentile(image, 99)),
                mean=float(image.mean()), std=float(image.std())))
        return statistics

    def prepare_data(self, project_root):
        folder = Path(project_root) / 'data'
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / 'Fluo-N2DH-GOWT1.zip'
        url = 'https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip'
        if not archive.exists():
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as source:
            members = []
            for name in source.namelist():
                parts = Path(name).parts
                if '..' in parts or Path(name).is_absolute():
                    raise ValueError('Arşivde geçersiz dosya yolu')
                if len(parts) < 2 or parts[1] not in ('01', '02', '01_GT'):
                    continue
                if parts[1] == '01_GT' and len(parts) >= 3 and parts[2] != 'TRA':
                    continue
                if not (folder / name).exists():
                    members.append(name)
            source.extractall(folder, members=members)
        return dict(url=url, bytes=archive.stat().st_size,
                    sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    test_reference_content_read=False)
