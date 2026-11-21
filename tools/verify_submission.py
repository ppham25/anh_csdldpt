"""Collect read-only MongoDB, retrieval, GUI and timing evidence for the report.

Run from the repository root with its Python environment. No quality labels are
created here. Existing development labels are reused by manage.evaluate.
"""
from pathlib import Path
import copy
import ctypes
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from PIL import ImageGrab
from database import Repository, file_hash, read_json, write_json
from search import BLOCKS, SearchEngine
import features
import image_processing as imaging

OUT = ROOT / 'data/evaluation/submission'


def environment():
    import winreg
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                'physical', 'available', 'page', 'page_available', 'virtual',
                'virtual_available', 'extended')]
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError('Cannot inspect physical memory')
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                       r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    write_json(OUT / 'environment.json', dict(cpu=cpu, logical_processors=os.cpu_count(),
        ram_bytes=memory.physical, ram_gib=round(memory.physical / 1024**3, 2),
        os=platform.platform(), python=platform.python_version(),
        packages={p: version(p) for p in (
            'numpy', 'Pillow', 'opencv-python', 'rembg', 'onnxruntime', 'pymongo')}))


def database_evidence():
    repository = Repository(mongodb=True)
    try:
        result = repository.verify_database()
        record = repository.db.pwh_body_features.find_one(
            {'_id': repository.sid + ':wine_0064'})
        image = repository.db.images.find_one({'_id': 'wine_0064'})
        sample = dict(
            database='wine_cbir_trial', active_snapshot=repository.sid,
            active_snapshot_verification=result,
            total_images=repository.db.images.count_documents({}),
            total_feature_documents=repository.db.pwh_body_features.count_documents({}),
            total_snapshots=repository.db.pwh_body_indexes.count_documents({}),
            image_example=dict(image_id=image['_id'],
                bytes=len(image['image']['bytes']), width=image['image']['width'],
                height=image['image']['height'], sha256=file_hash(repository.asset('wine_0064'))),
            feature_example=dict(image_id=record['image_id'], snapshot_id=record['snapshot_id'],
                dimensions={k: len(v) for k, v in record['record']['features'].items()}),
            feature_indexes=repository.db.pwh_body_features.index_information(),
            database_writes=0)
        write_json(OUT / 'database_readback.json', sample)
    finally:
        repository.close()
    import manage
    previous = ROOT / 'results/verification.json'
    checked = read_json(previous) if previous.exists() else {}
    if (checked.get('snapshot_id') == result['snapshot_id'] and
            checked.get('re_extracted') == 500 and checked.get('scalers_refitted') and
            checked.get('mongodb', {}).get('features') == 500):
        shutil.copyfile(previous, OUT / 'full_verification.json')
    else:
        manage.verify(OUT / 'full_verification.json', mongodb=True, full=True)


def retrieval(engine):
    repository, tree = engine.load()
    tree_times, scan_times, calls = [], [], []
    matches = 0
    for repeat in range(3):
        for i, record in enumerate(repository.snapshot['records']):
            query = tree.point(i)
            excluded = {r['id'] for r in repository.snapshot['records'] if r['sha'] == record['sha']}
            start = time.perf_counter()
            actual, count = tree.query(query, excluded=excluded)
            tree_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            distances = np.zeros(len(tree.ids), dtype=np.float64)
            for block, weight in zip(BLOCKS, tree.weights):
                delta = tree.blocks[block] - query[block]
                distances += weight * (np.abs(delta).sum(1) if block in ('hsv', 'pwh')
                                       else np.linalg.norm(delta, axis=1))
            expected = sorted((j for j, key in enumerate(tree.ids) if key not in excluded),
                              key=lambda j: (distances[j], tree.ids[j]))[:5]
            scan_times.append(time.perf_counter() - start)
            if [v[2] for v in actual] != expected or not np.allclose(
                    [v[0] for v in actual], distances[expected], atol=1e-12, rtol=0):
                raise AssertionError('Tree/NumPy mismatch')
            matches += 1
            calls.append(count)
        print(f'Retrieval repeat {repeat + 1}/3: verified', flush=True)
    result = dict(snapshot_id=repository.sid, queries=500, repeats=3, exact_matches=matches,
                  median_tree_seconds=statistics.median(tree_times),
                  median_numpy_scan_seconds=statistics.median(scan_times),
                  mean_tree_distance_calls=statistics.mean(calls),
                  tree_seconds=tree_times, numpy_scan_seconds=scan_times,
                  scope='Loaded RAM only; excludes MongoDB, extraction, model and export; '
                        'both include SHA exclusion and deterministic Top-5 sorting.')
    write_json(OUT / 'retrieval.json', result)


def masked_measurements():
    cases = read_json(ROOT / 'tests/fixtures/query_cases.json')['cases']
    by_id = {r['id']: r for r in cases}
    measurements = []
    engine = SearchEngine(mongodb=True)
    try:
        for index, case in enumerate(cases):
            folder = OUT / 'masked' / case['id']
            started = time.perf_counter()
            result = engine.search(image=ROOT / 'data' / case['image'],
                                   mask=ROOT / 'data' / case['mask'], output=folder)
            wall = time.perf_counter() - started
            assert result['state'] == 'success'
            assert [r['image_id'] for r in result['top5']] == [r['image_id'] for r in case['C70']]
            measurements.append(dict(mode='session_masked', query=case['id'], wall_seconds=wall,
                active_seconds=result['processing_until_result_export_seconds'],
                timings=result['timings'], cache=result['acceleration']))
        case = by_id['wine_0349']
        for i in range(3):
            started = time.perf_counter()
            result = engine.search(image=ROOT / 'data' / case['image'],
                mask=ROOT / 'data' / case['mask'], output=OUT / 'repeated' / str(i))
            measurements.append(dict(mode='session_repeat', query=case['id'],
                wall_seconds=time.perf_counter() - started,
                active_seconds=result['processing_until_result_export_seconds'],
                timings=result['timings'], cache=result['acceleration']))
    finally:
        engine.close()
    for key in ('add_032', 'wine_0349', 'demo_champagne'):
        case = by_id[key]
        folder = OUT / 'one_shot' / key
        command = [sys.executable, '-B', str(ROOT / 'src/app.py'), 'search', '--mongodb',
                   '--image', str(ROOT / 'data' / case['image']), '--mask',
                   str(ROOT / 'data' / case['mask']), '--output', str(folder)]
        started = time.perf_counter()
        completed = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', check=True)
        wall = time.perf_counter() - started
        result = read_json(folder / 'results.json')
        assert result['state'] == 'success'
        measurements.append(dict(mode='one_shot_masked', query=key, wall_seconds=wall,
            active_seconds=result['processing_until_result_export_seconds'],
            timings=result['timings'], cache=result['acceleration']))
    write_json(OUT / 'masked_measurements.json', measurements)
    return measurements


def automatic_gui():
    """Exercise the actual persistent GUI worker without supplying a mask."""
    from app import App, create_root
    root = create_root()
    root.withdraw()
    app = App(root)
    app.mongo.set(True)
    cases = {r['id']: r for r in read_json(ROOT / 'tests/fixtures/query_cases.json')['cases']}
    measurements = []
    try:
        for index, key in enumerate(('demo_green_rect', 'demo_champagne', 'demo_green_rect')):
            app.image = ROOT / 'data' / cases[key]['image']
            app.mask = None
            before = set((ROOT / 'results/queries').glob('*/results.json'))
            started = time.perf_counter()
            app.start()
            deadline = time.monotonic() + 300
            while app.process is not None:
                root.update()
                if time.monotonic() > deadline:
                    raise TimeoutError('Automatic GUI request exceeded 300 seconds')
                if getattr(app, 'review_window', None) is not None:
                    raise AssertionError('Known demonstration unexpectedly needs mask review')
                time.sleep(0.02)
            wall = time.perf_counter() - started
            paths = set((ROOT / 'results/queries').glob('*/results.json')) - before
            assert len(paths) == 1, paths
            path = paths.pop()
            result = read_json(path)
            assert result['state'] == 'success'
            assert result['source'] == 'MongoDB'
            assert 'mask_source' not in result['query']
            assert [r['image_id'] for r in result['top5']] == [r['image_id'] for r in cases[key]['C70']]
            target = OUT / f'automatic_{index}_{key}'
            shutil.copytree(path.parent, target)
            measurements.append(dict(mode='gui_automatic', query=key, wall_seconds=wall,
                active_seconds=result['processing_until_result_export_seconds'],
                timings=result['timings'], cache=result['acceleration']))
            if index == 1:
                # Capture only our own window; never the user's desktop.
                root.geometry('1320x900+40+40')
                root.deiconify()
                root.update()
                time.sleep(0.4)
                hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
                ImageGrab.grab(window=hwnd).save(OUT / 'gui_automatic_champagne.png')
                root.withdraw()
            print(f'Automatic GUI {index + 1}/3: {key} verified', flush=True)
        assert measurements[-1]['cache']['mask_cache_hit']
        assert measurements[-1]['cache']['feature_cache_hit']
    finally:
        app.close()
    write_json(OUT / 'automatic_gui_measurements.json', measurements)
    return measurements


def intermediate():
    repository = Repository()
    try:
        folder = ROOT / 'data/examples/demo_champagne'
        rgb, mask, provenance = imaging.read_query(folder / 'image.png', folder / 'mask.png')
        final, _ = imaging.resolve_mask(mask, rgb, repository.snapshot['known_masks'])
        query = features.extract(rgb, final)
        record = next(r for r in repository.snapshot['records'] if r['id'] == 'wine_0483')
        scaler = repository.snapshot['scalers']['shape']
        mean, std = scaler['mean'][0], scaler['std'][0]
        base = features.compute_color_shape_features(rgb, final)
        write_json(OUT / 'intermediate_champagne.json', dict(
            query='demo_champagne', candidate='wine_0483', source_sha256=provenance['source_sha256'],
            pixel_count=base['N'], bbox=base['bbox'],
            region_edges=base['hsv_regions']['region_edges'],
            query_features={k: v.tolist() for k, v in query.items()},
            candidate_features=record['features'], scalers=repository.snapshot['scalers'],
            aspect_ratio_example=dict(mean=mean, std=std, query_raw=float(query['shape'][0]),
                candidate_raw=record['features']['shape'][0],
                query_z=float((query['shape'][0] - mean) / std),
                candidate_z=float((record['features']['shape'][0] - mean) / std))))
    finally:
        repository.close()


def main():
    global OUT
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT / 'results/submission_evidence'),
                        help='Use a new directory; existing query results are never replaced.')
    OUT = Path(parser.parse_args().output).resolve()
    if any((OUT / name).exists() for name in ('masked', 'repeated', 'one_shot', 'benchmark.json')):
        raise ValueError('Choose a fresh output directory')
    OUT.mkdir(parents=True, exist_ok=True)
    environment()
    database_evidence()
    intermediate()
    engine = SearchEngine(mongodb=True)
    try:
        retrieval(engine)
    finally:
        engine.close()
    masked = masked_measurements()
    automatic = automatic_gui()
    one_shot = [v['wall_seconds'] for v in masked if v['mode'] == 'one_shot_masked']
    three_keys = {'add_032', 'wine_0349', 'demo_champagne'}
    paired = [v['wall_seconds'] for v in masked if v['mode'] == 'session_masked' and v['query'] in three_keys]
    session = [v['wall_seconds'] for v in masked if v['mode'] == 'session_masked']
    repeated = [v['wall_seconds'] for v in masked if v['mode'] == 'session_repeat']
    write_json(OUT / 'benchmark.json', dict(
        environment=read_json(OUT / 'environment.json'),
        retrieval=read_json(OUT / 'retrieval.json'),
        one_shot_median_seconds=statistics.median(one_shot),
        paired_session_median_seconds=statistics.median(paired),
        first_masked_seconds=session[0], warm_masked_median_seconds=statistics.median(session[1:]),
        repeated_masked_median_seconds=statistics.median(repeated),
        masked_query_count=len(session), automatic=automatic,
        scope='Masked wall times include synchronous SearchEngine call and final JSON write. '
              'One-shot includes process startup. Automatic GUI wall times include worker and UI polling. '
              'Active time stops before final results.json write; none includes human review time.',
        limitations='Small single-machine sample; the external images are development demos, '
                    'not a new independent quality test. No labels were added.'))
    import manage
    summary = manage.evaluate(OUT / 'quality_scores.json')
    print(json.dumps(dict(state='verified', quality=summary), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
