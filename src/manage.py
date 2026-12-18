"""Reproducible verification, corpus rebuild, evaluation and submission packaging."""
import copy
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
from database import ROOT, Repository, array_hash, file_hash, identity, read_json, write_json
import features
import image_processing as imaging
import tu_cai_dat as tcd
from search import BLOCKS, SearchEngine, VPTree

def corpus_raw(repository, compare=True):
    records = []
    for index, record in enumerate(repository.snapshot['records'], 1):
        key = record['id']
        with Image.open(repository.asset(key)) as opened:
            if opened.mode != 'RGB' or opened.size != (300, 400):
                raise ValueError('Corpus requires RGB 300x400: ' + key)
            rgb = np.array(opened)
        with Image.open(repository.asset(key, 'mask')) as opened:
            if opened.mode != 'L' or opened.size != (300, 400):
                raise ValueError('Corpus mask mode/size differs: ' + key)
            mask = np.array(opened)
        final, _ = imaging.resolve_mask(mask, rgb, repository.snapshot['known_masks'])
        if final is None or array_hash(final) != record['mask_array_sha256']:
            raise ValueError('Reviewed final mask differs: ' + key)
        raw = features.extract(rgb, final)
        if compare:
            for block in features.KEYS:
                if not np.allclose(raw[block], record['features'][block], atol=1e-12, rtol=0):
                    raise ValueError('Re-extracted feature differs: ' + key + '/' + block)
        records.append({k: v.tolist() for k, v in raw.items()})
        if index % 50 == 0:
            print(f'Corpus: {index}/{len(repository.rows)}', flush=True)
    return {k: np.asarray([r[k] for r in records]) for k in features.KEYS}

def verify(output, mongodb=False, full=False):
    engine = SearchEngine(mongodb=mongodb)
    try:
        repository, tree = engine.load()
        for key in tree.ids:
            repository.asset(key)
            repository.asset(key, 'mask')
        result = dict(snapshot_id=repository.sid, images=len(tree.ids), masks=len(tree.ids),
            database_writes=0)
        if mongodb:
            result['mongodb'] = repository.verify_database()
        if full:
            raw = corpus_raw(repository)
            scalers = features.fit(raw)
            for key in features.KEYS:
                for field in ('mean', 'std', 'scale'):
                    if not np.allclose(scalers[key][field], repository.snapshot['scalers'][key][field],
                        atol=1e-12, rtol=0):
                        raise ValueError('Re-fitted scaler differs: ' + key + '/' + field)
            result['re_extracted'] = len(tree.ids)
            result['scalers_refitted'] = True
        checks = 0
        for index in range(len(tree.ids)):
            point = tree.point(index)
            sha = repository.snapshot['records'][index]['sha']
            excluded = [r['id'] for r in repository.snapshot['records'] if r['sha'] == sha]
            actual, _ = tree.query(point, excluded=excluded)
            distances = np.zeros(len(tree.ids), dtype=np.float64)
            for block, weight in zip(BLOCKS, tree.weights):
                distances += weight * (tcd.khoang_cach_l1(tree.blocks[block], point[block]) if block in ('hsv', 'pwh')
                    else tcd.khoang_cach_l2(tree.blocks[block], point[block]))
            expected = sorted((i for i, key in enumerate(tree.ids) if key not in excluded),
                key=lambda i: (distances[i], tree.ids[i]))[:5]
            if [v[2] for v in actual] != expected or not np.allclose([v[0] for v in actual],
                distances[expected], atol=1e-12, rtol=0):
                raise AssertionError('VP-tree and NumPy scan differ')
            checks += 1
        result['tree_numpy_matches'] = checks
        result['state'] = 'verified'
        write_json(output, result)
        return result
    finally:
        engine.close()

def rebuild(output):
    """Re-extract all 500 assets and write a new snapshot to a new directory."""
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Rebuild output must be a new directory')
    repository = Repository()
    try:
        raw = corpus_raw(repository)
        scalers = features.fit(raw)
        packed = features.pack(features.transform(raw, scalers))
        d = copy.deepcopy(repository.snapshot)
        for index, record in enumerate(d['records']):
            record['features'] = {k: raw[k][index].tolist() for k in features.KEYS}
            record['source'] = 'data/' + repository.rows[record['id']]['image_path']
        d['scalers'] = scalers
        d['blocks'] = {k: v.tolist() for k, v in packed.items()}
        d['tree'] = VPTree(packed, d['ids'], d['kernel_weights']).root
        d['derived_from_runtime_id'] = repository.sid
        d['build'] = dict(pipeline_version='submission_v1', manifest_sha256=file_hash(ROOT / 'data/manifest.csv'))
        d['model_id'] = identity({'records': d['records'], 'scalers': scalers, 'config': d['config'],
            'weights': d['weights']})
        out.mkdir(parents=True)
        write_json(out / 'runtime.json', d)
        (out / 'runtime.sha256').write_text(identity(d))
        result = dict(state='rebuilt', images=len(d['ids']), snapshot_id=identity(d), database_writes=0)
        write_json(out / 'build_verification.json', result)
        return result
    finally:
        repository.close()

def evaluate(output):
    """Recompute P@5; unknown pairs remain unknown and are never treated as negatives."""
    evidence = read_json(ROOT / 'data/evaluation/judgments.json')
    cases = read_json(ROOT / 'tests/fixtures/query_cases.json')['cases']
    judgments = {(r['query'], r['candidate']): r for r in evidence['judgments']}
    by_id = {r['id']: r for r in cases}
    engine = SearchEngine()
    try:
        engine.load()
        result = dict(scope=evidence['scope'], rule=evidence['rule'], groups={})
        for group, queries in evidence['groups'].items():
            arms = {}
            for method in ('C70', 'C100-C70'):
                values = {}
                for key in queries:
                    case = by_id[key]
                    rgb, mask, provenance = imaging.read_query(ROOT / 'data' / case['image'],
                        ROOT / 'data' / case['mask'])
                    final, _ = imaging.resolve_mask(mask, rgb, engine.repository.snapshot['known_masks'])
                    if final is None:
                        raise ValueError('Evaluation query needs mask review: ' + key)
                    raw = features.extract(rgb, final)
                    ranking = engine.rank(raw, provenance['source_sha256'], method == 'C100-C70')
                    labels = [judgments.get((key, r['image_id'])) for r in ranking['top5']]
                    missing = sum((v is None for v in labels))
                    hits = sum((v is not None and v['color'] >= 0.5 and (v['shape'] >= 0.5) for v in labels))
                    values[key] = dict(p_at5=hits / 5 if not missing else None, missing=missing,
                        top5=ranking['top5'])
                complete = all((v['p_at5'] is not None for v in values.values()))
                arms[method] = dict(p_at5=float(np.mean([v['p_at5'] for v in values.values()])) if complete else None,
                    per_query=values)
            result['groups'][group] = arms
        write_json(output, result)
        return {group: {k: v['p_at5'] for k, v in arms.items()} for group, arms in result['groups'].items()}
    finally:
        engine.close()

def package(output):
    """Whitelist the deliverable; local environments, archives and query runs are excluded."""
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Package output already exists')
    files = []
    for folder in ('src', 'data', 'docs', 'tests', 'tools'):
        for path in (ROOT / folder).rglob('*'):
            if folder == 'docs' and (not (path.name in {'BAO_CAO_CAU_1_2_NHOM_11.docx',
                'BAO_CAO_CAU_3_4_NHOM_11_NOP.docx', 'BAO_CAO_CAU_3_4_NHOM_11_NOP.pdf',
                'HUONG_DAN_NOP_BAI.md', 'DE_BAI_CAU_3_4.md', 'TAI_LIEU_BAO_VE.md'} or 'tai_lieu_goc' in path.relative_to(ROOT / 'docs').parts)):
                continue
            if path.is_file() and '__pycache__' not in path.parts and (path.suffix != '.pyc'):
                files.append(path)
    files.extend((ROOT / name for name in ('README.md', 'requirements.txt', 'requirements-birefnet.txt', 'CHAY_DEMO.cmd', '.gitignore')))
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(out, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            for path in sorted(files):
                archive.write(path, 'Nhom_11/' + path.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(out) as archive:
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError('Corrupt package member: ' + corrupt)
        return dict(state='packaged', file=out.name, files=len(files), bytes=out.stat().st_size,
            sha256=file_hash(out))
    except Exception:
        if out.is_file():
            out.unlink()
        raise
