import copy
import json
import os
import time
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import features
import image_processing as imaging
from database import Repository, identity, read_json
from search import BLOCKS, SearchEngine, VPTree, distance
from worker import Client, request_arguments

class FakeCollection:

    def __init__(self):
        self.documents = {}
        self.writes = 0

    def find_one(self, query, projection=None):
        value = self.documents.get(query['_id'])
        return copy.deepcopy(value)

    def count_documents(self, query):
        return sum((all((d.get(k) == v for k, v in query.items())) for d in self.documents.values()))

    def find(self, query):
        return [copy.deepcopy(d) for d in self.documents.values() if all((d.get(k) == v for k, v in query.items()))]

    def insert_one(self, document):
        if document['_id'] in self.documents:
            raise ValueError('duplicate ID')
        self.documents[document['_id']] = copy.deepcopy(document)
        self.writes += 1

    def update_one(self, query, update):
        self.documents[query['_id']].update(copy.deepcopy(update['$set']))
        self.writes += 1

    def create_index(self, *args, **kwargs):
        return 'snapshot_id_1_image_id_1'

class CompareTests(unittest.TestCase):

    def test_two_corpus_images_match_search_distance(self):
        try:
            import so_sanh
        except ImportError as error:
            self.skipTest(str(error))
        repository = Repository()
        d = repository.snapshot
        tree = VPTree({k: np.asarray(v) for k, v in d['blocks'].items()}, d['ids'], d['kernel_weights'], d['tree'])
        for a, b in (('wine_0567', 'wine_0100'), ('wine_0271', 'wine_0333'), ('wine_0567', 'wine_0563')):
            result = so_sanh.so_hai_anh(repository, a, b)
            expected = distance(tree.point(d['ids'].index(a)), tree.point(d['ids'].index(b)))
            self.assertAlmostEqual(result['D'], expected, places=12)
        self.assertAlmostEqual(so_sanh.so_hai_anh(repository, 'wine_0567', 'wine_0567')['D'], 0, places=12)

    def test_cutout_whitens_only_background(self):
        try:
            import so_sanh
        except ImportError as error:
            self.skipTest(str(error))
        rgb, mask, cutout = so_sanh.doc_anh(Repository(), 'wine_0563')
        self.assertTrue((cutout[mask == 0] == 255).all())
        np.testing.assert_array_equal(cutout[mask != 0], rgb[mask != 0])

    def test_every_vector_component_has_a_name(self):
        try:
            import so_sanh
        except ImportError as error:
            self.skipTest(str(error))
        for key, size in zip(features.KEYS, features.DIMENSIONS):
            names = [so_sanh.y_nghia(key, i) for i in range(size)]
            self.assertEqual(len(set(names)), size)
        # H=90, S=200, V=100 rơi vào ô 77
        self.assertEqual(so_sanh.y_nghia('global_color', 77), 'H 180-225°, S 75-100%, V 25-50%')

class DatabaseTests(unittest.TestCase):

    def make_database(self):
        from types import SimpleNamespace
        return SimpleNamespace(images=FakeCollection(), pwh_body_features=FakeCollection(),
            pwh_body_indexes=FakeCollection())

    def test_restore_empty_database_and_repeat_without_document_writes(self):
        db = self.make_database()
        repository = Repository()
        try:
            with patch.object(Repository, 'db', new_callable=unittest.mock.PropertyMock, return_value=db):
                first = repository.initialize_database()
                self.assertEqual(first['writes'], 1001)
                self.assertEqual(first['images'], 500)
                second = repository.initialize_database()
                self.assertEqual(second['writes'], 0)
                self.assertEqual(len(db.images.documents), 500)
                self.assertEqual(len(db.pwh_body_features.documents), 500)
                self.assertEqual(identity(db.pwh_body_indexes.documents[repository.sid]['snapshot']),
                    repository.sid)
        finally:
            repository.close()

    def test_old_database_gets_masks_and_images_open_from_database(self):
        db = self.make_database()
        repository = Repository()
        try:
            with patch.object(Repository, 'db', new_callable=unittest.mock.PropertyMock, return_value=db):
                repository.initialize_database()
                for document in db.images.documents.values():
                    del document['mask']
                with self.assertRaisesRegex(ValueError, 'mask missing'):
                    repository.verify_database()
                self.assertEqual(repository.initialize_database()['writes'], 500)
                self.assertEqual(repository.initialize_database()['writes'], 0)
                key = repository.snapshot['ids'][0]
                loaded = Repository(mongodb=True)
                with patch.object(Repository, 'asset', side_effect=AssertionError('read from disk')):
                    with loaded.open_image(key) as opened:
                        self.assertEqual(opened.size, (300, 400))
                db.images.documents[key]['image']['bytes'] = b'changed'
                with self.assertRaisesRegex(ValueError, 'image differs'):
                    loaded.open_image(key)
                del db.images.documents[key]
                with self.assertRaisesRegex(ValueError, 'image missing'):
                    loaded.open_image(key)
        finally:
            repository.close()

    def test_search_reads_features_from_per_image_documents(self):
        db = self.make_database()
        repository = Repository()
        try:
            with patch.object(Repository, 'db', new_callable=unittest.mock.PropertyMock, return_value=db):
                repository.initialize_database()
                key = repository.sid + ':' + repository.snapshot['ids'][0]
                db.pwh_body_features.documents[key]['record']['features']['glcm'][0] = 123.0
                loaded = Repository(mongodb=True)
                self.assertEqual(loaded.snapshot['records'][0]['features']['glcm'][0], 123.0)
                del db.pwh_body_features.documents[key]
                with self.assertRaisesRegex(ValueError, 'feature documents differ'):
                    Repository(mongodb=True)
        finally:
            repository.close()

    def test_rebuild_writes_loadable_snapshot_without_changing_default(self):
        import manage
        repository = Repository()
        raw = {k: np.asarray([r['features'][k] for r in repository.snapshot['records']]) for k in features.KEYS}
        original_id = repository.sid
        repository.close()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'rebuilt'
            with patch('manage.corpus_raw', return_value=raw):
                result = manage.rebuild(out)
            self.assertEqual(result['images'], 500)
            self.assertNotEqual(result['snapshot_id'], original_id)
            engine = SearchEngine(runtime=out / 'runtime.json')
            try:
                engine.load()
                case = read_json(ROOT / 'tests/fixtures/query_cases.json')['cases'][0]
                actual = engine.rank(case['query_raw'], 'external-not-in-corpus')
                self.assertTrue(actual['brute_force_verified'])
            finally:
                engine.close()
            self.assertEqual(identity(read_json(ROOT / 'data/runtime.json')), original_id)

    def test_conflict_is_detected_before_any_insert(self):
        db = self.make_database()
        repository = Repository()
        try:
            key = repository.snapshot['records'][-1]['id']
            db.images.documents[key] = {'_id': key, 'image': {'bytes': b'changed'}}
            with patch.object(Repository, 'db', new_callable=unittest.mock.PropertyMock, return_value=db):
                with self.assertRaisesRegex(ValueError, 'conflicts'):
                    repository.initialize_database()
            self.assertEqual(db.images.writes + db.pwh_body_features.writes + db.pwh_body_indexes.writes, 0)
        finally:
            repository.close()

class MaskTests(unittest.TestCase):

    def setUp(self):
        self.rgb = np.full((40, 30, 3), 90, dtype=np.uint8)
        self.mask = np.zeros((40, 30), dtype=np.uint8)
        self.mask[3:37, 5:25] = 255
        self.mask[10:15, 10:15] = 0

    def test_unknown_hole_requires_review_and_explicit_choices_differ(self):
        final, reason = imaging.resolve_mask(self.mask, self.rgb, {})
        self.assertIsNone(final)
        self.assertEqual(reason, 'needs_mask_review')
        keep, _ = imaging.resolve_mask(self.mask, self.rgb, {}, 'keep')
        fill, _ = imaging.resolve_mask(self.mask, self.rgb, {}, 'fill')
        np.testing.assert_array_equal(keep, self.mask)
        self.assertEqual(np.count_nonzero(fill) - np.count_nonzero(keep), 25)

    def test_protected_hole_is_tied_to_both_rgb_and_mask(self):
        key = imaging.array_hash(self.mask) + ':' + imaging.array_hash(self.rgb)
        catalog = {key: {'protected_holes': [[12, 12]]}}
        final, _ = imaging.resolve_mask(self.mask, self.rgb, catalog)
        np.testing.assert_array_equal(final, self.mask)
        other = self.rgb.copy()
        other[0, 0] = 0
        self.assertIsNone(imaging.resolve_mask(self.mask, other, catalog)[0])

    def test_bad_masks_and_bad_protected_seed_are_refused(self):
        for mask in (np.zeros_like(self.mask), self.mask.astype(float), np.ones_like(self.mask)):
            with self.subTest(dtype=str(mask.dtype)):
                with self.assertRaises(ValueError):
                    imaging.validate(mask)
        with self.assertRaises(ValueError):
            imaging.apply_policy(self.mask, 'fill_reviewed_v1', [(0, 0)])

    def test_canvas_keeps_image_mask_alignment(self):
        t = imaging.canvas_transform((30, 40))
        rgb = imaging.apply_canvas(self.rgb, t)
        mask = imaging.apply_canvas(self.mask, t, mask=True)
        self.assertEqual(rgb.shape, (400, 300, 3))
        self.assertEqual(mask.shape, (400, 300))
        self.assertTrue(np.isin(mask, [0, 255]).all())
        t = imaging.canvas_transform((300, 400), preserve_standard=True)
        self.assertTrue(t['identity'])

    def test_segmentation_ignores_white_canvas_around_coloured_photo(self):
        photo = np.full((600, 800, 3), (70, 110, 160), dtype=np.uint8)
        bottle = np.zeros((600, 800), dtype=np.uint8)
        photo[60:540, 330:470] = (120, 20, 30)
        bottle[60:540, 330:470] = 255
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'photo.png'
            Image.fromarray(photo).save(path)
            rgb, _, provenance = imaging.read_query(path)
        expected = imaging.apply_canvas(bottle, provenance['canvas'], mask=True) > 0
        found = imaging.tach_nen_tu_viet(rgb, provenance['canvas']) > 0
        self.assertGreater((expected & found).sum() / (expected | found).sum(), 0.95)

    def test_mask_size_and_soft_values_are_not_silently_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            Image.fromarray(self.rgb).save(p / 'image.png')
            Image.fromarray(np.ones((40, 30), dtype=np.uint8)).save(p / 'mask.png')
            with self.assertRaises(ValueError):
                imaging.read_query(p / 'image.png', p / 'mask.png')

class FeatureTests(unittest.TestCase):

    def test_circular_hue_and_neutral_mass(self):
        red = features.conditional_profile(np.array([[179, 255, 255]], dtype=np.uint8))
        self.assertGreater(red[0], red[5])
        self.assertAlmostEqual(red.sum(), 1.0)
        neutral = features.conditional_profile(np.array([[90, 0, 255]], dtype=np.uint8))
        self.assertEqual(neutral[:6].sum(), 0.0)
        self.assertEqual(neutral[-1], 1.0)

    def test_glcm_uniform_region_has_unit_correlation(self):
        mask = np.full((20, 20), 255, dtype=np.uint8)
        rgb = np.full((20, 20, 3), 64, dtype=np.uint8)
        np.testing.assert_allclose(features.compute_glcm(rgb, mask)['vector'], [0, 1, 1, 1])

    def test_feature_dimensions_and_histogram_mass(self):
        mask = np.full((20, 20), 255, dtype=np.uint8)
        rgb = np.full((20, 20, 3), 64, dtype=np.uint8)
        raw = features.extract(rgb, mask)
        self.assertEqual([len(raw[k]) for k in features.KEYS], list(features.DIMENSIONS))
        self.assertEqual(sum((len(v) for v in raw.values())), 727)
        bad = copy.deepcopy(raw)
        bad['global_color'][0] = float('nan')
        with self.assertRaises(ValueError):
            features.validate_raw(bad)

class TreeTests(unittest.TestCase):

    def test_duplicate_points_ties_and_exclusions(self):
        ids = ['z', 'a', 'b', 'c', 'd', 'e', 'f']
        blocks = {k: np.array([[0.0], [0.0], [1.0], [-1.0], [2.0], [-2.0], [0.0]]) for k in BLOCKS}
        tree = VPTree(blocks, ids)
        for index in range(len(ids)):
            for excluded in ((), ('a',), ('a', 'z')):
                self.assertEqual(tree.query(tree.point(index), excluded=excluded)[0], tree.brute(tree.point(index),
                    excluded=excluded)[0])
        self.assertEqual([v[1] for v in tree.query(tree.point(0))[0]][:3], ['a', 'f', 'z'])

class RuntimeTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = SearchEngine()
        cls.engine.load()
        cls.cases = read_json(ROOT / 'tests/fixtures/query_cases.json')['cases']

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_all_fourteen_inputs_reproduce_old_six_vectors_and_both_rankings(self):
        for case in self.cases:
            with self.subTest(query=case['id']):
                rgb, mask, provenance = imaging.read_query(ROOT / 'data' / case['image'],
                    ROOT / 'data' / case['mask'])
                final, _ = imaging.resolve_mask(mask, rgb, self.engine.repository.snapshot['known_masks'])
                self.assertIsNotNone(final)
                raw = features.extract(rgb, final)
                for key in features.KEYS:
                    np.testing.assert_allclose(raw[key], case['query_raw'][key], atol=1e-12, rtol=0)
                for method in ('C70', 'C100-C70'):
                    result = self.engine.rank(raw, provenance['source_sha256'], method == 'C100-C70')
                    self.assertEqual(result['excluded'], case['excluded'])
                    self.assertEqual([v['image_id'] for v in result['top5']], [v['image_id'] for v in case[method]])
                    np.testing.assert_allclose([v['distance'] for v in result['top5']],
                        [v['distance'] for v in case[method]], atol=1e-12, rtol=0)

    def test_feature_cache_is_bounded_and_returns_copies(self):
        engine = SearchEngine(capacity=2)
        try:
            engine.load()
            rgb = np.full((20, 20, 3), 90, dtype=np.uint8)
            mask = np.full((20, 20), 255, dtype=np.uint8)
            raw = engine.extract(rgb, mask)
            raw['shape'][0] = 999
            self.assertNotEqual(engine.extract(rgb, mask)['shape'][0], 999)
            self.assertTrue(engine.stats['feature_cache_hit'])
            for color in (100, 110):
                engine.extract(np.full_like(rgb, color), mask)
            self.assertEqual(len(engine.feature_cache), 2)
            changed = mask.copy()
            changed[:2] = 0
            with patch('features.extract', wraps=features.extract) as extractor:
                engine.extract(rgb, changed)
                self.assertEqual(extractor.call_count, 1)
        finally:
            engine.close()

    def test_warm_mongodb_failure_propagates(self):
        repository = self.engine.repository
        repository.mongodb = True
        try:
            with patch.object(Repository, 'db', new_callable=unittest.mock.PropertyMock) as db:
                db.return_value.pwh_body_indexes.find_one.side_effect = RuntimeError('database unavailable')
                with self.assertRaisesRegex(RuntimeError, 'database unavailable'):
                    self.engine.load()
        finally:
            repository.mongodb = False

    def test_pending_mask_can_resume_but_tampered_artifact_cannot(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            rgb = np.full((400, 300, 3), 90, dtype=np.uint8)
            mask = np.zeros((400, 300), dtype=np.uint8)
            mask[30:370, 80:220] = 255
            mask[100:120, 110:130] = 0
            Image.fromarray(rgb).save(p / 'image.png')
            Image.fromarray(mask).save(p / 'mask.png')
            for choice in ('keep', 'fill'):
                output = p / choice
                result = self.engine.search(image=p / 'image.png', mask=p / 'mask.png', output=output)
                self.assertEqual(result['state'], 'needs_mask_review')
                result = self.engine.search(prepared=output, output=output, mask_choice=choice)
                self.assertEqual(result['state'], 'success')
                self.assertEqual(result['mask_decision'], 'user_' + choice)
            output = p / 'tampered'
            self.engine.search(image=p / 'image.png', mask=p / 'mask.png', output=output)
            with (output / 'query_working.png').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                self.engine.search(prepared=output, output=output, mask_choice='fill')

    def test_no_top5_cache(self):
        case = self.cases[0]
        with tempfile.TemporaryDirectory() as directory:
            options = dict(image=ROOT / 'data' / case['image'], mask=ROOT / 'data' / case['mask'])
            with patch.object(self.engine.tree, 'query', wraps=self.engine.tree.query) as query:
                self.engine.search(**options, output=Path(directory) / 'first')
                second = self.engine.search(**options, output=Path(directory) / 'second')
                self.assertEqual(query.call_count, 2)
                self.assertTrue(second['acceleration']['feature_cache_hit'])

class WorkerTests(unittest.TestCase):

    def test_worker_survives_bad_request_and_reuses_process(self):
        client = Client()
        case = read_json(ROOT / 'tests/fixtures/query_cases.json')['cases'][0]
        try:
            with self.assertRaises(RuntimeError):
                client.request({'action': 'invalid'})
            pid = client.process.pid
            with tempfile.TemporaryDirectory() as directory:
                for i in range(2):
                    args = request_arguments(['search', '--image', str(ROOT / 'data' / case['image']),
                        '--mask', str(ROOT / 'data' / case['mask']), '--output', str(Path(directory) / str(i))])
                    result = client.request(args)
                    self.assertTrue(result['ok'])
                    self.assertEqual(client.process.pid, pid)
                self.assertTrue(result['acceleration']['feature_cache_hit'])
        finally:
            process = client.process
            client.close()
            self.assertIsNotNone(process.poll())

@unittest.skipUnless(os.environ.get('RUN_MODEL_TESTS') == '1', 'Set RUN_MODEL_TESTS=1 for real CPU inference')
class ModelTests(unittest.TestCase):

    def test_real_masks_and_warm_cache_reproduce_reference(self):
        engine = SearchEngine()
        cases = {c['id']: c for c in read_json(ROOT / 'tests/fixtures/query_cases.json')['cases']}
        try:
            with tempfile.TemporaryDirectory() as directory:
                for index, key in enumerate(('demo_green_rect', 'demo_champagne', 'demo_green_rect')):
                    case = cases[key]
                    output = Path(directory) / str(index)
                    result = engine.search(image=ROOT / 'data' / case['image'], output=output)
                    self.assertEqual(result['state'], 'success')
                    with Image.open(output / 'query_mask_raw.png') as actual, Image.open(ROOT / 'data' / case['mask']) as expected:
                        np.testing.assert_array_equal(np.array(actual), np.array(expected))
                    self.assertEqual([r['image_id'] for r in result['top5']], [r['image_id'] for r in case['C70']])
                self.assertTrue(result['acceleration']['mask_cache_hit'])
                self.assertTrue(result['acceleration']['feature_cache_hit'])
        finally:
            engine.close()

@unittest.skipUnless(os.environ.get('RUN_GUI_TESTS') == '1', 'Set RUN_GUI_TESTS=1 for desktop integration')
class GuiTests(unittest.TestCase):

    def wait_until(self, root, condition):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            root.update()
            if condition():
                return
            time.sleep(0.05)
        self.fail('GUI did not finish within 45 seconds')

    def test_gui_worker_result_and_mask_review(self):
        from app import App, create_root
        root = create_root()
        root.withdraw()
        app = App(root)
        with patch('app.messagebox.showerror', side_effect=AssertionError):
            try:
                app.mongo.set(False)
                case = read_json(ROOT / 'tests/fixtures/query_cases.json')['cases'][0]
                app.image = ROOT / 'data' / case['image']
                app.mask = ROOT / 'data' / case['mask']
                app.start()
                self.wait_until(root, lambda: app.photo is not None)
                self.assertIn('C70', app.status.get())
                pid = app.backend.process.pid
                with tempfile.TemporaryDirectory() as directory:
                    image = Path(directory) / 'image.png'
                    mask_path = Path(directory) / 'mask.png'
                    rgb = np.full((400, 300, 3), 90, dtype=np.uint8)
                    mask = np.zeros((400, 300), dtype=np.uint8)
                    mask[30:370, 80:220] = 255
                    mask[100:120, 110:130] = 0
                    Image.fromarray(rgb).save(image)
                    Image.fromarray(mask).save(mask_path)
                    app.image, app.mask = (image, mask_path)
                    app.start()
                    self.wait_until(root, lambda: getattr(app, 'review_window', None) is not None)
                    pending = sorted((ROOT / 'results/queries').glob('*/results.json'))[-1]
                    app.resume_mask_choice(pending, 'fill')
                    self.wait_until(root, lambda: read_json(pending)['state'] == 'success' and app.process is None)
                    self.assertEqual(app.backend.process.pid, pid)
            finally:
                process = app.backend.process
                app.close()
                if process is not None:
                    self.assertIsNotNone(process.poll())
if __name__ == '__main__':
    unittest.main(verbosity=2)
