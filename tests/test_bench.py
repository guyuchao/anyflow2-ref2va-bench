import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from anyflow_ref2va_bench import Ref2VABench, export_far_prompts, generation_samples
from anyflow_ref2va_bench.io import file_hash, read_json, write_json
from anyflow_ref2va_bench.protocol import METRICS, RANGES, api_scores, auto_scores, validate_checklist, validate_judgment
from anyflow_ref2va_bench.records import validate_records


CHECKLIST = {'rf_items': [{'id': 'rf1', 'group': 'identity', 'question': 'Correct identity?'}],
             'ir_items': [{'id': 'ir1', 'group': 'action', 'question': 'Correct action?'}]}
JUDGMENT = {'rf': {'rf1': {'dev': 'minor drift', 's': 4}}, 'ir': {'ir1': {'dev': 'partial', 's': 2}},
            'vq': {'sharpness': 4, 'artifacts': 4, 'temporal': 4, 'physics': 4, 'vq_g': 4}}


class ProtocolTests(unittest.TestCase):
    def test_frozen_upstream_normalization_and_auto_ranges(self):
        score = api_scores(JUDGMENT, CHECKLIST)
        self.assertEqual(score['rf'], 75)
        self.assertAlmostEqual(score['ir'], 50)
        self.assertEqual(score['vq_gemini'], 75)
        values = auto_scores({'dover_tech': .1107, 'aesthetic': RANGES['aesthetic'][0], 'physics': RANGES['physics'][1]})
        self.assertEqual(values['aesthetic_100'], 0)
        self.assertEqual(values['physics_100'], 100)
        self.assertEqual(values['vq_auto'], (values['dover_tech_sigmoid_100'] + 100) / 3)
        outside = auto_scores({'dover_tech': .15, 'aesthetic': 11, 'physics': .6012})
        self.assertEqual(outside['aesthetic_100'], 100)
        self.assertEqual(outside['physics_100'], 0)

    def test_group_weighting_clipping_missing_scores_and_returned_vq(self):
        checklist = {'rf_items': [dict(id=k, group=g, question='q') for k, g in
                                 [('a', 'identity'), ('b', 'identity'), ('c', 'style'), ('d', 'style')]],
                     'ir_items': CHECKLIST['ir_items']}
        judgment = {'rf': {'a': {'s': 5}, 'b': 9, 'c': -2, 'd': 'missing'}, 'ir': {}, 'vq': {'vq_g': 3.5}}
        score = api_scores(judgment, checklist)
        self.assertEqual(score, {'rf': 50, 'ir': None, 'vq_gemini': 62.5})
        del checklist['rf_items'][0]['group']
        with self.assertRaises(KeyError):
            api_scores(judgment, checklist)

    def test_missing_extra_nonfinite_and_out_of_range_scores_fail(self):
        for bad in (float('nan'), True, 6, .5):
            value = copy.deepcopy(JUDGMENT)
            value['rf']['rf1']['s'] = bad
            with self.assertRaises(ValueError):
                validate_judgment(value, CHECKLIST)
        value = copy.deepcopy(JUDGMENT)
        value['ir'] = {}
        with self.assertRaises(ValueError):
            validate_judgment(value, CHECKLIST)
        value = copy.deepcopy(CHECKLIST)
        value['ir_items'][0]['id'] = 'rf1'
        with self.assertRaises(ValueError):
            validate_checklist(value)

    def test_freeze_prompt_verbatim(self):
        from anyflow_ref2va_bench.vendor.prompts import PROMPT_VERSION
        self.assertEqual(len(PROMPT_VERSION), 12)
        self.assertEqual(validate_checklist(CHECKLIST), CHECKLIST)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.samples = self.root / 'samples'
        self.teacher = self.root / 'teacher'
        self.samples.mkdir()
        self.teacher.mkdir()
        self.video = self.root / 'arbitrary.mp4'
        self.video.write_bytes(b'arbitrary video bytes, no GPU execution claimed')
        self.reference = self.root / 'reference.jpg'
        self.reference.write_bytes(b'reference bytes')
        self.records = []
        for i in range(813):
            key = f'ovb_fixture__{i:03}'
            (self.samples / (key + '.mp4')).symlink_to(self.video)
            (self.teacher / (key + '.mp4')).symlink_to(self.video)
            self.records.append(dict(id=key, case_id=f'fixture/{i:03}', caption='H3 caption', instruction='Original instruction',
                                     family=f'family{i % 7}', subtask=f'subtask{i % 18}', references=[
                                         {'type': 'image', 'label': '<Picture 1>', 'path': str(self.reference)}],
                                     video_path=key + '.mp4', seed=0, height=768, width=1344, num_frames=124, fps=24))
        self.bench = Ref2VABench(runtime={'weights_dir': str(self.root), 'teacher_dir': str(self.teacher), 'ffprobe': 'unused'})
        self.options = dict(model='fixture', records=self.records, mode='pipeline_validation')
        self.output = self.root / 'evaluation'

    def prepare(self):
        with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=768, width=1344, num_frames=124, fps=24, has_audio=True)), \
                patch.object(self.bench, 'generation_samples', return_value=self.records):
            return self.bench.prepare(self.samples, self.output, **self.options)

    def populate_scores(self):
        manifest = read_json(self.output / 'evaluation_manifest.json')
        for record in self.records:
            key = record['id']
            write_json(self.output / 'checklists' / (key + '.json'), {'result': CHECKLIST})
            for metric, value in {'dover_tech': .15, 'aesthetic': 5, 'physics': 3, 'tdino': 1, 'api': JUDGMENT}.items():
                write_json(self.output / 'scores' / metric / (key + '.json'), dict(id=key, signature=manifest['signature'], result=value, **({'teacher_sha256': file_hash(self.teacher / (key + '.mp4'))} if metric == 'tdino' else {})))

    def test_full_813_controller_collection_and_repeat_are_consistent(self):
        self.prepare()
        self.populate_scores()
        a = self.bench.collect(self.output)
        b = self.bench.collect(self.output)
        self.assertEqual(a, b)
        self.assertEqual(a['n'], 813)
        self.assertTrue(a['pipeline_complete'])
        self.assertFalse(a['benchmark_complete'])
        self.assertEqual(len(a['per_family']), 7)
        self.assertEqual(len(a['per_subtask']), 18)
        s = a['summary']
        self.assertAlmostEqual(s['overall_gemini'], (s['rf'] + s['ir'] + s['vq_gemini']) / 3)
        self.assertAlmostEqual(s['overall_auto'], (s['rf'] + s['ir'] + s['vq_auto']) / 3)
        self.assertEqual(s['t_dino'], 1)

    def test_full_aggregation_matches_verbatim_released_source(self):
        import importlib.util
        import sys
        from types import ModuleType
        import anyflow_ref2va_bench
        self.prepare()
        self.populate_scores()
        upstream = self.root / 'upstream'
        upstream.mkdir()
        checklists, judgments = [], []
        for i, record in enumerate(self.records):
            key = record['id']
            checklist = copy.deepcopy(CHECKLIST)
            checklist['rf_items'] += [dict(id='rf2', group='identity', question='q'), dict(id='rf3', group='style', question='q')]
            judgment = copy.deepcopy(JUDGMENT)
            judgment['rf'].update(rf2={'s': 1 + i % 5}, rf3={'s': 5})
            if i % 11 == 0:
                del judgment['ir']['ir1']
            write_json(self.output / 'checklists' / (key + '.json'), {'result': checklist})
            path = self.output / 'scores/api' / (key + '.json')
            part = read_json(path)
            part['result'] = judgment
            write_json(path, part)
            checklists.append({'key': key, 'checklist': checklist})
            judgments.append(dict(id=key, system='fixture', version='test', **judgment))
            for metric, value in {'dover_tech': .15, 'aesthetic': 5, 'physics': 3, 'tdino': 1}.items():
                directory = upstream / ('tdino/parts' if metric == 'tdino' else 'vq/parts/' + metric)
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / 'fixture.shard0.jsonl').open('a') as stream:
                    stream.write(json.dumps({'id': key, metric: value}) + '\n')
        from anyflow_ref2va_bench import write_jsonl
        write_jsonl(upstream / 'checklists.jsonl', checklists)
        write_jsonl(upstream / 'judge.jsonl', judgments)
        vendor = Path(anyflow_ref2va_bench.__file__).parent / 'vendor/aggregate.py'
        spec = importlib.util.spec_from_file_location('upstream_aggregate', vendor)
        module = importlib.util.module_from_spec(spec)
        common = ModuleType('common')
        common.HERE = str(vendor.parent)
        common.load_cases = lambda cfg: [dict(id=r['id'], row={'family': r['family']}) for r in self.records]
        with patch.dict(sys.modules, {'common': common}):
            spec.loader.exec_module(module)
        cfg = dict(out_dir=str(upstream), systems=['fixture'], vq_ranges=str(vendor.parent.parent / 'vq_ranges_frozen.json'),
                   judge={'model': 'test'}, bootstrap=1000)
        with patch('builtins.print'):
            module.aggregate(cfg)
        expected = read_json(upstream / 'summary.json')['systems']['fixture']
        actual = self.bench.collect(self.output)
        mapping = dict(rf='rf', ir='ir', vq_auto='vq', vq_gemini='vqg', overall_auto='overall', overall_gemini='overall_g', t_dino='tdino')
        for ours, theirs in mapping.items():
            self.assertAlmostEqual(actual['summary'][ours], expected[theirs], places=10)
        for ours, theirs in dict(rf='rf', ir='ir', vq_auto='vq', overall_auto='overall').items():
            for a, b in zip(actual['ci95'][ours], expected['ci95'][theirs]):
                self.assertAlmostEqual(a, b, places=10)
        self.assertLess(actual['item_coverage']['ir']['scored'], actual['item_coverage']['ir']['expected'])

    def test_organized_dataset_is_shared_by_generation_and_scoring(self):
        index = {}
        for record in self.records:
            folder = self.root / 'cases' / record['id']
            folder.mkdir(parents=True)
            info = {key: record[key] for key in ('id', 'case_id', 'family', 'subtask', 'instruction')}
            info['reference_mapping'] = None
            references = [dict(record['references'][0], path='../../reference.jpg')]
            write_json(folder / 'metadata.json', dict(references=references, ground_truth=None, benchmark=info))
            index[record['id']] = dict(caption=record['caption'], asset='cases/' + record['id'])
        write_json(self.root / 'meta.json', index)
        runtime = dict(self.bench.runtime, metadata_path='unused.json', asset_root='unused')
        bench = Ref2VABench(runtime=runtime, metadata_path=self.root / 'meta.json', asset_root=self.root)
        self.assertEqual(runtime['metadata_path'], 'unused.json')
        self.assertEqual(runtime['asset_root'], 'unused')
        actual = bench.generation_samples()
        expected = [dict(record, reference_mapping=None) for record in self.records]
        self.assertEqual(actual, expected)
        path = self.root / 'cases' / self.records[0]['id'] / 'metadata.json'
        metadata = read_json(path)
        metadata['benchmark']['id'] = 'wrong'
        write_json(path, metadata)
        with self.assertRaisesRegex(ValueError, 'ID differ'):
            bench.generation_samples()

    def test_input_and_reference_changes_cannot_reuse_cache(self):
        self.prepare()
        self.assertEqual(self.prepare(), read_json(self.output / 'evaluation_manifest.json')['signature'])
        self.reference.write_bytes(b'different reference')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.prepare()

    def test_existing_videos_score_without_generation_metadata_or_teacher_for_auto(self):
        for path in self.teacher.iterdir():
            path.unlink()
        self.teacher.rmdir()
        with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=768, width=1344, num_frames=124, fps=24, has_audio=True)), \
                patch.object(self.bench, 'generation_samples', return_value=self.records), \
                patch.object(self.bench, '_task') as task:
            report = self.bench.evaluate(self.samples, self.output, metrics=('dover_tech', 'aesthetic', 'physics'), **self.options)
        self.assertEqual(task.call_count, 3)
        self.assertEqual(report['expected'], 813)
        self.assertNotIn('generation_config', read_json(self.output / 'evaluation_manifest.json'))
        with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=768, width=1344, num_frames=124, fps=24, has_audio=True)), \
                patch.object(self.bench, 'generation_samples', return_value=self.records):
            with self.assertRaisesRegex(FileNotFoundError, 'T-DINO teacher'):
                self.bench.prepare(self.samples, self.output, metrics=('tdino',), **self.options)

    def test_teacher_changes_invalidate_tdino_without_invalidating_other_scores(self):
        from anyflow_ref2va_bench.worker import main
        signature = self.prepare()
        self.populate_scores()
        path = self.teacher / (self.records[0]['id'] + '.mp4')
        path.unlink()
        path.write_bytes(b'changed teacher')
        self.assertEqual(signature, self.prepare())
        with self.assertRaisesRegex(ValueError, 'T-DINO teacher changed'):
            self.bench.collect(self.output)
        with patch('sys.argv', ['worker', '--run', str(self.output), '--metric', 'tdino']), \
                patch('anyflow_ref2va_bench.worker.gpu_scorer') as scorer:
            with self.assertRaisesRegex(ValueError, 'Stale metric'):
                main()
        scorer.assert_not_called()

    def test_default_cache_and_metric_specific_dependency_checks(self):
        from anyflow_ref2va_bench.config import doctor
        bench = Ref2VABench(cache_dir=self.root / 'cache')
        self.assertEqual(bench.runtime['weights_dir'], str(self.root / 'cache/omnivbench_ref2va'))
        checks = doctor(bench.runtime, metrics=('dover_tech',))['checks']
        self.assertNotIn('api_key_present', checks)
        self.assertNotIn('teacher_dir', checks)
        checks = doctor(bench.runtime, metrics=('api',))['checks']
        self.assertIn('api_key_present', checks)
        self.assertNotIn('teacher_dir', checks)
        self.assertNotIn('weights_dir', checks)

    def test_missing_scores_and_wrong_video_geometry_fail(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'Missing score'):
            self.bench.collect(self.output)
        with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=480, width=864, num_frames=107, fps=24, has_audio=True)), \
                patch.object(self.bench, 'generation_samples', return_value=self.records):
            with self.assertRaisesRegex(ValueError, 'geometry'):
                self.bench.prepare(self.samples, self.root / 'bad', **self.options)

    def test_far_export_preserves_caption_order_and_source_paths(self):
        path = export_far_prompts(self.records[:1], self.root / 'captions.json')
        captions = read_json(path)
        record = self.records[0]
        row = captions[record['id']]
        self.assertEqual(row['caption'], record['caption'])
        metadata = read_json(path.parent / row['asset'] / 'metadata.json')
        self.assertEqual(metadata['references'], [{'label': '<Picture 1>', 'path': str(self.reference)}])
        self.assertFalse(self.reference.is_symlink())

    def test_partial_set_is_not_a_full_benchmark(self):
        with self.assertRaisesRegex(ValueError, '813'):
            validate_records(self.records[:32])


class ApiTransportTests(unittest.TestCase):
    def test_malformed_response_retries_and_preserves_raw_usage(self):
        from anyflow_ref2va_bench.judge import request
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            responses = []
            for text in ('not json', json.dumps(CHECKLIST)):
                response = Mock()
                response.choices = [SimpleNamespace(message=SimpleNamespace(content=text))]
                response.model_dump.return_value = {'text': text, 'usage': {'total_tokens': 123}}
                responses.append(response)
            client = Mock()
            client.chat.completions.create.side_effect = responses
            path = Path(directory) / 'response.json'
            with patch('anyflow_ref2va_bench.judge.time.sleep'):
                value = request(client, 'test-model', [], validate_checklist, path)
            self.assertEqual(value, CHECKLIST)
            self.assertEqual(client.chat.completions.create.call_count, 2)
            self.assertEqual(read_json(path)['response']['usage']['total_tokens'], 123)
            self.assertTrue(path.with_name('response.attempt1.json').exists())


if __name__ == '__main__':
    unittest.main()
