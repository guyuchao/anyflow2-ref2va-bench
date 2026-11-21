import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from anyflow_ref2va_bench import Ref2VABench, export_far_prompts, generation_samples
from anyflow_ref2va_bench.checklists import SOURCE, load_checklists, official_checklist
from anyflow_ref2va_bench.io import file_hash, read_json, write_json
from anyflow_ref2va_bench.protocol import METRICS, RANGES, api_scores, auto_scores, validate_checklist, validate_judgment
from anyflow_ref2va_bench.records import validate_records


CHECKLIST = {'rf_items': [{'id': 'RF-C01:1', 'criterion': 'RF-C01', 'l2': 'RF-C', 'group': 'RF-C01', 'question': 'Correct identity?'}],
             'ir_items': [{'id': 'I-E03:1', 'criterion': 'I-E03', 'l2': 'I-E', 'group': 'I-E03', 'question': 'Correct action?'}]}
JUDGMENT = {'rf': {'RF-C01:1': {'dev': 'minor drift', 's': 4}}, 'ir': {'I-E03:1': {'dev': 'partial', 's': 2}},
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
        checklist = {'rf_items': [dict(id=f'{criterion}:{i}', criterion=criterion,
                                       l2=criterion.rsplit('0', 1)[0], group=criterion, question='q')
                                  for criterion in ('RF-C01', 'RF-P01') for i in (1, 2)],
                     'ir_items': CHECKLIST['ir_items']}
        judgment = {'rf': {'RF-C01:1': {'s': 5}, 'RF-C01:2': 9, 'RF-P01:1': -2,
                           'RF-P01:2': 'missing'}, 'ir': {}, 'vq': {'vq_g': 3.5}}
        score = api_scores(judgment, checklist)
        self.assertEqual(score, {'rf': 50, 'ir': None, 'vq_gemini': 62.5})
        del checklist['rf_items'][0]['group']
        with self.assertRaises(ValueError):
            api_scores(judgment, checklist)

    def test_missing_extra_nonfinite_and_out_of_range_scores_fail(self):
        for bad in (float('nan'), True, 6, .5):
            value = copy.deepcopy(JUDGMENT)
            value['rf']['RF-C01:1']['s'] = bad
            with self.assertRaises(ValueError):
                validate_judgment(value, CHECKLIST)
        value = copy.deepcopy(JUDGMENT)
        value['ir'] = {}
        with self.assertRaises(ValueError):
            validate_judgment(value, CHECKLIST)
        value = copy.deepcopy(CHECKLIST)
        value['ir_items'][0]['id'] = 'RF-C01:1'
        with self.assertRaises(ValueError):
            validate_checklist(value)

    def test_judge_prompt_version(self):
        from anyflow_ref2va_bench.vendor.prompts import PROMPT_VERSION
        self.assertEqual(len(PROMPT_VERSION), 12)
        self.assertEqual(validate_checklist(CHECKLIST), CHECKLIST)


class OfficialChecklistTests(unittest.TestCase):
    def test_full_published_inventory_and_rejection_of_generated_schema(self):
        cases = load_checklists()
        self.assertEqual(len(cases), 813)
        self.assertEqual(sum(len(c['rf_items']) for c in cases.values()), 2628)
        self.assertEqual(sum(len(c['ir_items']) for c in cases.values()), 9544)
        for checklist in cases.values():
            validate_checklist(checklist)
        with self.assertRaisesRegex(ValueError, 'legacy checklists'):
            validate_checklist({'rf_items': [dict(id='rf1', group='identity', question='q')],
                                'ir_items': [dict(id='ir1', group='action', question='q')]})
        with self.assertRaisesRegex(ValueError, 'no official'):
            official_checklist('missing/001')

    def test_api_uses_official_questions_without_generation_request(self):
        from anyflow_ref2va_bench.judge import run_api
        from anyflow_ref2va_bench.protocol import PROTOCOL
        from unittest.mock import Mock
        case_id = 'character/001'
        checklist = official_checklist(case_id)
        record = dict(id=checklist['id'], case_id=case_id, instruction='original', references=[])
        judgment = {dim: {item['id']: {'s': score} for item in checklist['result'][dim + '_items']}
                    for dim, score in (('rf', 4), ('ir', 2))}
        judgment['vq'] = JUDGMENT['vq']
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            manifest = dict(signature='fixture', protocol=PROTOCOL, files={record['id']: {'path': 'candidate.mp4'}})
            cfg = dict(api_key_env='REF2VA_TEST_KEY', base_url='https://example.invalid', judge_model='fixture', api_workers=1)
            with patch.dict('os.environ', {'REF2VA_TEST_KEY': 'fixture'}), \
                    patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=Mock())}), \
                    patch('anyflow_ref2va_bench.judge.ref_parts', return_value=[]), \
                    patch('anyflow_ref2va_bench.judge.frame_parts', return_value=[]), \
                    patch('anyflow_ref2va_bench.judge.b64', return_value=''), \
                    patch('anyflow_ref2va_bench.judge.request', return_value=judgment) as request:
                run_api(run, cfg, [record], manifest)
            self.assertEqual(request.call_count, 1)
            sent = request.call_args.args[2][-1]['text']
            self.assertEqual(json.loads(sent.removeprefix('CHECKLIST:\n')), checklist['result'])
            self.assertEqual(read_json(run / 'checklists' / (record['id'] + '.json')), checklist)
            self.assertEqual(read_json(run / 'scores/api' / (record['id'] + '.json'))['checklist_key'], checklist['key'])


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
        for i, case_id in enumerate(sorted(load_checklists())):
            key = 'ovb_' + case_id.replace('/', '__')
            (self.samples / (key + '.mp4')).symlink_to(self.video)
            (self.teacher / (key + '.mp4')).symlink_to(self.video)
            self.records.append(dict(id=key, case_id=case_id, caption='H3 caption', instruction='Original instruction',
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
            checklist = official_checklist(record['case_id'])
            write_json(self.output / 'checklists' / (key + '.json'), checklist)
            judgment = {dim: {item['id']: {'s': score} for item in checklist['result'][dim + '_items']}
                        for dim, score in (('rf', 4), ('ir', 2))}
            judgment['vq'] = JUDGMENT['vq']
            for metric, value in {'dover_tech': .15, 'aesthetic': 5, 'physics': 3, 'tdino': 1, 'api': judgment}.items():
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

    def test_collection_rejects_legacy_or_modified_checklists(self):
        self.prepare()
        self.populate_scores()
        path = self.output / 'checklists' / (self.records[0]['id'] + '.json')
        checklist = read_json(path)
        checklist['result']['rf_items'][0]['question'] = 'unofficial replacement'
        write_json(path, checklist)
        with self.assertRaisesRegex(ValueError, 'Unofficial or modified'):
            self.bench.collect(self.output)
        manifest_path = self.output / 'evaluation_manifest.json'
        manifest = read_json(manifest_path)
        del manifest['protocol']['checklist']
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, 'Official OmniVBench'):
            self.bench.collect(self.output)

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
