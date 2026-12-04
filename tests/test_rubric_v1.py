"""Version isolation, categorical scoring, resume and collection contracts."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from anyflow_ref2va_bench import Ref2VABench
from anyflow_ref2va_bench.config import load_runtime
from anyflow_ref2va_bench.io import read_json, write_json
from anyflow_ref2va_bench.judge import run_api
from anyflow_ref2va_bench.protocol import PROTOCOL, RUBRIC_V1, get_protocol, protocol_hash
from anyflow_ref2va_bench import rubric
from anyflow_ref2va_bench.official.engine.rfir.core import aggregate_dimension
from anyflow_ref2va_bench.upstream import source_case


def semantic_answer(question, status=None):
    dimension = question['dimension']
    return dict(question_id=question['question_id'],
                status=status or ('complete_with_minor_visible_flaw' if dimension == 'RF' else 'partially_realized'),
                scope='Named question only', satisfied_part='Visible matching feature in frame 0',
                unsatisfied_part='Visible deviation in frame 10', evidence='Frames 0 and 10 show the described difference',
                uncertainty='')


class RubricTests(unittest.TestCase):
    def test_explicit_protocol_selection_and_fingerprints(self):
        self.assertEqual(load_runtime()['judge_model'], PROTOCOL['judge_model'])
        cfg = load_runtime({'protocol': RUBRIC_V1})
        self.assertEqual(cfg['judge_model'], 'gcp/google/gemini-4-argon')
        self.assertEqual(Ref2VABench(protocol=RUBRIC_V1).runtime['protocol'], RUBRIC_V1)
        self.assertEqual(protocol_hash(), protocol_hash(RUBRIC_V1))
        self.assertEqual(load_runtime()['protocol'], RUBRIC_V1)
        for config in ({'protocol': 'unknown'}, {'protocol': RUBRIC_V1, 'judge_model': 'another-model'}):
            with self.assertRaises(ValueError): load_runtime(config)
        for dim, spec in rubric.SPEC['dimensions'].items():
            original = spec['rubric'] + '\n\nCASE AND CHECKLIST\n{"fixture":true}'
            text = rubric.prompt(dim, original)
            self.assertTrue(text.startswith(spec['rubric']))
            self.assertTrue(text.endswith('{"fixture":true}'))
            with self.assertRaises(ValueError): rubric.prompt(dim, 'changed rubric\nCASE AND CHECKLIST\n{}')

    def test_api_endpoint_must_be_configured_and_keys_stay_external(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg=load_runtime()
            self.assertIsNone(cfg['base_url'])
            self.assertEqual(cfg['api_key_env'], 'OPENAI_API_KEY')
            with patch.dict('sys.modules', {'openai':SimpleNamespace(OpenAI=Mock())}):
                with self.assertRaisesRegex(ValueError, 'OPENAI_BASE_URL'):
                    run_api('unused',cfg,[],{'protocol':get_protocol()})
        with patch.dict(os.environ, {'OPENAI_BASE_URL':'https://example.invalid/v1'}):
            self.assertEqual(load_runtime()['base_url'],'https://example.invalid/v1')
            self.assertEqual(load_runtime({'base_url':'https://other.invalid/v1'})['base_url'],
                             'https://other.invalid/v1')
        with self.assertRaisesRegex(ValueError, 'Credentials'):
            load_runtime({'custom_api_key':'do-not-store'})

    def test_all_categories_mapping_and_original_aggregation(self):
        for dim, spec in rubric.SPEC['dimensions'].items():
            questions, answers = [], []
            for i, (status, score) in enumerate(spec['mapping'].items()):
                q = dict(question_id=f'{dim}:{i}', dimension=dim, criterion='criterion', l2='group', scale=5 if dim == 'RF' else 3)
                a = semantic_answer(q, status)
                if score == q['scale']: a['unsatisfied_part'] = ''
                questions.append(q); answers.append(a)
            mapped = rubric.parse_answers(json.dumps({'answers': answers}), questions)
            self.assertEqual([a['score'] for a in mapped], list(spec['mapping'].values()))
            self.assertEqual(aggregate_dimension(mapped)['score'], 50.)
            rubric.validate_scored_answers(mapped, questions)
            mapped[0]['score'] = 999
            with self.assertRaises(ValueError): rubric.validate_scored_answers(mapped, questions)

    def test_invalid_semantics_missing_duplicate_or_numeric_answers_are_rejected(self):
        q = dict(question_id='IR:1', dimension='IR', criterion='test', l2='test', scale=3)
        answer = semantic_answer(q)
        invalid = [[], [answer, answer], [dict(answer, question_id='unknown')], [dict(answer, score=2)],
                   [dict(answer, status='unknown')], [dict(answer, scope='')],
                   [dict(answer, satisfied_part='')], [dict(answer, unsatisfied_part='')],
                   [dict(answer, status='fully_realized')], [dict(answer, uncertainty=None)]]
        for answers in invalid:
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                rubric.parse_answers(json.dumps({'answers': answers}), [q])
        raw = json.dumps({'answers': [answer]}).replace('"status":', '"status":"not_realized","status":')
        with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'): rubric.parse_answers(raw, [q])


class RubricControllerTests(unittest.TestCase):
    def exercise(self, invalid_first=False):
        directory = tempfile.TemporaryDirectory(); self.addCleanup(directory.cleanup)
        root = Path(directory.name); samples = root/'samples'; samples.mkdir()
        cid = 'action_reference/016'; case = source_case(cid); key = 'ovb_' + cid.replace('/', '__')
        video = samples/(key+'.mp4'); video.write_bytes(b'fixture video')
        ref = root/case['path_base']/case['inputs']['video'][0]
        ref.parent.mkdir(parents=True); ref.write_bytes(b'fixture reference')
        record = dict(id=key, case_id=cid, caption='generation caption', instruction='will be canonicalized',
                      references=[dict(type='video', path=str(ref), label='<Video 1>', start_sec=1., end_sec=2.)],
                      video_path=video.name)
        bench = Ref2VABench(protocol=RUBRIC_V1, devices=['cpu'], runtime=dict(reference_root=str(root), anchors_dir=str(root), base_url='https://example.invalid/v1'))
        output = root/'evaluation'
        def prepare(b):
            with patch('anyflow_ref2va_bench.api.probe', return_value=dict(height=64,width=64,num_frames=24,fps=24.,has_audio=False)), \
                 patch('anyflow_ref2va_bench.api.anchor_fingerprints', return_value={}):
                return b.prepare(samples, output, [record], model='fixture', metrics='api', mode='diagnostic')
        prepare(bench)
        manifest = read_json(output/'evaluation_manifest.json'); self.assertEqual(manifest['protocol'], get_protocol(RUBRIC_V1))
        calls = []
        def create(**kwargs):
            context = json.loads(kwargs['messages'][1]['content'][0]['text'].split('CASE AND CHECKLIST\n')[1]);calls.append(kwargs)
            answers = [semantic_answer(q) for q in context['checklist']]
            if invalid_first and len(calls) == 1: answers[0]['satisfied_part'] = ''; answers[0]['status'] = 'complete_and_clean'
            return SimpleNamespace(model=kwargs['model'],usage=None,
                choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content=json.dumps({'answers': answers})))])
        client=Mock();client.chat.completions.create.side_effect=create
        def evidence(dataset, prepared, output_path, *args):
            self.assertEqual(prepared['reference_video_windows'], [{'start_sec': 1., 'end_sec': 2.}])
            return [], dict(reference_roles={},mode='aligned',timing_note='fixture',generated_frame_count=10,
                reference_frame_counts={'Reference Video 1':10},time_context={},
                media=[dict(label='Generated Video',sha256=manifest['files'][key]['sha256']),
                       dict(label='Reference Video 1',reference_window=dict(start_sec=1.,end_sec=2.,start_frame=24,end_frame_exclusive=48))])
        cfg = bench.runtime
        with patch.dict(os.environ,{cfg['api_key_env']:'fixture'}), \
             patch.dict('sys.modules', {'openai':SimpleNamespace(OpenAI=Mock(return_value=client))}), \
             patch('anyflow_ref2va_bench.official.engine.rfir.run.prepare_evidence',side_effect=evidence), \
             patch('anyflow_ref2va_bench.official.engine.rfir.run.time.sleep'):
            run_api(output,cfg,[record],manifest)
            run_api(output,cfg,[record],manifest)
            self.assertEqual(len(calls), 3 if invalid_first else 2)
            for call in calls:
                self.assertEqual(call['model'],'gcp/google/gemini-4-argon')
                self.assertEqual(call['temperature'],0)
            raw=read_json(output/'scores/api'/(key+'.json'))
            self.assertTrue(all(r['status']=='ok' for r in raw['result'].values()))
            report=bench.collect(output)
            self.assertEqual(report['protocol']['name'],RUBRIC_V1)
            self.assertEqual(report['samples'][0]['RF'],75.)
            self.assertEqual(report['samples'][0]['IR'],50.)
            self.assertFalse(report['benchmark_complete'])
            self.assertEqual(read_json(output/'rubric_answers.json')['cases'][0]['reference_windows'][0]['start_sec'],1.)
            self.assertTrue((output/'metrics_summary.csv').read_text().startswith('protocol,'))
            # Reusing a v1 output directory for the legacy protocol must fail.
            legacy=Ref2VABench(protocol=PROTOCOL['name'],runtime=dict(reference_root=str(root),anchors_dir=str(root)))
            with self.assertRaisesRegex(ValueError,'use a new evaluation directory'): prepare(legacy)
            # Changing a mapped score cannot be hidden by retaining the category.
            raw['result']['RF']['answers'][0]['score']=1
            write_json(output/'scores/api'/(key+'.json'),raw)
            with self.assertRaisesRegex(ValueError,'mapped scores'): bench.collect(output)
            row=raw['result']['RF'];cache=output/'api_raw/jobs/fixture'/case['task_id']/case['sample_id']/'RF.json'
            write_json(cache,row)
            with self.assertRaisesRegex(ValueError,'Cached answers differ'): run_api(output,cfg,[record],manifest)

    def test_prepare_judge_resume_collect_and_protocol_isolation(self): self.exercise()

    def test_invalid_response_retries_without_a_second_review_pass(self): self.exercise(invalid_first=True)


if __name__ == '__main__': unittest.main()
