"""Official scoring parity, adapter contracts and resumable execution (no live API calls)."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from anyflow_ref2va_bench import Ref2VABench
from anyflow_ref2va_bench.io import file_hash, read_json, write_json
from anyflow_ref2va_bench.official.engine.rfir.core import aggregate_dimension, digest, parse_answers
from anyflow_ref2va_bench.official.engine.rfir.run import SYSTEM
from anyflow_ref2va_bench.protocol import AUTO_METRICS, METRICS, PROTOCOL, auto_scores
from anyflow_ref2va_bench.upstream import canonical_record, case_for_record, catalog, source_case


def fixture_record(case_id, reference):
    case = source_case(case_id)
    key = 'ovb_' + case_id.replace('/', '__')
    refs = [dict(type=kind, path=str(reference), label=f'<{kind.title()} {i}>')
            for kind in ('image', 'video') for i, _ in enumerate(case['inputs'].get(kind, []), 1)]
    return dict(id=key, case_id=case_id, caption='generation caption', instruction=case['inputs']['text_en'],
                family=case['family'], subtask=case['task'], references=refs, video_path=key+'.mp4',
                height=768, width=1344, num_frames=124, fps=24, seed=0)


def dimension_result(case_id, dim, model, video_hash, score):
    case = source_case(case_id)
    questions = [q for q in case['questions'] if q['dimension'] == dim]
    request = {'fixture': 'synthetic answers, not real model scores'}
    return dict(model=model, case_id=case_id, dimension=dim, status='ok', output_sha256=video_hash,
                request=request, fingerprint=digest(request),
                answers=[dict(q, score=score, evidence='synthetic fixture', uncertainty='') for q in questions])


class ProtocolTests(unittest.TestCase):
    def test_pinned_inventory_and_engine_resources(self):
        cases = catalog()
        self.assertEqual(len(cases), 813)
        self.assertEqual(sum(len(c['questions']) for c in cases.values()), 12172)
        self.assertEqual({c['family'] for c in cases.values()},
                         {'content', 'motion', 'style', 'structure', 'narrative', 'multi_content', 'cross_aspect'})
        self.assertEqual(PROTOCOL['judge_model'], 'gcp/google/gemini-4-argon')

    def test_official_l2_weighting_with_unequal_criteria_and_questions(self):
        answers = [dict(dimension='RF', criterion=c, l2=g, scale=5, score=s, uncertainty='')
                   for c, g, s in [('RF-C01','RF-C',5), ('RF-C01','RF-C',1),
                                   ('RF-C02','RF-C',5), ('RF-M01','RF-M',1)]]
        self.assertEqual(aggregate_dimension(answers)['score'], 37.5)

    def test_official_vq_calibration_and_rejection_without_clipping(self):
        scores = auto_scores(dict(dover_tech=.1107, aesthetic=5., physics=3.))
        self.assertEqual(scores['technical'], 50)
        self.assertEqual(scores['aesthetic'], 50)
        self.assertEqual(scores['physics'], 60)
        self.assertAlmostEqual(scores['vq'], 160/3)
        for raw in (dict(dover_tech=.1, aesthetic=11, physics=3),
                    dict(dover_tech=.1, aesthetic=5, physics=.6),
                    dict(dover_tech=float('nan'), aesthetic=5, physics=3)):
            with self.assertRaises(ValueError): auto_scores(raw)

    def test_answer_parser_rejects_incomplete_duplicate_and_invalid_scores(self):
        q = source_case('character/001')['questions']
        answers = [dict(question_id=v['question_id'], score=4 if v['dimension']=='RF' else 2,
                        evidence='fixture evidence', uncertainty='') for v in q]
        self.assertEqual(len(parse_answers(json.dumps({'answers':answers}), q)), len(q))
        for bad in (answers[:-1], answers+[answers[0]], [dict(answers[0],score=True)]+answers[1:]):
            with self.assertRaises(ValueError): parse_answers(json.dumps({'answers':bad}),q)

    def test_original_instruction_roles_and_reference_count(self):
        with tempfile.TemporaryDirectory() as directory:
            ref=Path(directory)/'ref.jpg';ref.write_bytes(b'ref')
            record=fixture_record('character/001',ref);record['instruction']='recaption must not reach judge'
            self.assertEqual(canonical_record(record)['instruction'],source_case('character/001')['inputs']['text_en'])
            case=case_for_record(record)
            self.assertEqual(case['inputs']['image'],[str(ref.resolve())])
            record['references']=[]
            with self.assertRaisesRegex(ValueError,'count differs'):case_for_record(record)


class PhysicsTests(unittest.TestCase):
    def test_official_http_contract_empty_caption_and_sixteen_frames(self):
        import cv2
        import numpy as np
        from anyflow_ref2va_bench.worker import gpu_scorer
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'video.mp4'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),8,(64,64))
            for i in range(16):writer.write(np.full((64,64,3),i*10,dtype=np.uint8))
            writer.release()
            response=Mock(ok=True)
            response.json.return_value={'choices':[{'finish_reason':'stop','message':{'content':'Physics Score (1-5): 3'}}]}
            scorer=gpu_scorer('physics',{'physics_url':'http://fixture.invalid:8080'})
            with patch('requests.post',return_value=response) as post:
                result=scorer(video,{'instruction':'MUST NOT REACH THE PHYSICS CAPTION'})
            self.assertEqual(result['physics_raw'],3)
            self.assertEqual(result['sampled_indices'],list(range(16)))
            self.assertEqual(post.call_args.args[0],'http://fixture.invalid:8080/v1/chat/completions')
            payload=post.call_args.kwargs['json']
            self.assertEqual(payload['model'],'UnifiedReward');self.assertFalse(payload['do_sample'])
            self.assertEqual(payload['max_tokens'],4096)
            content=payload['messages'][0]['content']
            self.assertEqual(sum(p['type']=='image_url' for p in content),16)
            self.assertTrue(content[-1]['text'].endswith('Text Caption: []'))
            response.json.return_value['choices'][0]['finish_reason']='length'
            with patch('requests.post',return_value=response),self.assertRaisesRegex(ValueError,'Incomplete'):
                scorer(video,{})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name);self.samples=self.root/'samples';self.samples.mkdir()
        self.teacher=self.root/'teacher';self.teacher.mkdir();self.video=self.root/'video.mp4';self.video.write_bytes(b'fixture video')
        self.ref=self.root/'ref.jpg';self.ref.write_bytes(b'fixture reference')
        self.records=[fixture_record(key,self.ref) for key in sorted(catalog())]
        for record in self.records:
            (self.samples/record['video_path']).symlink_to(self.video)
            (self.teacher/record['video_path']).symlink_to(self.video)
        self.bench=Ref2VABench(protocol=PROTOCOL['name'],runtime=dict(weights_dir=str(self.root),teacher_dir=str(self.teacher),ffprobe='mock'))
        self.output=self.root/'evaluation'

    def prepare(self,metrics=METRICS):
        with patch('anyflow_ref2va_bench.api.probe',return_value=dict(height=192,width=320,num_frames=16,fps=8,has_audio=False)), \
                patch.object(self.bench,'generation_samples',return_value=self.records), \
                patch('anyflow_ref2va_bench.api.anchor_fingerprints',return_value={}), \
                patch('anyflow_ref2va_bench.api.case_for_record',side_effect=lambda r, root: case_for_record(r)):
            return self.bench.prepare(self.samples,self.output,self.records,model='fixture',metrics=metrics)

    def populate(self,tdino=True):
        manifest=read_json(self.output/'evaluation_manifest.json');h=file_hash(self.video)
        for record in self.records:
            for metric,value in dict(dover_tech=.1107,aesthetic=5.,physics=3.).items():
                write_json(self.output/'scores'/metric/(record['id']+'.json'),
                           dict(id=record['id'],signature=manifest['signature'],status='ok',result=value))
            result={dim:dimension_result(record['case_id'],dim,'fixture',h,score) for dim,score in [('RF',4),('IR',2)]}
            write_json(self.output/'scores/api'/(record['id']+'.json'),dict(id=record['id'],signature=manifest['signature'],result=result))
            if tdino:
                write_json(self.output/'scores/tdino'/(record['id']+'.json'),
                           dict(id=record['id'],signature=manifest['signature'],status='ok',result=1.,teacher_sha256=h))

    def test_full_collection_and_auxiliary_tdino(self):
        self.prepare();self.populate();r=self.bench.collect(self.output)
        self.assertEqual(r['n'],813);self.assertTrue(r['benchmark_complete'])
        self.assertEqual(r['summary']['rf'],75);self.assertEqual(r['summary']['ir'],50)
        self.assertEqual(r['summary']['t_dino'],1)
        import csv
        with (self.output/'metrics_summary.csv').open() as stream:
            self.assertEqual(float(next(csv.DictReader(stream))['t_dino']),100)
        self.assertAlmostEqual(r['summary']['overall'],(75+50+160/3)/3)
        self.assertNotIn('vq_gemini',r['summary']);self.assertNotIn('overall_auto',r['summary'])
        self.assertEqual(r,self.bench.collect(self.output))

    def test_tdino_is_optional_and_does_not_change_official_scores(self):
        self.prepare(metrics=(*AUTO_METRICS,'api'));self.populate(tdino=False)
        r=self.bench.collect(self.output)
        self.assertTrue(r['benchmark_complete']);self.assertFalse(r['tdino_complete'])
        self.assertIsNone(r['summary']['t_dino'])

    def test_dimension_failure_is_missing_with_full_other_coverage(self):
        self.prepare();self.populate()
        path=self.output/'scores/api'/(self.records[0]['id']+'.json');part=read_json(path)
        part['result']['RF']['status']='error';part['result']['RF'].pop('answers');write_json(path,part)
        r=self.bench.collect(self.output)
        self.assertEqual(r['metric_coverage'],dict(rf=812,ir=813,vq=813,technical=813,aesthetic=813,physics=813,t_dino=813))
        self.assertFalse(r['benchmark_complete']);self.assertEqual(r['summary']['rf'],75)
        self.assertEqual(self.bench.status(self.output)['api_dimensions'],dict(RF=812,IR=813))

    def test_failed_physics_preserves_other_component_scores(self):
        self.prepare();self.populate()
        key=self.records[0]['id']
        (self.output/'scores/physics'/(key+'.json')).unlink()
        report=self.bench.collect(self.output)
        self.assertEqual(report['metric_coverage']['technical'],813)
        self.assertEqual(report['metric_coverage']['aesthetic'],813)
        self.assertEqual(report['metric_coverage']['physics'],812)
        self.assertEqual(report['metric_coverage']['vq'],812)
        row=next(r for r in report['samples'] if r['id']==key)
        self.assertIsNone(row['VQ']);self.assertEqual(row['technical'],50)
        self.assertEqual(row['aesthetic'],50)

    def test_modified_candidates_references_and_teacher_are_rejected(self):
        self.prepare();self.populate();self.video.write_bytes(b'changed video')
        with self.assertRaisesRegex(ValueError,'Candidate or references changed'):self.bench.collect(self.output)

    def test_teacher_changes_invalidate_tdino_only(self):
        self.prepare();self.populate();path=self.teacher/self.records[0]['video_path'];path.unlink();path.write_bytes(b'changed teacher')
        self.assertEqual(self.prepare(),read_json(self.output/'evaluation_manifest.json')['signature'])
        with self.assertRaisesRegex(ValueError,'T-DINO teacher changed'):self.bench.collect(self.output)

    def test_old_protocol_cannot_be_relabelled(self):
        self.prepare();path=self.output/'evaluation_manifest.json';m=read_json(path);m['protocol']={'name':'old'};write_json(path,m)
        with self.assertRaisesRegex(ValueError,'protocol changed'):self.bench.collect(self.output)


class JudgeTests(unittest.TestCase):
    def run_fixture(self,filtered=False):
        from anyflow_ref2va_bench.judge import run_api
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup);root=Path(directory.name)
        ref=root/'ref.jpg';ref.write_bytes(b'ref');video=root/'candidate.mp4';video.write_bytes(b'video')
        record=fixture_record('character/001',ref);case=source_case(record['case_id'])
        original=root/case['path_base']/case['inputs']['image'][0];original.parent.mkdir(parents=True);original.symlink_to(ref)
        client=Mock();calls=[]
        def create(**kwargs):
            data=json.loads(kwargs['messages'][1]['content'][0]['text'].split('CASE AND CHECKLIST\n',1)[1]);calls.append((kwargs,data))
            response=Mock();response.model=PROTOCOL['judge_model'];response.usage=None
            text=json.dumps({'answers':[dict(question_id=q['question_id'],score=4 if data['dimension']=='RF' else 2,evidence='visible fixture evidence',uncertainty='') for q in data['checklist']]})
            response.choices=[SimpleNamespace(finish_reason='content_filter' if filtered and data['dimension']=='RF' else 'stop',message=SimpleNamespace(content=text))]
            return response
        client.chat.completions.create.side_effect=create
        media=dict(reference_roles={},mode='nonaligned',timing_note='fixture',generated_frame_count=8,reference_frame_counts={},
                   media=[dict(label='Generated Video',sha256=file_hash(video))])
        manifest=dict(protocol=PROTOCOL,signature='fixture',model='fixture',files={record['id']:dict(path=str(video))})
        cfg=dict(protocol=PROTOCOL['name'],api_key_env='REF2VA_TEST_KEY',base_url='https://example.invalid',judge_model=PROTOCOL['judge_model'],api_timeout=300,api_workers=1,anchors_dir=str(root),reference_root=str(root))
        with patch.dict(os.environ,{'REF2VA_TEST_KEY':'test-fixture'}), \
                patch.dict('sys.modules',{'openai':SimpleNamespace(OpenAI=Mock(return_value=client))}), \
                patch('anyflow_ref2va_bench.official.engine.rfir.run.prepare_evidence',return_value=([],media)), \
                patch('anyflow_ref2va_bench.official.engine.rfir.run.time.sleep'):
            run_api(root,cfg,[record],manifest)
            if not filtered:run_api(root,cfg,[record],manifest)
        return calls,read_json(root/'scores/api'/(record['id']+'.json'))

    def test_official_prompts_two_calls_and_resume(self):
        calls,result=self.run_fixture()
        self.assertEqual(len(calls),2);self.assertEqual([v['dimension'] for _,v in calls],['RF','IR'])
        for kwargs,data in calls:
            self.assertEqual(kwargs['model'],'gcp/google/gemini-4-argon')
            self.assertEqual(kwargs['messages'][0]['content'],SYSTEM)
            self.assertEqual(kwargs['temperature'],0)
        self.assertEqual(set(result['result']),{'RF','IR'})

    def test_filtered_rf_does_not_prevent_ir(self):
        calls,result=self.run_fixture(filtered=True)
        self.assertEqual(len(calls),4)
        self.assertEqual(result['result']['RF']['status'],'error')
        self.assertEqual(result['result']['IR']['status'],'ok')


if __name__=='__main__': unittest.main()
