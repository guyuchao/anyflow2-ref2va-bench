"""Official RF/IR and combined reports, with an independent T-DINO column."""
import csv
import json
from pathlib import Path
from statistics import mean

from .io import file_hash, read_json, write_json
from .official.engine.aggregate import combine
from .official.engine.rfir.core import FAMILIES, digest
from .official.engine.rfir.report import make_report
from .protocol import METRICS, get_protocol, RUBRIC_V1, auto_scores, number
from .upstream import anchor_fingerprints, source_case


def collect(output_dir):
    output = Path(output_dir)
    manifest = read_json(output / 'evaluation_manifest.json')
    protocol = get_protocol(manifest['runtime'].get('protocol'))
    if manifest['protocol'] != protocol:
        raise ValueError('Scoring protocol changed; use a new evaluation directory')
    records, model = manifest['records'], manifest['model']
    if manifest.get('anchors') and anchor_fingerprints(manifest['runtime'], records) != manifest['anchors']:
        raise ValueError('Storyboard anchors changed')
    cases, answers, vq, details, hashes = [], [], {}, {}, {}

    def checksum(path):
        path = str(Path(path).resolve(strict=True))
        if path not in hashes:
            hashes[path] = file_hash(path)
        return hashes[path]

    for record in records:
        key = record['id']
        files = manifest['files'][key]
        if checksum(files['path']) != files['sha256'] or any(
                checksum(ref['path']) != expected for ref, expected in zip(record['references'], files['reference_sha256'])):
            raise ValueError(f'Candidate or references changed: {key}')
        case = source_case(record['case_id'])
        cases.append(case)
        raw = {}
        for metric in METRICS:
            path = output / 'scores' / metric / (key + '.json')
            if not path.exists():
                continue
            part = read_json(path)
            if part['signature'] != manifest['signature'] or part['id'] != key:
                raise ValueError(f'Stale or mismatched score: {path}')
            if metric == 'api':
                if set(part['result']) != {'RF', 'IR'}:
                    raise ValueError(f'Unsupported API score format: {path}')
                raw[metric] = part['result']
            elif part.get('status') == 'ok':
                if metric == 'tdino':
                    teacher = Path(manifest['runtime']['teacher_dir']) / (key + '.mp4')
                    if part.get('teacher_sha256') != checksum(teacher):
                        raise ValueError(f'T-DINO teacher changed: {key}')
                raw[metric] = part['result']
        for dim in ('RF', 'IR'):
            row = raw.get('api', {}).get(dim, dict(model=model, case_id=case['case_id'], dimension=dim, status='not_run'))
            if row.get('dimension') != dim or row.get('case_id') != case['case_id'] or row.get('model') != model:
                raise ValueError(f'Mismatched API dimension: {key}/{dim}')
            if row.get('status') == 'ok':
                if row['output_sha256'] != files['sha256'] or digest(row['request']) != row['fingerprint']:
                    raise ValueError(f'Changed API evidence: {key}/{dim}')
                if protocol['name'] == RUBRIC_V1:
                    from .rubric import fingerprint, validate_scored_answers
                    settings = row['request']['config']
                    if settings.get('rubric_protocol') != RUBRIC_V1 or settings.get('rubric_sha256') != fingerprint():
                        raise ValueError(f'Mixed API scoring protocol: {key}/{dim}')
                    validate_scored_answers(row['answers'], [q for q in case['questions'] if q['dimension'] == dim])
            answers.append(row)
        converted = auto_scores(raw)
        suffix = case['output_suffix'].format(model=model)
        if converted['vq'] is not None:
            vq[suffix] = dict(family=case['family'], task=case['task'], model=model,
                              case=Path(suffix).stem, vq_100=converted['vq'])
        details[case['case_id']] = dict(id=key, **converted,
                                       t_dino=number(raw['tdino'], -1, 1) if 'tdino' in raw else None)
    rfir = make_report(answers, cases, [model])
    combined = combine(rfir, vq)
    for row in combined['samples']:
        row.update(details[row['case_id']])
    for row in combined['families']:
        samples = [s for s in combined['samples'] if s['family'] == row['family']]
        for field in ('technical', 'aesthetic', 'physics', 't_dino'):
            values = [s[field] for s in samples if s.get(field) is not None]
            row[field] = mean(values) if values else None
    official = combined['models'][0]
    summary = dict(model=model, nfes=None, **{k.lower(): official[k] for k in ('RF', 'IR', 'VQ', 'Overall')})
    for field in ('technical', 'aesthetic', 'physics', 't_dino'):
        values = [row[field] for row in combined['families']]
        summary[field] = mean(values) if len(values) == 7 and all(v is not None for v in values) else None
    coverage = {k.lower(): official[k + '_scored'] for k in ('RF', 'IR', 'VQ')}
    coverage.update({field: sum(d.get(field) is not None for d in details.values())
                     for field in ('technical', 'aesthetic', 'physics')})
    coverage['t_dino'] = sum(d['t_dino'] is not None for d in details.values())
    complete = all(coverage[k] == len(records) for k in ('rf', 'ir', 'vq'))
    report = dict(protocol=protocol, signature=manifest['signature'], summary=summary,
                  n=len(records), metric_coverage=coverage, evaluation_mode=manifest['evaluation_mode'],
                  pipeline_complete=complete, benchmark_complete=manifest['evaluation_mode'] == 'full' and complete,
                  tdino_complete=coverage['t_dino'] == len(records),
                  per_family={r['family']: r for r in combined['families']},
                  samples=combined['samples'], rf_ir=rfir,
                  aggregation=combined['aggregation'])
    write_json(output / 'summary.json', report)
    write_json(output / 'official_scores.json', combined)
    if protocol['name'] == RUBRIC_V1:
        write_json(output / 'rubric_answers.json', dict(protocol=protocol['name'],
                   rubric_sha256=protocol['rubric_sha256'],
                   cases=[dict(case_id=row['case_id'], dimension=row['dimension'],
                               status=row['status'], answers=row.get('answers', []),
                               reference_windows=[dict(label=m['label'], **m['reference_window'])
                                   for m in row.get('request', {}).get('evidence', {}).get('media', [])
                                   if 'reference_window' in m]) for row in answers]))
    with (output / 'metrics_summary.csv').open('w', newline='') as stream:
        fields = ('model', 'rf', 'ir', 'vq', 'overall', 't_dino')
        if protocol['name'] == RUBRIC_V1:
            fields = ('protocol', *fields)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerow(dict(summary, protocol=protocol['name'], t_dino=summary['t_dino'] * 100 if summary['t_dino'] is not None else None))
    return report
