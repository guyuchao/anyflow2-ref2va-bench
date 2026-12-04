"""Official RF/IR judging through a user-configured OpenAI-compatible endpoint."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .io import read_json, write_json
from .official.engine.rfir.client import APIError
from .official.engine.rfir.run import judge_case
from .protocol import get_protocol, RUBRIC_V1
from .upstream import case_for_record


def run_api(run, cfg, records, manifest):
    from openai import OpenAI

    protocol = get_protocol(cfg.get('protocol'))
    if manifest['protocol'] != protocol or cfg['judge_model'] != protocol['judge_model']:
        raise ValueError('Scoring protocol changed; use a new evaluation directory')
    if not cfg.get('base_url'):
        raise ValueError('Set OPENAI_BASE_URL or base_url in runtime JSON')
    if not os.environ.get(cfg['api_key_env']):
        raise ValueError(f'Set {cfg["api_key_env"]} in the environment')
    client = OpenAI(base_url=cfg['base_url'], api_key=os.environ[cfg['api_key_env']],
                    timeout=cfg['api_timeout'], max_retries=0)
    config = dict(model=cfg['judge_model'], base_url=cfg['base_url'], temperature=0,
                  max_side=1024, token_budgets=[8192, 16384, 32768], timeout=cfg['api_timeout'],
                  extra={}, anchors_dir=cfg['anchors_dir'])
    if protocol['name'] == RUBRIC_V1:
        config.update(rubric_protocol=RUBRIC_V1, rubric_sha256=protocol['rubric_sha256'],
                      token_budgets=protocol['token_budgets'])

    def call(messages, settings, max_tokens):
        try:
            reply = client.chat.completions.create(model=settings['model'], messages=messages,
                                                   temperature=0, max_tokens=max_tokens)
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            raise APIError(f'Gateway {type(exc).__name__}',
                           retryable=status is None or status in (408, 429, 500, 502, 503, 504)) from None
        choice = reply.choices[0]
        return dict(text=choice.message.content or '', finish_reason=choice.finish_reason,
                    usage=reply.usage.model_dump() if reply.usage else {}, response_model=reply.model)

    def evaluate(record):
        destination = Path(run) / 'scores/api' / (record['id'] + '.json')
        if destination.exists() and read_json(destination)['signature'] != manifest['signature']:
            raise ValueError(f'Stale API score: {record["id"]}')
        dataset = Path(cfg['reference_root']).resolve(strict=True)
        case = (case_for_record(record, dataset, reference_windows=True) if protocol['name'] == RUBRIC_V1
                else case_for_record(record, dataset))
        output_key = case['output_suffix'].format(model=manifest['model'])
        # The official judge accepts an absolute suffix; no copies or shared-dataset writes.
        case['output_suffix'] = str(Path(manifest['files'][record['id']]['path']).resolve(strict=True))
        rows = judge_case(case, manifest['model'], dataset, Path(run) / 'api_raw', config, None, call=call)
        for row in rows:
            row['output_key'] = output_key
        result = {row['dimension']: row for row in rows}
        write_json(destination, dict(id=record['id'], signature=manifest['signature'], result=result))
        print(f'api {record["id"]}: ' + ', '.join(f'{d}={r["status"]}' for d, r in result.items()), flush=True)

    with ThreadPoolExecutor(max_workers=cfg['api_workers']) as pool:
        list(pool.map(evaluate, records))
