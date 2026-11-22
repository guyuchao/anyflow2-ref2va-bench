"""Pinned official resources; parsing and scoring belong to the official engine."""
from pathlib import Path

from .io import file_hash, read_json

ROOT = Path(__file__).with_name('official')
SOURCE = read_json(ROOT / 'source.json')


def verify_resources():
    expected = dict(SOURCE['files'], **SOURCE['dataset']['files'])
    expected.update({name: value['packaged_sha256'] for name, value in SOURCE['engine_files'].items()})
    for name, checksum in expected.items():
        if file_hash(ROOT / name) != checksum:
            raise ValueError(f'Official resource changed: {name}')
