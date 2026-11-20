"""A lightweight controller; scorer dependencies are imported only in workers."""
from .api import Ref2VABench
from .records import generation_samples, export_far_prompts, read_jsonl, write_jsonl

__all__ = ['Ref2VABench', 'generation_samples', 'export_far_prompts', 'read_jsonl', 'write_jsonl']
__version__ = '0.1.0'
