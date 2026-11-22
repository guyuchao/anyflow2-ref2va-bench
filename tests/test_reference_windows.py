"""Reference metadata windows must reach the judge's actual image inputs."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from anyflow_ref2va_bench.official.engine.rfir import media
from anyflow_ref2va_bench.upstream import case_for_record, source_case


class ReferenceWindowTests(unittest.TestCase):
    def test_adapter_preserves_video_windows_with_or_without_official_root(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.mp4'
            path.write_bytes(b'fixture')
            case = source_case('action_reference/016')
            record = {'id': 'fixture', 'case_id': case['case_id'], 'references': [
                {'type': 'video', 'path': str(path), 'start_sec': 1., 'end_sec': 2.}]}
            for root in (None, Path(directory)):
                with patch('anyflow_ref2va_bench.upstream.file_hash', return_value='same'):
                    result = case_for_record(record, root, reference_windows=True)
                self.assertEqual(result['reference_video_windows'], [{'start_sec': 1., 'end_sec': 2.}])
                with patch('anyflow_ref2va_bench.upstream.file_hash', return_value='same'):
                    self.assertNotIn('reference_video_windows', case_for_record(record, root))

    def test_rounded_end_exclusive_bounds_and_invalid_windows(self):
        info = {'fps': 24., 'frames': 240}
        self.assertEqual(media.reference_window(info, {'end_sec': 4.458}), (0, 107))
        self.assertEqual(media.reference_window(info, {'start_sec': 2}), (48, 240))
        for window in ({'start_sec': -1}, {'end_sec': 0}, {'end_sec': float('nan')},
                       {'start_sec': 20}, {'start_sec': 2, 'end_sec': 1}):
            with self.assertRaises(ValueError): media.reference_window(info, window)

    def evidence(self, window, *, display=False, rough=False):
        case = source_case('action_reference/016')
        case['path_base'] = ''
        case['inputs']['video'] = ['reference.mp4']
        case['inputs']['image'] = []
        if rough: case['task_id'] = 'rough_storyboard'
        if window is not None: case['reference_video_windows'] = [window]
        info = {'frames': 100, 'fps': 10., 'duration': 10., 'width': 64, 'height': 64}
        timeline = dict(info, times=[i / 10 for i in range(100)], presentation_origin_seconds=0.)
        def frames(path, indices, *args):
            return [({'type': 'test_image', 'index': i}, {'frame_index': i,
                'timestamp_seconds': i / 10, 'normalized_position': i / 99}) for i in indices]
        with patch.object(media, 'video_info', return_value=copy.deepcopy(info)), \
             patch.object(media, 'presentation_timeline', side_effect=lambda p: copy.deepcopy(timeline)), \
             patch.object(media, 'sha256', return_value='fixture'), \
             patch.object(media, 'reference_frames', side_effect=frames), \
             patch.object(media, 'extract', side_effect=frames), \
             patch.object(media, 'extract_display_frames', side_effect=frames), \
             patch.object(media, 'fixed_reference_frames', return_value=frames(None, [0, 20, 25, 30, 99])):
            return media._prepare_evidence(Path('/fixture'), case, Path('/fixture/output.mp4'),
                                           64, None, Path('/anchors'), display_timeline=display)

    def test_images_and_timestamps_are_cropped_in_both_decoder_modes(self):
        for display in (False, True):
            parts, manifest = self.evidence({'start_sec': 2., 'end_sec': 3.}, display=display)
            refs = [x for x in manifest['items'] if x['label'].startswith('Reference Video')]
            self.assertEqual([x['frame_index'] for x in refs], list(range(20, 30)))
            self.assertAlmostEqual(refs[0]['timestamp_seconds'], 0.)
            self.assertAlmostEqual(refs[-1]['timestamp_seconds'], .9)
            self.assertEqual(refs[0]['source_timestamp_seconds'], 2.)
            self.assertAlmostEqual(refs[-1]['normalized_position'], 1.)
            self.assertAlmostEqual(manifest['time_context']['reference_duration_seconds']['Reference Video 1'], 1.)
            actual_images = [x['index'] for x in parts if x['type'] == 'test_image']
            self.assertEqual(actual_images[::2], list(range(20, 30)))
            generated = [x for x in manifest['items'] if x['label'].startswith('Generated Video')]
            self.assertEqual(generated[-1]['frame_index'], 99)

    def test_no_window_keeps_full_reference(self):
        _, manifest = self.evidence(None)
        refs = [x for x in manifest['items'] if x['label'].startswith('Reference Video')]
        self.assertEqual((refs[0]['frame_index'], refs[-1]['frame_index']), (0, 99))
        self.assertNotIn('source_timestamp_seconds', refs[0])

    def test_fixed_anchors_outside_window_do_not_reach_judge(self):
        _, manifest = self.evidence({'start_sec': 2., 'end_sec': 3.}, rough=True)
        refs = [x for x in manifest['items'] if x['label'].startswith('Reference Video')]
        self.assertEqual([x['frame_index'] for x in refs], [20, 25])
        with self.assertRaisesRegex(ValueError, 'No fixed reference anchors'):
            self.evidence({'start_sec': 4., 'end_sec': 5.}, rough=True)


if __name__ == '__main__':
    unittest.main()
