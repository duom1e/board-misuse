import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from apply_vlm_gate import review_timeline, runs_of, validate_source
from board_food_review import file_sha256, gated_status, make_review
import review_combined as rc


def answer(boards=None, food=None):
    return json.dumps({'boards': boards or [], 'food': food or []})


class ValidationTest(unittest.TestCase):
    def test_empty_board_is_present_without_contact_claim(self):
        review = make_review(answer([[100, 100, 500, 500]]), {'frame': 3})
        self.assertEqual(gated_status('present', review), 'present')
        self.assertEqual(gated_status('present', review, require_food=True), 'uncertain_vlm_no_food')
        self.assertEqual(review['board_state'], 'candidate_present')
        self.assertEqual(review['food_observation'], 'not_detected')
        self.assertFalse(review['physical_contact_verified'])

    def test_invalid_outputs_are_unknown_not_empty(self):
        for raw in ['broken', '{"boards":[]', '[]', '{"boards":[]}',
                    '{"boards":null,"food":[]}', '{"boards":"yes","food":[]}',
                    '{"boards":[],"boards":[],"food":[]}',
                    answer([[0, 0, 0, 100]]), answer([[0, 0, 1001, 100]]),
                    answer([[False, 0, 100, 100]]), answer([[0, 0, 10.5, 100]]),
                    answer(food=[[0, 0, float('nan'), 100]])]:
            with self.subTest(raw=raw):
                review = make_review(raw, {})
                self.assertFalse(review['valid'])
                self.assertIsNone(review['boards'])
                self.assertEqual(review['board_state'], 'unknown')
                self.assertEqual(gated_status('present', review), 'uncertain_vlm_invalid')
                self.assertEqual(review['raw'], raw)

    def test_no_board_is_distinct_from_no_food(self):
        review = make_review(answer(food=[[10, 10, 20, 20]]), {})
        self.assertTrue(review['valid'])
        self.assertEqual(gated_status('present', review), 'uncertain_vlm_no_board')

    def test_cooccurrence_does_not_prove_contact(self):
        review = make_review(answer([[10, 10, 200, 200]], [[800, 800, 900, 900]]), {})
        self.assertEqual(review['cooccurrence'], 'detected')
        self.assertFalse(review['physical_contact_verified'])
        self.assertFalse(review['compliance_determined'])
        self.assertEqual(review['status'], 'needs_review')
        self.assertEqual(gated_status('absent', review), 'absent')


class Array:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class Boxes:
    def __init__(self, boxes):
        self.xyxy = Array(boxes)
        self.conf = Array([.9] * len(boxes))
        self.cls = Array([0] * len(boxes))
        self.count = len(boxes)

    def __len__(self):
        return self.count


class Detector:
    names = {0: 'vegetable'}

    def __init__(self, boxes):
        self.boxes = boxes

    def predict(self, **kwargs):
        return [SimpleNamespace(boxes=Boxes(self.boxes))]


class CombinedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image = Path(self.tmp.name) / 'frame.png'
        Image.new('RGB', (640, 360), 'white').save(self.image)
        self.detectors = {'board': Detector([[100, 60, 300, 200]]),
                          'food': Detector([[120, 80, 160, 100]])}

    def run_joint(self, raw, **kwargs):
        with patch.object(rc, 'ask_vlm', return_value=raw) as query:
            result, _ = rc.analyze(self.image, self.detectors, {'revision': 'test'},
                                   vlm_review='board-food', **kwargs)
        query.assert_called_once()
        return result

    def test_joint_empty_board_and_prompt_provenance(self):
        result = self.run_joint(answer([[100, 100, 500, 500]]))
        self.assertEqual(result['board_presence'], 'present')
        self.assertTrue(result['position_usable'])
        record = result['vlm_joint_review']
        self.assertEqual(record['source']['image_sha256'], file_sha256(self.image))
        self.assertEqual(record['source']['pixel_hash_kind'], 'decoded_rgb_uint8')
        self.assertEqual(result['provenance']['board_prompt_sha256'], record['prompt_sha256'])
        self.assertIn('空板仍保留存在性', rc.report_text(result))

    def test_invalid_joint_never_uses_detector_position(self):
        result = self.run_joint('{"boards":')
        self.assertEqual(result['board_presence'], 'unknown')
        self.assertFalse(result['position_usable'])
        self.assertEqual(result['board_geometry_boxes'], [])
        self.assertEqual(result['food_regions'][0]['location'], 'uncertain')

    def test_inference_failure_is_saved_as_unknown(self):
        with patch.object(rc, 'ask_vlm', side_effect=RuntimeError('inference failed')):
            result, _ = rc.analyze(self.image, self.detectors, {}, vlm_review='board-food')
        self.assertEqual(result['board_presence'], 'unknown')
        self.assertIn('inference failed', result['vlm_joint_review']['error'])

    def test_no_vlm_remains_zero_calls_and_rejects_joint_mode(self):
        with patch.object(rc, 'ask_vlm') as query:
            result, _ = rc.analyze(self.image, self.detectors, no_vlm=True)
            self.assertIsNone(result['vlm_joint_review'])
            with self.assertRaises(ValueError):
                rc.analyze(self.image, self.detectors, no_vlm=True, vlm_review='board-food')
        query.assert_not_called()

    def test_shortside_guard_clears_otherwise_usable_geometry(self):
        # Area=.417<.6, short side=.861>=.85: old tests missed this conflict.
        self.detectors['board'] = Detector([[0, 0, 310, 310]])
        result, _ = rc.analyze(self.image, self.detectors, no_vlm=True)
        self.assertEqual(result['board_presence'], 'uncertain_frame_filling')
        self.assertFalse(result['position_usable'])
        self.assertEqual(result['board_geometry_boxes'], [])
        self.assertEqual(result['food_regions'][0]['location'], 'uncertain')
        self.assertEqual(result['board_boxes'], [[0, 0, 310, 310]])

    def test_joint_food_cannot_restore_frame_filling_position(self):
        self.detectors['board'] = Detector([[0, 0, 310, 310]])
        result = self.run_joint(answer([[0, 0, 1000, 1000]], [[100, 100, 200, 200]]))
        self.assertEqual(result['vlm_joint_review']['cooccurrence'], 'detected')
        self.assertEqual(result['board_presence'], 'uncertain_frame_filling')
        self.assertFalse(result['position_usable'])

    def test_human_box_remains_authoritative_on_invalid_joint(self):
        result = self.run_joint('bad', human_box=[100, 100, 500, 500])
        self.assertEqual(result['board_presence'], 'present_human_box')
        self.assertTrue(result['position_usable'])
        self.assertFalse(result['vlm_joint_review']['valid'])

    def test_invalid_tile_boxes_are_not_mapped(self):
        with patch.object(rc, 'ask_vlm', side_effect=[answer()] + [answer([[0, 0, 2000, 100]])] * 4):
            result, _ = rc.analyze(self.image, self.detectors, {}, tiling_fallback=True)
        self.assertEqual(result['board_presence'], 'absent')
        self.assertFalse(result['position_usable'])

    def test_full_tile_boxes_do_not_become_precise_after_mapping(self):
        with patch.object(rc, 'ask_vlm', side_effect=[answer()] + [answer([[0, 0, 1000, 1000]])] * 4):
            result, _ = rc.analyze(self.image, self.detectors, {}, tiling_fallback=True)
        self.assertEqual(result['board_presence'], 'absent')
        self.assertFalse(result['position_usable'])
        self.assertEqual(result['tiling_review']['tiles_with_board'], 0)
        self.assertEqual(result['food_regions'][0]['location'], 'uncertain')

    def test_mixed_tile_boxes_only_keep_tight_geometry(self):
        raw = answer([[0, 0, 1000, 1000], [100, 100, 200, 200]])
        with patch.object(rc, 'ask_vlm', side_effect=[answer(), raw] + [answer()] * 3):
            result, _ = rc.analyze(self.image, self.detectors, {}, tiling_fallback=True)
        self.assertEqual(result['board_presence'], 'present_tiling_fallback')
        self.assertEqual(len(result['board_geometry_boxes']), 1)
        self.assertEqual(result['tiling_review']['evidence'][0]['rejected_coarse_indices'], [0])


class Capture:
    def __init__(self, fail=False):
        self.fail = fail

    def set(self, key, value):
        self.frame = value
        return True

    def read(self):
        return (False, None) if self.fail else (True, np.zeros((12, 16, 3), dtype=np.uint8))

    def get(self, key):
        return self.frame + 1


class VideoReviewTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{'frame': 2, 'seconds': .1, 'shot_id': 'shot1', 'status': 'present'},
                     {'frame': 3, 'seconds': .2, 'shot_id': 'shot2', 'status': 'absent'}]

    def test_read_failure_is_not_unreviewed_present(self):
        rows, calls = review_timeline(self.rows, Capture(fail=True), None, {})
        self.assertEqual(rows[0]['status_gated'], 'uncertain_frame_read_failed')
        self.assertEqual(calls, 0)
        self.assertNotIn('status_gated', self.rows[0])

    def test_answer_applies_only_to_source_frame(self):
        def reviewer(image, source):
            return make_review(answer([[10, 10, 100, 100]]), source)
        rows, calls = review_timeline(self.rows, Capture(), reviewer, {'video_sha256': 'abc'})
        self.assertEqual(calls, 1)
        self.assertEqual(rows[0]['status_gated'], 'present')
        self.assertEqual(rows[1]['status_gated'], 'absent')
        self.assertNotIn('vlm_review', rows[1])
        self.assertEqual(rows[0]['vlm_review']['source']['frame'], 2)
        self.assertEqual(rows[0]['vlm_review']['source']['shot_id'], 'shot1')
        self.assertEqual(rows[0]['vlm_review']['scope'], 'source_frame_only')

    def test_wrong_frame_shot_pixels_or_source_rejected(self):
        for field in ('video_sha256', 'frame', 'shot_id', 'pixel_sha256'):
            def reviewer(image, source):
                return make_review(answer([[10, 10, 100, 100]]), source | {field: 'wrong'})
            with self.subTest(field=field):
                rows, _ = review_timeline(self.rows, Capture(), reviewer, {'video_sha256': 'abc'})
                self.assertEqual(rows[0]['status_gated'], 'uncertain_source_mismatch')

    def test_detector_frame_hash_mismatch_skips_inference(self):
        for digest in ('wrong', '', None):
            original = [self.rows[0] | {'pixel_sha256': digest}]
            rows, calls = review_timeline(original, Capture(), None, {})
            self.assertEqual(calls, 0)
            self.assertEqual(rows[0]['status_gated'], 'uncertain_source_mismatch')

    def test_mutating_callback_cannot_rebind_answer(self):
        def reviewer(image, source):
            source['frame'] = 999
            return make_review(answer([[10, 10, 100, 100]]), source)
        rows, _ = review_timeline(self.rows, Capture(), reviewer, {})
        self.assertEqual(rows[0]['status_gated'], 'uncertain_source_mismatch')
        self.assertEqual(rows[0]['vlm_review']['source']['frame'], 2)

    def test_nonfinite_decoder_position_skips_inference(self):
        capture = Capture()
        capture.get = lambda _: float('nan')
        rows, calls = review_timeline(self.rows, capture, None, {})
        self.assertEqual(calls, 0)
        self.assertEqual(rows[0]['status_gated'], 'uncertain_source_mismatch')
        json.dumps(rows, allow_nan=False)

    def test_empty_timeline(self):
        self.assertEqual(review_timeline([], None, None, {}), ([], 0))
        self.assertEqual(runs_of([]), [])

    def test_video_binding_and_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / 'video.mp4'
            video.write_bytes(b'test')
            metadata = {'video': str(video), 'video_sha256': file_sha256(video)}
            self.assertEqual(validate_source(video, metadata)['detector_binding'], 'sha256')
            video.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                validate_source(video, metadata)
            with self.assertRaises(ValueError):
                validate_source(video, {'video': str(video.with_name('other.mp4'))})
            with self.assertRaises(ValueError):
                validate_source(video, {'video': str(video), 'video_sha256': ''})
            self.assertEqual(validate_source(video, {'video': str(video)})['detector_binding'], 'legacy_path_only')


if __name__ == '__main__':
    unittest.main()
