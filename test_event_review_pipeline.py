import copy
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from board_food_review import file_sha256, image_identity
from review_misuse_events import load_package, read_json, replay_package, write_json, write_report


class EventPackageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        image = Image.new('RGB', (16, 12), 'white')
        image.save(self.root / 'image.png')
        self.samples = [{'id': f'f{frame}', 'frame': frame, 'seconds': frame / 25,
                         'image': 'image.png', 'image_sha256': file_sha256(self.root / 'image.png'),
                         **image_identity(image), 'model_review': None} for frame in (10, 12, 14, 16)]
        self.evidence = {'schema_version': 1, 'source': {'id': 'synthetic-test-only', 'fps': 25.,
                         'video_sha256': 'a' * 64, 'frame_count': 100},
                         'range_inclusive': [10, 16], 'samples': self.samples}
        (self.root / 'policy.txt').write_text('Synthetic test rule, not a real site policy.', encoding='utf-8')
        provenance = {'reviewed_by': 'test fixture', 'note': 'synthetic unit test only'}
        self.review = {'schema_version': 1, 'scope': 'controlled',
                       'taxonomy': {'meat': 'test meat', 'vegetable': 'test plant'},
                       'settings': {'confirmations': 2, 'max_gap_seconds': .3},
                       'shots': [{'id': 's1', 'start_frame': 0, 'end_frame': 99, **provenance}],
                       'board_bindings': [{'id': 'b1', 'shot_id': 's1', 'start_frame': 0, 'end_frame': 99, **provenance}],
                       'policies': [{'id': 'p1', 'shot_id': 's1', 'board_id': 'b1', 'start_frame': 0,
                                     'end_frame': 99, 'scope': 'controlled', 'allowed_foods': ['vegetable'],
                                     'prohibited_foods': ['meat'], **provenance,
                                     'evidence': {'path': 'policy.txt', 'sha256': file_sha256(self.root / 'policy.txt')}}],
                       'observations': [{'id': f'o{sample["frame"]}', 'sample_id': sample['id'], 'approved': True,
                                         'shot_id': 's1', 'board_id': 'b1', 'target_id': 't1', 'food': 'meat',
                                         'contact': 'direct' if sample['frame'] < 14 else 'held', **provenance}
                                        for sample in self.samples]}

    def save(self):
        write_json(self.root / 'evidence.json', self.evidence)
        self.review['evidence_sha256'] = file_sha256(self.root / 'evidence.json')
        write_json(self.root / 'review.json', self.review)

    def load(self):
        self.save()
        return load_package(self.root / 'evidence.json', self.root / 'review.json', verify_video=False)

    def test_direct_conflict_deduplicated_and_closed_by_held(self):
        result = replay_package(*self.load())
        event, = result['events']
        self.assertEqual(event['kind'], 'controlled_conflict')
        self.assertEqual((event['first_supported_frame'], event['last_supported_frame'], event['closed_at']), (10, 12, 14))
        self.assertEqual(event['observation_ids'], ['o10', 'o12'])
        self.assertFalse(event['compliance_determined'])
        self.assertEqual(event['confirmation_delay_source_seconds'], .08)

    def test_allowed_missing_rule_and_unknown_contact_have_no_events(self):
        base = copy.deepcopy(self.review)
        for case in ('allowed', 'no_rule', 'unknown', 'container', 'unapproved'):
            self.review = copy.deepcopy(base)
            if case == 'allowed':
                self.review['policies'][0].update(allowed_foods=['meat'], prohibited_foods=['vegetable'])
            elif case == 'no_rule':
                self.review['policies'] = []
            else:
                for row in self.review['observations']:
                    if case == 'unapproved':
                        row['approved'] = False
                    else:
                        row['contact'] = case
            with self.subTest(case=case):
                self.assertEqual(replay_package(*self.load())['events'], [])

    def test_unlisted_food_is_not_an_implicit_prohibition(self):
        self.review['policies'][0]['prohibited_foods'] = []
        result = replay_package(*self.load())
        self.assertEqual(result['events'], [])
        self.assertIn('food_not_covered_by_policy', [r['reason'] for r in result['observations']])

    def test_policy_artifact_and_image_tampering_rejected(self):
        self.save()
        (self.root / 'policy.txt').write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'policy evidence hash'):
            load_package(self.root / 'evidence.json', self.root / 'review.json')
        self.review['policies'] = []
        self.save()
        Image.new('RGB', (16, 12), 'black').save(self.root / 'image.png')
        with self.assertRaisesRegex(ValueError, 'image file hash'):
            load_package(self.root / 'evidence.json', self.root / 'review.json')

    def test_wrong_evidence_hash_fails_before_replay(self):
        self.save()
        self.review['evidence_sha256'] = 'b' * 64
        write_json(self.root / 'review.json', self.review)
        with self.assertRaisesRegex(ValueError, 'different evidence'):
            load_package(self.root / 'evidence.json', self.root / 'review.json')

    def test_overlapping_policies_including_endpoint_rejected(self):
        self.review['policies'][0]['end_frame'] = 12
        other = copy.deepcopy(self.review['policies'][0])
        other.update(id='p2', start_frame=12, end_frame=99)
        self.review['policies'].append(other)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            self.load()

    def test_mixed_scopes_rejected_and_site_output_kept_separate(self):
        self.review['policies'][0]['scope'] = 'verified_site'
        with self.assertRaisesRegex(ValueError, 'mixed'):
            self.load()
        # Synthetic contract test only; no real site assertion is produced by the project demo.
        self.review['scope'] = 'verified_site'
        evidence, review = self.load()
        with self.assertRaisesRegex(ValueError, 'verified source video'):
            replay_package(evidence, review)
        # This flag only simulates a successful verifier for the policy mapping unit test.
        evidence['verification'] = {'source_video_verified': True}
        result = replay_package(evidence, review)
        self.assertEqual(result['events'][0]['kind'], 'site_rule_conflict')
        self.assertFalse(result['compliance_determined'])

    def test_food_typo_and_unknown_policy_category_rejected(self):
        self.review['observations'][0]['food'] = 'typo'
        with self.assertRaisesRegex(ValueError, 'unknown food'):
            self.load()
        self.review['observations'][0]['food'] = 'unknown'
        self.review['policies'][0]['prohibited_foods'] = ['unknown']
        with self.assertRaisesRegex(ValueError, 'declared food'):
            self.load()

    def test_target_food_change_and_duplicate_capture_rejected(self):
        self.review['observations'][1]['food'] = 'vegetable'
        with self.assertRaisesRegex(ValueError, 'food changes'):
            self.load()
        self.review['observations'][1]['food'] = 'meat'
        duplicate = self.review['observations'][0] | {'id': 'duplicate'}
        self.review['observations'].append(duplicate)
        with self.assertRaisesRegex(ValueError, 'duplicate reviewed'):
            self.load()

    def test_different_targets_same_frame_are_independent(self):
        self.review['observations'].extend([r | {'id': 'other-' + r['id'], 'target_id': 't2'}
                                             for r in self.review['observations'][:2]])
        self.assertEqual(len(replay_package(*self.load())['events']), 2)

    def test_model_archive_does_not_change_reviewed_event(self):
        expected = replay_package(*self.load())['events']
        for sample in self.samples:
            sample['model_review'] = {'source': {'video_sha256': 'a' * 64, 'frame': sample['frame'],
                                      **{key: sample[key] for key in ('width', 'height', 'pixel_sha256', 'pixel_hash_kind')}},
                                      'origin': 'manual', 'contact': 'identity_lost', 'delivered': 90000}
        result = replay_package(*self.load())
        self.assertEqual(result['events'], expected)
        self.assertEqual(result['summary']['model_records_archived'], 4)

    def test_model_wrong_capture_binding_rejected(self):
        self.samples[0]['model_review'] = {'source': {'frame': 999}}
        with self.assertRaisesRegex(ValueError, 'model archive'):
            self.load()

    def test_shot_cut_and_board_generation_cannot_reuse_old_binding(self):
        self.review['shots'][0]['end_frame'] = 12
        self.review['shots'].append(self.review['shots'][0] | {'id': 's2', 'start_frame': 13, 'end_frame': 99})
        self.review['board_bindings'][0]['end_frame'] = 12
        self.review['policies'][0]['end_frame'] = 12
        for row in self.review['observations'][2:]:
            row['approved'] = False
        result = replay_package(*self.load())
        self.assertEqual(result['events'][0]['close_reason'], 'shot_cut')
        self.assertEqual(result['events'][0]['closed_at'], 13)
        self.review['observations'][2]['approved'] = True
        with self.assertRaisesRegex(ValueError, 'generation/shot'):
            self.load()

    def test_old_board_rule_does_not_transfer_after_same_shot_board_replacement(self):
        # A board left in the old frame can overlap a newly revealed physical board.
        # Board generations and policy evidence are intentionally distinct.
        self.review['board_bindings'][0]['end_frame'] = 12
        self.review['board_bindings'].append({
            'id': 'b2-generation', 'shot_id': 's1', 'start_frame': 13, 'end_frame': 99,
            'reviewed_by': 'test fixture', 'note': 'Synthetic second board generation.'})
        self.review['policies'][0].update(end_frame=12, allowed_foods=['meat'], prohibited_foods=['vegetable'])
        for row in self.review['observations'][:2]:
            row.update(board_id='b1', target_id='old-target')
        for row in self.review['observations'][2:]:
            row.update(board_id='b2-generation', target_id='new-target', contact='direct')

        # No policy for the newly revealed board: old policy is not inherited.
        self.review['policies'][0]['evidence'] = {
            'path': 'policy.txt', 'sha256': file_sha256(self.root / 'policy.txt')}
        result = replay_package(*self.load())
        self.assertEqual(result['events'], [])
        self.assertEqual([r['reason'] for r in result['observations'] if r['board'] == 'b2-generation'],
                         ['missing_or_invalid_policy', 'missing_or_invalid_policy'])

        # A separately reviewed, explicitly prohibited rule applies to b2 only.
        (self.root / 'policy_b2.txt').write_text('Synthetic rule for second board only.', encoding='utf-8')
        policy_b2 = self.review['policies'][0] | {
            'id': 'p2', 'board_id': 'b2-generation', 'start_frame': 13, 'end_frame': 99,
            'allowed_foods': ['vegetable'], 'prohibited_foods': ['meat'],
            'evidence': {'path': 'policy_b2.txt', 'sha256': file_sha256(self.root / 'policy_b2.txt')}}
        self.review['policies'].append(policy_b2)
        result = replay_package(*self.load())
        event, = result['events']
        self.assertEqual(event['board'], 'b2-generation')
        self.assertEqual(event['policy_id'], 'p2')
        self.assertEqual(event['frames'], [14, 16])

    def test_integer_frames_required(self):
        for bad in (True, -1, 1.5):
            self.samples[0]['frame'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load()

    def test_huge_numeric_settings_are_rejected_cleanly(self):
        self.review['settings']['max_gap_seconds'] = 10**1000
        with self.assertRaisesRegex(ValueError, 'finite gap'):
            self.load()

    def test_json_duplicate_keys_and_nonfinite_are_rejected(self):
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'):
            (self.root / 'bad.json').write_text(raw, encoding='utf-8')
            with self.assertRaises(ValueError):
                read_json(self.root / 'bad.json')

    def test_invalid_model_object_is_a_validation_error(self):
        self.samples[0]['model_review'] = []
        with self.assertRaisesRegex(ValueError, 'object required'):
            self.load()

    def test_cli_contract_requires_available_original_video(self):
        self.save()
        with self.assertRaisesRegex(ValueError, 'source.video'):
            load_package(self.root / 'evidence.json', self.root / 'review.json')

    def test_actual_video_pixel_swap_is_rejected(self):
        import cv2
        import numpy as np
        from review_misuse_events import prepare_package
        video = self.root / 'fixture.avi'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (32, 24))
        self.assertTrue(writer.isOpened())
        for level in (10, 200):
            writer.write(np.full((24, 32, 3), level, dtype=np.uint8))
        writer.release()
        output = self.root / 'prepared'
        evidence, review = prepare_package(video, [0, 1], output)
        loaded, _ = load_package(output / 'evidence.json', output / 'review.json')
        self.assertTrue(loaded['verification']['source_video_verified'])
        first, second = evidence['samples']
        for key in ('image', 'image_sha256', 'width', 'height', 'pixel_sha256', 'pixel_hash_kind'):
            first[key] = second[key]
        write_json(output / 'evidence.json', evidence)
        review['evidence_sha256'] = file_sha256(output / 'evidence.json')
        write_json(output / 'review.json', review)
        with self.assertRaisesRegex(ValueError, 'source video pixels mismatch'):
            load_package(output / 'evidence.json', output / 'review.json')

    def test_report_refuses_overwrite_and_has_no_compliance_claim(self):
        result = replay_package(*self.load())
        output = self.root / 'report'
        write_report(result, output)
        self.assertTrue((output / 'events.json').is_file())
        self.assertIn('不代表自动认定现场违规', (output / 'report.md').read_text(encoding='utf-8'))
        with self.assertRaises(ValueError):
            write_report(result, output)


if __name__ == '__main__':
    unittest.main()
