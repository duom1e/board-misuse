import json
import tempfile
import unittest
from pathlib import Path

from identity_boundary_audit import audit


class IdentityBoundaryAuditTest(unittest.TestCase):
    def test_frozen_removal_and_exit_failures_remain_visible(self):
        arms = ('history', 'appearance', 'alignment', 'aligned_appearance')
        identity = {'sources': {'stack': {'scores': {'cleared': {
            'n': 6, 'arms': {arm: {'emitted': 6, 'localized': 0,
                                  'overlaps_bottom': 6} for arm in arms}}}}}}
        exit_data = {'cases': [
            {'id': 'mobile_pan', 'group': 'same_shot', 'observations': 5,
             'false_carries': {'20': {'history': 5}, '30': {'history': 5}}},
            {'id': 'mobile_hard_cut', 'group': 'cut', 'observations': 5,
             'false_carries': {'20': {}, '30': {}}},
            {'id': 'mobile_white_return', 'group': 'same_shot', 'observations': 4,
             'false_carries': {'20': {}, '30': {'appearance': 1}}},
            {'id': 'dissolve_bowl', 'excluded': 'no recent reference bounding box'},
        ]}
        with tempfile.TemporaryDirectory() as directory:
            identity_path, exit_path = Path(directory) / 'identity.json', Path(directory) / 'exit.json'
            identity_path.write_text(json.dumps(identity), encoding='utf-8')
            exit_path.write_text(json.dumps(exit_data), encoding='utf-8')
            result = audit(identity_path, exit_path)
        self.assertTrue(result['assertions']['stack_cleared_all_history_arms_emit'])
        self.assertTrue(result['assertions']['stack_cleared_history_overlaps_bottom_every_time'])
        self.assertTrue(result['assertions']['mobile_pan_has_history_carries'])
        self.assertTrue(result['assertions']['mobile_return_color_can_still_carry'])
        self.assertTrue(result['assertions']['hard_cut_resets_all_arms'])
        self.assertTrue(result['assertions']['old_rule_does_not_transfer_to_new_board'])
        self.assertTrue(result['assertions']['no_automatic_identity_promotion'])
        cleared = next(row for row in result['identity_rows']
                       if row['source'] == 'stack' and row['condition'] == 'cleared')
        self.assertEqual(cleared['history_emitted'], 6)
        self.assertEqual(cleared['history_overlaps_other_board'], 6)
        white_return = next(row for row in result['exit_rows'] if row['id'] == 'mobile_white_return')
        self.assertEqual(white_return['false_carries_by_color_distance_threshold']['30']['appearance'], 1)
        self.assertEqual(white_return['false_carries_by_color_distance_threshold']['20']['appearance'], 0)
        hard_cut = next(row for row in result['exit_rows'] if row['id'] == 'mobile_hard_cut')
        self.assertEqual(sum(value for horizon in hard_cut['false_carries_by_color_distance_threshold'].values()
                             for value in horizon.values()), 0)


if __name__ == '__main__':
    unittest.main()
