"""Offline checks for observed release encodings and manual approval/export gates."""
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tutor_rag.mathdial import collect_mathdial_candidates
from tutor_rag.mathdial_review import candidate_hash, export_approved, propose_strategy, verify_export_masks
from tutor_rag.pedagogy_data import read_jsonl

FIXTURES = Path(__file__).parent / 'fixtures/pedagogy'


class ReviewTests(unittest.TestCase):
    def setUp(self):
        guard = patch.object(socket, 'socket', side_effect=AssertionError('network forbidden'))
        guard.start(); self.addCleanup(guard.stop)
        self.raw = read_jsonl(FIXTURES / 'mathdial_raw.jsonl')[0]
        candidates, _ = collect_mathdial_candidates([self.raw], split='train', schema_verified=True,
            license_info={'name': 'Test license', 'url': None})
        self.candidate = next(c for c in candidates if c['original_label'] == 'telling')
        self.candidate.update(assigned_split='train', block_reasons=[])
        self.candidate['proposal'] = propose_strategy(self.candidate)
        self.candidate['candidate_sha256'] = candidate_hash(self.candidate)

    def approval(self, candidate=None):
        c = candidate or self.candidate
        return {c['example_id']: {'decision': 'approve', 'candidate_sha256': c['candidate_sha256'],
            'chosen_move': 'explanation', 'reviewer': 'Test human', 'rationale': 'Reviewed context, accuracy, tone and strategy.',
            'quality_approved': True, 'response_override': None}}

    def test_default_export_has_no_automatic_approvals(self):
        eligible, quarantine = export_approved([self.candidate], [], {})
        self.assertEqual(eligible, [])
        self.assertIn('manual_review_not_approved', quarantine[0]['reasons'])
        rows, quarantine = export_approved([self.candidate], [], self.approval())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['review_status'], 'approved')
        self.assertEqual(rows[0]['provenance']['label_mapping']['original'], 'telling')
        self.assertEqual(rows[0]['provenance']['label_mapping']['status'], 'reviewed')
        self.assertEqual(quarantine, [])

    def test_approved_records_cannot_export_without_mask_verification(self):
        reviewed, _ = export_approved([self.candidate], [], self.approval())
        with tempfile.TemporaryDirectory() as directory:
            records, report = verify_export_masks(reviewed, Path(directory)/'missing')
        self.assertEqual(records, [])
        self.assertEqual(report['status'], 'blocked')
        self.assertEqual(report['failures'][0]['reason'], 'export_mask_verification_blocked')


if __name__ == '__main__':
    unittest.main()
