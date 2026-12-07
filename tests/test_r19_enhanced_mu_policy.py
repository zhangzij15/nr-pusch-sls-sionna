import unittest
from itertools import combinations_with_replacement

from sls.r19_enhanced_mu_policy import allocate_dmrs_ports


class EnhancedMuPolicyTest(unittest.TestCase):
    def test_six_rank_four_users_use_all_ports(self):
        ports = allocate_dmrs_ports([4] * 6)
        self.assertEqual(ports, (
            (0, 1, 6, 7), (2, 3, 8, 9), (4, 5, 10, 11),
            (12, 13, 18, 19), (14, 15, 20, 21), (16, 17, 22, 23),
        ))

    def test_every_supported_rank_mix_can_be_packed_without_harq(self):
        for count in range(7):
            for ranks in combinations_with_replacement(range(1, 5), count):
                with self.subTest(ranks=ranks):
                    ports = allocate_dmrs_ports(ranks)
                    self.assertEqual(tuple(map(len, ports)), ranks)
                    occupied = [port for ue in ports for port in ue]
                    self.assertEqual(len(set(occupied)), sum(ranks))

    def test_harq_keeps_its_rank_and_ports(self):
        reserved = {1: (14, 15, 20, 21), 4: (0, 1, 6, 7)}
        ports = allocate_dmrs_ports([4] * 6, reserved=reserved)
        self.assertEqual({ue: ports[ue] for ue in reserved}, reserved)
        self.assertEqual(len({p for ue in ports for p in ue}), 24)

    def test_harq_can_fragment_a_group_below_the_layer_cap(self):
        reserved = {0: (7, 12, 13), 1: (9, 14, 15), 2: (11, 16, 17)}
        self.assertIsNone(allocate_dmrs_ports([3, 3, 3, 4], reserved=reserved))

    def test_invalid_counts_ranks_and_reservations_are_rejected(self):
        for ranks, reserved, message in (
            ([1] * 7, {}, "6 UEs"), ([5], {}, "rank"), ([True], {}, "rank"),
            ([4], {0: (0, 1, 2, 3)}, "legal"), ([2], {0: (0, 1, 6, 7)}, "legal"),
            ([1, 2], {0: (0,), 1: (0, 1)}, "overlap"), ([1], {1: (1,)}, "index"),
        ):
            with self.subTest(ranks=ranks, reserved=reserved), self.assertRaisesRegex(ValueError, message):
                allocate_dmrs_ports(ranks, reserved=reserved)
