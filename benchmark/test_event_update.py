import unittest
from math import asin, pi
from .event_update import EXAMPLE, update


class EventTest(unittest.TestCase):
    def test_scope(self):
        for e, i in [('bio',1), ('platform',2)]:
            p = update(*EXAMPLE, 0, e)['peer_probability']
            self.assertLess(p[i], .3)
            p[i] = .3
            self.assertEqual(p, [None,.3,.3,.3])

    def test_delay(self):
        result = update(*EXAMPLE, 0, 'delay')
        self.assertEqual(result['review_only'], [3])
        self.assertEqual(result['peer_probability'], [None,.3,.3,.3])

    def test_discount(self):
        def peer(w):
            return update(*EXAMPLE, 0, 'bio', w)['peer_probability'][1]
        self.assertEqual(peer(0), .3)
        self.assertAlmostEqual(peer(.5), (.3 + peer(1))/2)
        with self.assertRaises(ValueError):
            peer(1.1)

    def test_unattributed(self):
        for e in ('unknown','private'):
            self.assertEqual(update(*EXAMPLE, 0, e)['peer_probability'],
                             [None,.3,.3,.3])

    def test_normal_quadrant_identity(self):
        # With p=.5 the exact conditional probability is known.
        p = update([.5]*4, *EXAMPLE[1:], 0, 'bio')['peer_probability'][1]
        self.assertAlmostEqual(p, .5-asin(.4)/pi, delta=.01)
