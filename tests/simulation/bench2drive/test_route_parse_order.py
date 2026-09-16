"""XML order must not override the worker's assigned route order."""
from types import SimpleNamespace
import unittest
from cwmdrivevla.simulation.bench2drive.runtime import leaderboard

class RouteOrderingTests(unittest.TestCase):
    def call(self, parsed, requested):
        return leaderboard._parsed_in_requested_order(
            [SimpleNamespace(name='RouteScenario_'+str(x)) for x in parsed],
            [SimpleNamespace(route_id=str(x)) for x in requested])

    def test_xml_order_is_reordered_to_requested_order(self):
        values = self.call([2, 11], [11, 2])
        self.assertEqual([v.name for v in values], ['RouteScenario_11','RouteScenario_2'])

    def test_missing_route_is_rejected_before_starting_simulation(self):
        with self.assertRaisesRegex(ValueError, 'coverage'): self.call([2], [11,2])

    def test_extra_route_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'coverage'): self.call([2,11], [2])

    def test_duplicate_parsed_route_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'): self.call([2,2], [2])

    def test_duplicate_requested_route_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'): self.call([2], [2,2])

    def test_config_objects_are_preserved(self):
        obj = SimpleNamespace(name='RouteScenario_2', weather=object())
        values = leaderboard._parsed_in_requested_order([obj],[SimpleNamespace(route_id='2')])
        self.assertIs(values[0], obj)

if __name__ == '__main__': unittest.main()
