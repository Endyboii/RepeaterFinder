import unittest
import numpy as np
from repeaterfinder import analyze_periodicity, StructureResult, DEFAULT_MIN_STRUCTURES, DEFAULT_FREQUENCY_THRESHOLD

class TestRepeaterFinder(unittest.TestCase):

    def test_analyze_periodicity_perfect_x_repeat(self):
        """Test perfect periodicity along the X-axis."""
        positions = [
            (0, 0), (32, 1), (64, 0), (96, 1),
            (128, 0), (160, 1), (192, 0), (224, 1)
        ]
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertTrue(is_periodic_x)
        self.assertEqual(x_interval, 32)
        self.assertAlmostEqual(x_score, 1.0)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_interval)
        self.assertIsNone(z_score)

    def test_analyze_periodicity_perfect_z_repeat(self):
        """Test perfect periodicity along the Z-axis."""
        positions = [
            (0, 0), (1, 32), (0, 64), (1, 96),
            (0, 128), (1, 160), (0, 192), (1, 224)
        ]
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertTrue(is_periodic_z)
        self.assertEqual(z_interval, 32)
        self.assertAlmostEqual(z_score, 1.0)

    def test_analyze_periodicity_irregular(self):
        """Test irregular positions (no significant periodicity)."""
        positions = [
            (10, 10), (25, 30), (50, 55), (80, 70), (90, 100)
        ]
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_interval)
        self.assertIsNone(z_score)

    def test_analyze_periodicity_mixed_diffs_below_threshold(self):
        """Test when diffs are mixed and fall below frequency threshold."""
        positions = [
            (0, 0), (32, 0), (60, 0), (92, 0), (128, 0)
        ]
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        # Diffs: 32, 28, 32, 36. Max count for 32 is 2. Total diffs = 4. Score = 2/4 = 0.5 (below 0.7)
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_interval)
        self.assertIsNone(z_score)

    def test_analyze_periodicity_not_enough_structures(self):
        """Test with fewer structures than min_structures threshold."""
        positions = [(0, 0), (32, 0), (64, 0)]
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_interval)
        self.assertIsNone(z_score)

    def test_analyze_periodicity_single_position(self):
        """Test with only a single structure position."""
        positions = [(0, 0)]
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_interval)
        self.assertIsNone(z_score)

    def test_analyze_periodicity_empty_positions(self):
        """Test with an empty list of positions."""
        positions = []
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_score)

    def test_analyze_periodicity_zero_interval(self):
        """Test case where the interval is zero (should not happen with unique sorted coords)."""
        positions = [
            (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)
        ] # Should be handled by np.unique
        is_periodic_x, x_interval, x_score, is_periodic_z, z_interval, z_score = \
            analyze_periodicity(positions, min_structures=4, frequency_threshold=0.7)
        
        self.assertFalse(is_periodic_x)
        self.assertIsNone(x_interval)
        self.assertIsNone(x_score)
        self.assertFalse(is_periodic_z)
        self.assertIsNone(z_interval)
        self.assertIsNone(z_score)


if __name__ == '__main__':
    unittest.main()
