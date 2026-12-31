

import unittest
import numpy as np

from benchmark.multifactor import (
    generate_group_factor,
    theoretical_latent_correlation,
    validate_correlation_matrix,
    simulate_multifactor,
    validate_inputs,
)


class TestTheoreticalCorrelation(unittest.TestCase):

    def setUp(self):
        self.bio_groups = ["X", "X", "Y"]
        self.platform_groups = ["P1", "P2", "P1"]
        self.clinical_groups = ["C1", "C1", "C2"]

        self.lambda_bio = np.array([0.4, 0.4, 0.4])
        self.lambda_platform = np.array([0.3, 0.3, 0.3])
        self.lambda_clinical = np.array([0.1, 0.1, 0.1])

    def test_expected_correlation_matrix(self):

        R = theoretical_latent_correlation(
            self.bio_groups,
            self.platform_groups,
            self.clinical_groups,
            self.lambda_bio,
            self.lambda_platform,
            self.lambda_clinical,
        )

        expected_R = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.0],
            [0.3, 0.0, 1.0],
        ])

        np.testing.assert_allclose(
            R,
            expected_R,
            atol=1e-10,
        )

    def test_generated_correlation_matrix_is_psd(self):

        R = theoretical_latent_correlation(
            self.bio_groups,
            self.platform_groups,
            self.clinical_groups,
            self.lambda_bio,
            self.lambda_platform,
            self.lambda_clinical,
        )

        eigenvalues = validate_correlation_matrix(R)

        self.assertTrue(
            np.all(eigenvalues >= -1e-10)
        )

    def test_invalid_non_psd_matrix_is_rejected(self):

        invalid_R = np.array([
            [1.0, 1.5],
            [1.5, 1.0],
        ])

        with self.assertRaises(ValueError):
            validate_correlation_matrix(invalid_R)

    def test_nonsymmetric_matrix_is_rejected(self):

        invalid_R = np.array([
            [1.0, 0.2],
            [0.3, 1.0],
        ])

        with self.assertRaises(ValueError):
            validate_correlation_matrix(invalid_R)

    def test_invalid_diagonal_is_rejected(self):

        invalid_R = np.array([
            [0.9, 0.2],
            [0.2, 1.0],
        ])

        with self.assertRaises(ValueError):
            validate_correlation_matrix(invalid_R)

    def test_empty_matrix_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_correlation_matrix(
                np.empty((0, 0))
            )

    def test_invalid_tolerance_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_correlation_matrix(
                np.eye(2),
                tolerance=-1,
            )

    def test_non_numeric_matrix_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_correlation_matrix(
                [["a", "b"], ["b", "a"]]
            )


class TestSimulation(unittest.TestCase):

    def test_marginal_success_rates(self):

        p = np.array([0.30, 0.40, 0.25])

        latent, success = simulate_multifactor(
            p,
            ["X", "X", "Y"],
            ["P1", "P2", "P1"],
            ["C1", "C1", "C2"],
            np.array([0.4, 0.4, 0.4]),
            np.array([0.3, 0.3, 0.3]),
            np.array([0.1, 0.1, 0.1]),
            n_worlds=100000,
            seed=42,
        )

        empirical_rates = success.mean(axis=0)

        np.testing.assert_allclose(
            empirical_rates,
            p,
            atol=0.01,
        )

    def test_shared_factors_create_binary_correlation(self):

        p = np.array([0.30, 0.30, 0.30])

        latent, success = simulate_multifactor(
            p,
            ["X", "X", "Y"],
            [None, None, None],
            [None, None, None],
            np.array([0.4, 0.4, 0.4]),
            np.zeros(3),
            np.zeros(3),
            n_worlds=100000,
            seed=42,
        )

        success_corr = np.corrcoef(
            success,
            rowvar=False,
        )

        self.assertGreater(
            success_corr[0, 1],
            0.05,
        )

        self.assertLess(
            abs(success_corr[0, 2]),
            0.02,
        )

    def test_empirical_latent_correlation_matches_theory(self):

        p = np.array([0.30, 0.30, 0.30])

        bio_groups = ["X", "X", "Y"]
        platform_groups = ["P1", "P2", "P1"]
        clinical_groups = ["C1", "C1", "C2"]

        lambda_bio = np.array([0.4, 0.4, 0.4])
        lambda_platform = np.array([0.3, 0.3, 0.3])
        lambda_clinical = np.array([0.1, 0.1, 0.1])

        latent, _ = simulate_multifactor(
            p,
            bio_groups,
            platform_groups,
            clinical_groups,
            lambda_bio,
            lambda_platform,
            lambda_clinical,
            n_worlds=100000,
            seed=42,
        )

        empirical_R = np.corrcoef(
            latent,
            rowvar=False,
        )

        theoretical_R = theoretical_latent_correlation(
            bio_groups,
            platform_groups,
            clinical_groups,
            lambda_bio,
            lambda_platform,
            lambda_clinical,
        )

        np.testing.assert_allclose(
            empirical_R,
            theoretical_R,
            atol=0.02,
        )
    def test_different_factor_dimensions_are_independent(self):

        p = np.array([0.3, 0.3])

        latent, _ = simulate_multifactor(
            p,
            bio_groups=["shared", None],
            platform_groups=[None, "shared"],
            clinical_groups=[None, None],
            lambda_bio=np.array([0.6, 0.0]),
            lambda_platform=np.array([0.0, 0.6]),
            lambda_clinical=np.array([0.0, 0.0]),
            n_worlds=100000,
            seed=42,
        )

        empirical_corr = np.corrcoef(
            latent,
            rowvar=False,
        )[0, 1]

        self.assertLess(
            abs(empirical_corr),
            0.02,
        )

    def test_same_group_receives_identical_factor(self):

        rng = np.random.default_rng(42)

        factor = generate_group_factor(
            rng,
            1000,
            ["A", "A", "B"],
        )

        np.testing.assert_array_equal(
            factor[:, 0],
            factor[:, 1],
        )

        self.assertFalse(
            np.array_equal(
                factor[:, 0],
                factor[:, 2],
            )
        )

    def test_none_groups_receive_independent_factors(self):

        rng = np.random.default_rng(42)

        factor = generate_group_factor(
            rng,
            50000,
            [None, None],
        )

        empirical_corr = np.corrcoef(
            factor,
            rowvar=False,
        )[0, 1]

        self.assertLess(
            abs(empirical_corr),
            0.02,
        )

    def test_zero_loading_removes_factor_contribution(self):

        p = np.array([0.3, 0.3])

        latent, _ = simulate_multifactor(
            p,
            ["A", "A"],
            [None, None],
            [None, None],
            np.zeros(2),
            np.zeros(2),
            np.zeros(2),
            n_worlds=100000,
            seed=42,
        )

        empirical_corr = np.corrcoef(
            latent,
            rowvar=False,
        )[0, 1]

        self.assertLess(
            abs(empirical_corr),
            0.02,
        )

    def test_decimal_loadings_with_zero_residual(self):
        with np.errstate(invalid="raise"):
            latent, success = simulate_multifactor(
                [0.3], ["B"], ["P"], ["C"], [0.8], [0.1], [0.1],
                n_worlds=10000, seed=42,
            )
        self.assertTrue(np.isfinite(latent).all())
        self.assertAlmostEqual(success.mean(), 0.3, delta=0.02)

    def test_full_loading_allows_zero_residual(self):

        p = np.array([0.3, 0.3])

        latent, _ = simulate_multifactor(
            p,
            ["A", "A"],
            [None, None],
            [None, None],
            np.ones(2),
            np.zeros(2),
            np.zeros(2),
            n_worlds=1000,
            seed=42,
        )

        np.testing.assert_array_equal(
            latent[:, 0],
            latent[:, 1],
        )

    def test_simulation_is_reproducible(self):

        args = (
            np.array([0.3, 0.4]),
            ["A", "A"],
            [None, None],
            [None, None],
            np.array([0.4, 0.4]),
            np.zeros(2),
            np.zeros(2),
        )

        latent_1, success_1 = simulate_multifactor(
            *args,
            n_worlds=1000,
            seed=123,
        )

        latent_2, success_2 = simulate_multifactor(
            *args,
            n_worlds=1000,
            seed=123,
        )

        np.testing.assert_array_equal(
            latent_1,
            latent_2,
        )

        np.testing.assert_array_equal(
            success_1,
            success_2,
        )

    def test_generator_group_ids_are_supported(self):

        rng = np.random.default_rng(42)

        group_ids = (
            group for group in ["A", "A", "B"]
        )

        factor = generate_group_factor(
            rng,
            1000,
            group_ids,
        )

        np.testing.assert_array_equal(
            factor[:, 0],
            factor[:, 1],
        )
    def test_marginal_success_rates_with_heterogeneous_loadings(self):
        
                p = np.array([0.20, 0.35, 0.50, 0.65])
        
                lambda_bio = np.array([0.5, 0.2, 0.1, 0.3])
                lambda_platform = np.array([0.2, 0.5, 0.1, 0.2])
                lambda_clinical = np.array([0.1, 0.1, 0.6, 0.2])
        
                latent, success = simulate_multifactor(
                    p,
                    ["A", "A", "B", "B"],
                    ["P1", "P2", "P1", "P2"],
                    ["C1", "C1", "C2", "C2"],
                    lambda_bio,
                    lambda_platform,
                    lambda_clinical,
                    n_worlds=100000,
                    seed=42,
                )
        
                empirical_rates = success.mean(axis=0)
        
                np.testing.assert_allclose(
                    empirical_rates,
                    p,
                    atol=0.01,
                )

    

        


class TestInputValidation(unittest.TestCase):

    def test_invalid_probability_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [1.2],
                [0.2],
                [0.2],
                [0.2],
            )

    def test_probability_equal_to_zero_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [0.0],
                [0.2],
                [0.2],
                [0.2],
            )

    def test_probability_equal_to_one_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [1.0],
                [0.2],
                [0.2],
                [0.2],
            )

    def test_negative_loading_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [0.3],
                [-0.1],
                [0.2],
                [0.2],
            )

    def test_total_loading_above_one_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [0.3],
                [0.5],
                [0.4],
                [0.2],
            )

    def test_mismatched_array_lengths_are_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [0.3, 0.4],
                [0.2],
                [0.2, 0.2],
                [0.1, 0.1],
            )

    def test_two_dimensional_input_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [[0.3, 0.4]],
                [0.2, 0.2],
                [0.2, 0.2],
                [0.1, 0.1],
            )

    def test_nan_loading_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_inputs(
                [0.3],
                [np.nan],
                [0.2],
                [0.2],
            )

    def test_unhashable_group_id_is_rejected(self):

        with self.assertRaises(ValueError):
            simulate_multifactor(
                [0.3, 0.3],
                [["A"], ["A"]],
                [None, None],
                [None, None],
                [0.2, 0.2],
                [0.2, 0.2],
                [0.2, 0.2],
                n_worlds=100,
            )

    def test_nan_group_id_is_rejected(self):

        with self.assertRaises(ValueError):
            simulate_multifactor(
                [0.3],
                [np.nan],
                [None],
                [None],
                [0.2],
                [0.2],
                [0.2],
                n_worlds=100,
            )

    def test_wrong_group_count_is_rejected(self):

        with self.assertRaises(ValueError):
            simulate_multifactor(
                [0.3, 0.4],
                ["A"],
                [None, None],
                [None, None],
                [0.2, 0.2],
                [0.2, 0.2],
                [0.2, 0.2],
                n_worlds=100,
            )

    def test_zero_worlds_is_rejected(self):

        with self.assertRaises(ValueError):
            simulate_multifactor(
                [0.3],
                ["A"],
                [None],
                [None],
                [0.2],
                [0.2],
                [0.2],
                n_worlds=0,
            )

    def test_non_integer_worlds_is_rejected(self):

        with self.assertRaises(ValueError):
            simulate_multifactor(
                [0.3],
                ["A"],
                [None],
                [None],
                [0.2],
                [0.2],
                [0.2],
                n_worlds=10.5,
            )

    


if __name__ == "__main__":
    unittest.main()
