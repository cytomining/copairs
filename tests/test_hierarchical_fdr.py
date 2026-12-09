"""Tests for hierarchical FDR correction."""

import numpy as np
import pandas as pd
import pytest

import copairs.map.map as map_module
from copairs.map.map import mean_average_precision, mean_average_precision_hierarchical
from copairs.matching import UnpairedException
from copairs.map.hierarchical_fdr import (
    apply_fdr_correction,
    apply_hierarchical_fdr_correction,
)


def run_map(ap_scores, hierarchical):
    """Run mAP per compound and dose, with or without hierarchical FDR."""
    kwargs = dict(
        sameby=["compound", "dose"],
        null_size=100,
        threshold=0.05,
        seed=42,
        progress_bar=False,
        null="copied",  # a mock AP table has no pairs to permute
    )
    if hierarchical:
        return mean_average_precision_hierarchical(
            ap_scores, hierarchical_by=["compound"], **kwargs
        )
    return mean_average_precision(ap_scores, **kwargs)


def test_hierarchical_dependence_at_monte_carlo_resolution(monkeypatch):
    """Distinguish both dependence models at the resolution of sampled p-values."""
    scores = pd.DataFrame(
        {"compound": np.repeat(np.arange(1000), 6), "dose": np.tile(np.arange(6), 1000)}
    )
    active = scores["compound"] < 80
    p_min = 1 / 10001
    scores["p_value"] = np.where(active, p_min, 1.0)
    monkeypatch.setattr(map_module, "get_map_pvalue", lambda **kwargs: scores.copy())
    args = (scores, ["compound", "dose"], 10000, 0.05)

    default = mean_average_precision_hierarchical(*args, hierarchical_by=["compound"])
    np.testing.assert_array_equal(default["below_corrected_p"], active)
    arbitrary = mean_average_precision_hierarchical(
        *args, hierarchical_by=["compound"], dependence="arbitrary"
    )
    np.testing.assert_allclose(default.loc[active, "stage1_p_value"], p_min)
    np.testing.assert_allclose(
        default.loc[active, "corrected_p_value"], p_min * 1000 / 80
    )
    assert not arbitrary["below_corrected_p"].any()
    assert arbitrary["stage1_corrected_p_value"].iloc[0] == pytest.approx(0.05613542)


class TestHierarchicalFDR:
    """Tests for hierarchical FDR correction in mean_average_precision."""

    @pytest.fixture
    def sample_ap_scores(self):
        """Create sample AP scores with compound×dose structure."""
        # 5 compounds, 3 doses each = 15 tests
        data = []
        np.random.seed(42)

        # Compound A: all doses significant (strong signal)
        for dose in [1, 5, 10]:
            data.append(
                {
                    "compound": "A",
                    "dose": dose,
                    "average_precision": 0.9 + np.random.uniform(-0.05, 0.05),
                    "normalized_average_precision": 0.85,
                    "n_pos_pairs": 10,
                    "n_total_pairs": 100,
                }
            )

        # Compound B: some doses significant
        for dose, ap in zip([1, 5, 10], [0.3, 0.7, 0.8]):
            data.append(
                {
                    "compound": "B",
                    "dose": dose,
                    "average_precision": ap,
                    "normalized_average_precision": ap - 0.1,
                    "n_pos_pairs": 10,
                    "n_total_pairs": 100,
                }
            )

        # Compound C: no signal (random)
        for dose in [1, 5, 10]:
            data.append(
                {
                    "compound": "C",
                    "dose": dose,
                    "average_precision": 0.15 + np.random.uniform(-0.05, 0.05),
                    "normalized_average_precision": 0.0,
                    "n_pos_pairs": 10,
                    "n_total_pairs": 100,
                }
            )

        # Compound D: weak signal
        for dose in [1, 5, 10]:
            data.append(
                {
                    "compound": "D",
                    "dose": dose,
                    "average_precision": 0.25 + np.random.uniform(-0.05, 0.05),
                    "normalized_average_precision": 0.1,
                    "n_pos_pairs": 10,
                    "n_total_pairs": 100,
                }
            )

        # Compound E: strong signal
        for dose in [1, 5, 10]:
            data.append(
                {
                    "compound": "E",
                    "dose": dose,
                    "average_precision": 0.95 + np.random.uniform(-0.02, 0.02),
                    "normalized_average_precision": 0.9,
                    "n_pos_pairs": 10,
                    "n_total_pairs": 100,
                }
            )

        return pd.DataFrame(data)

    @pytest.mark.parametrize(
        "sameby, hierarchical_by, match",
        [
            (["compound", "dose"], ["other_column"], "must be a subset of"),
            (["compound"], ["compound"], "must be a proper subset"),
        ],
    )
    def test_hierarchical_by_validation(
        self, sample_ap_scores, monkeypatch, sameby, hierarchical_by, match
    ):
        """hierarchical_by must be a proper subset of sameby, checked before p-values."""
        monkeypatch.setattr(
            map_module,
            "get_map_pvalue",
            lambda *args, **kwargs: pytest.fail("p-values computed before validation"),
        )
        with pytest.raises(ValueError, match=match):
            mean_average_precision_hierarchical(
                sample_ap_scores,
                sameby=sameby,
                hierarchical_by=hierarchical_by,
                null_size=100,
                threshold=0.05,
                seed=42,
                progress_bar=False,
            )

    @pytest.mark.parametrize(
        "threshold, stage1_significant, significant",
        [(0.01, False, False), (0.07, True, False), (0.10, True, True)],
    )
    def test_hierarchical_threshold_and_selection(
        self, monkeypatch, threshold, stage1_significant, significant
    ):
        """Check family and selective leaf correction against a two-family tree."""
        tests = pd.DataFrame(
            {
                "compound": ["A", "A", "A", "B", "C"],
                "dose": [1, 2, 3, 1, 1],
                "p_value": [0.01, 0.5, np.nan, 0.9, np.nan],
            }
        )
        monkeypatch.setattr(map_module, "get_map_pvalue", lambda **kw: tests)
        result = mean_average_precision_hierarchical(
            tests,
            sameby=["compound", "dose"],
            hierarchical_by=["compound"],
            null_size=1000,
            threshold=threshold,
            progress_bar=False,
            dependence="arbitrary",
        )

        # Two tested leaves in A and two tested families. The group p-value
        # is 2 * .01; BY scales by 2 * H(2). One family is selected, so the
        # first leaf's within-family BH value of .02 scales by 2 * H(4).
        first = result.iloc[0]
        assert first["stage1_p_value"] == pytest.approx(0.02)
        assert first["stage1_corrected_p_value"] == pytest.approx(0.06)
        assert first["stage1_significant"] == stage1_significant
        expected = 1 / 12 if stage1_significant else 1
        assert first["corrected_p_value"] == pytest.approx(expected)
        assert first["below_corrected_p"] == significant
        assert result.loc[3, "corrected_p_value"] == 1
        assert result.loc[[2, 4], "corrected_p_value"].isna().all()
        assert pd.isna(result.loc[4, "stage1_significant"])

    def test_hierarchical_nonsig_groups_get_pval_1(self, sample_ap_scores):
        """Groups that don't pass Stage 1 should have corrected_p_value = 1.0."""
        result = mean_average_precision_hierarchical(
            sample_ap_scores,
            sameby=["compound", "dose"],
            hierarchical_by=["compound"],
            null_size=1000,
            threshold=0.05,
            seed=42,
            progress_bar=False,
            null="copied",
        )

        # For non-significant groups, corrected p-value should be 1.0
        nonsig_mask = ~result["stage1_significant"]
        if nonsig_mask.any():
            assert (result.loc[nonsig_mask, "corrected_p_value"] == 1.0).all()

    @pytest.mark.parametrize("dependence", ["prds", "arbitrary"])
    def test_recompute_hierarchical_correction(self, dependence):
        """Recompute at a new threshold from raw p-values and keep row labels."""
        scores = pd.DataFrame(
            {
                "compound": ["A", "A", "B"],
                "dose": [1, 2, 1],
                "p_value": [0.01, 0.5, 0.9],
                "below_p": [True, False, False],
                "below_corrected_p": [False, False, False],
            },
            index=pd.Index([9, 3, 9], name="profile"),
        )
        grouping = (["compound"], ["compound", "dose"])
        first = apply_hierarchical_fdr_correction(
            scores, *grouping, threshold=0.03, dependence=dependence
        )
        redone = apply_hierarchical_fdr_correction(
            first, *grouping, threshold=0.1, dependence=dependence
        )
        expected = apply_hierarchical_fdr_correction(
            scores, *grouping, threshold=0.1, dependence=dependence
        )

        pd.testing.assert_index_equal(redone.index, scores.index)
        pd.testing.assert_frame_equal(redone, expected)
        assert redone["stage1_significant"].tolist() == [True, True, False]
        assert redone["below_corrected_p"].tolist() == [True, False, False]
        assert first["below_corrected_p"].tolist() == [False, False, False]

    @pytest.mark.parametrize(
        "threshold", [-0.01, 1.01, np.inf, np.nan, None, True, np.bool_(False)]
    )
    def test_hierarchical_rejects_invalid_threshold(self, threshold):
        """Reject a threshold outside the unit interval before correction."""
        scores = pd.DataFrame({"compound": ["A"], "dose": [1], "p_value": [0.01]})
        with pytest.raises(ValueError, match="threshold"):
            apply_hierarchical_fdr_correction(
                scores, ["compound"], ["compound", "dose"], threshold=threshold
            )

    @pytest.mark.parametrize("hierarchical", [False, True])
    def test_map_rejects_boolean_threshold_without_draws(
        self, monkeypatch, hierarchical
    ):
        """Apply the same threshold validation in scores-only mode."""
        scores = pd.DataFrame({"compound": ["A"], "dose": [1]})
        monkeypatch.setattr(
            map_module,
            "get_map_pvalue",
            lambda **kw: pytest.fail("scores computed before threshold validation"),
        )
        score = (
            mean_average_precision_hierarchical
            if hierarchical
            else mean_average_precision
        )
        kwargs = {"hierarchical_by": ["compound"]} if hierarchical else {}
        with pytest.raises(ValueError, match="threshold"):
            score(scores, ["compound", "dose"], 0, True, **kwargs)

    def test_hierarchical_rejects_invalid_dependence_without_draws(self, monkeypatch):
        """Validate the requested dependence model before computing scores."""
        scores = pd.DataFrame({"compound": ["A"], "dose": [1]})
        monkeypatch.setattr(
            map_module,
            "get_map_pvalue",
            lambda **kw: pytest.fail("scores computed before dependence validation"),
        )
        with pytest.raises(ValueError, match="dependence"):
            mean_average_precision_hierarchical(
                scores,
                ["compound", "dose"],
                0,
                0.05,
                hierarchical_by=["compound"],
                dependence="invalid",
            )

    @pytest.mark.parametrize("hierarchical", [False, True])
    @pytest.mark.parametrize(
        "invalidate",
        [
            lambda df: df.assign(average_precision=np.nan),
            lambda df: df.assign(n_pos_pairs=0),
            lambda df: df.iloc[:0],
        ],
        ids=["nan_ap", "no_positives", "no_rows"],
    )
    def test_no_valid_ap_scores(self, sample_ap_scores, invalidate, hierarchical):
        """No valid AP scores raise UnpairedException in both mAP entry points."""
        with pytest.raises(UnpairedException, match="valid AP scores"):
            run_map(invalidate(sample_ap_scores), hierarchical)

    @pytest.mark.parametrize("hierarchical", [False, True])
    @pytest.mark.parametrize(
        "column, value", [("average_precision", np.nan), ("n_pos_pairs", 0)]
    )
    def test_one_valid_ap_score(self, sample_ap_scores, column, value, hierarchical):
        """One valid AP score among invalid ones still gives its group's mAP."""
        ap_scores = sample_ap_scores.copy()
        ap_scores.loc[ap_scores.index[1:], column] = value
        result = run_map(ap_scores, hierarchical)

        assert len(result) == 1
        first_ap = ap_scores["average_precision"].iloc[0]
        assert result["mean_average_precision"].iloc[0] == first_ap
        assert result[["p_value", "corrected_p_value"]].notna().all(axis=None)

    def test_fdr_correction_no_tests(self):
        """FDR correction of zero p-values returns an empty table."""
        empty = pd.DataFrame(
            {
                "compound": pd.Series([], dtype=str),
                "dose": pd.Series([], dtype=int),
                "p_value": pd.Series([], dtype=float),
            }
        )
        standard = apply_fdr_correction(empty)
        hierarchical = apply_hierarchical_fdr_correction(
            empty, ["compound"], ["compound", "dose"]
        )
        for result in (standard, hierarchical):
            assert len(result) == 0
            assert "corrected_p_value" in result.columns
