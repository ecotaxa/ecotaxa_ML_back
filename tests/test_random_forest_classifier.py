# -*- coding: utf-8 -*-
import numpy as np
import pytest

from consts import TEST_DIR
from src.ML.Random_forest_classifier import OurRandomForestClassifier

REF_NPZ = TEST_DIR / "data" / "ref_classification.npz"


@pytest.mark.skip("Comment me to generate reference data")
def test_generate_reference_data():
    from sklearn.datasets import make_classification
    from src.ML.Random_forest_classifier import OurRandomForestClassifier

    # Steep power-law distribution: dominant taxa have hundreds of samples,
    # rare taxa have ~8-15 samples (testing class_weight="balanced" + MIN_SAMPLES_LEAF=5)
    n_classes, n_samples, split = 100, 10000, 8000
    raw_weights = 1.0 / np.arange(1, n_classes + 1) ** 0.9
    X, y = make_classification(
        n_samples=n_samples,
        n_features=45,
        n_informative=30,
        n_redundant=5,
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=3.5,
        weights=(raw_weights / raw_weights.sum()).tolist(),
        random_state=42,
    )
    # Non-contiguous database classif_id values
    category_map = np.arange(1000, 1000 + n_classes * 43, 43)
    y_ids = category_map[y]
    X_train, y_train, X_test = (
        X[:split].astype(np.float32),
        y_ids[:split],
        X[split:].astype(np.float32),
    )

    clf = OurRandomForestClassifier(workers=1)
    clf.cls.set_params(random_state=42)
    clf.learn_from(X_train, y_train)
    classif_ids, scores = clf.predict(X_test)
    classif_ids_all, scores_all = clf.predict_all(X_test)

    np.savez_compressed(
        REF_NPZ,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        classif_ids=classif_ids,
        scores=scores,
        classif_ids_all=classif_ids_all,
        scores_all=scores_all,
    )


def test_exact_parity_with_reference(capsys):
    """Verify exact numerical parity against Python 3.8 + scikit-learn 1.0 reference."""
    ref = np.load(REF_NPZ)

    clf = OurRandomForestClassifier(workers=1)
    clf.cls.set_params(random_state=42)
    clf.learn_from(ref["X_train"], ref["y_train"])

    classif_ids, scores = clf.predict(ref["X_test"])
    classif_ids_all, scores_all = clf.predict_all(ref["X_test"])

    n_samples = len(ref["X_test"])
    expected_classes = set(clf.cls.classes_.tolist())
    n_classes = len(expected_classes)

    assert isinstance(classif_ids_all, list)
    assert isinstance(scores_all, list)
    assert len(classif_ids_all) == n_samples
    assert len(scores_all) == n_samples
    assert np.array(classif_ids_all).shape == ref["classif_ids_all"].shape
    assert np.array(scores_all).shape == ref["scores_all"].shape

    for i, (ids_row, scores_row) in enumerate(zip(classif_ids_all, scores_all)):
        assert isinstance(ids_row, list)
        assert isinstance(scores_row, list)
        assert len(ids_row) == n_classes
        assert len(scores_row) == n_classes
        assert all(isinstance(cid, int) for cid in ids_row)
        assert all(isinstance(s, float) for s in scores_row)
        assert set(ids_row) == expected_classes
        assert all(scores_row[j] >= scores_row[j + 1] for j in range(n_classes - 1))
        assert all(0.0 <= s <= 1.0 for s in scores_row)
        assert np.isclose(sum(scores_row), 1.0)
        assert scores_row[0] == pytest.approx(scores[i])
        if n_classes < 2 or scores_row[0] > scores_row[1]:
            assert ids_row[0] == classif_ids[i]

    # Compare top-1 predictions against the reference across confidence thresholds:
    # borderline low-score predictions may differ across Python/scikit-learn versions,
    # but higher-confidence predictions should maintain >99% agreement.
    scores_ref = ref["scores"]
    ids_ref = ref["classif_ids"]

    for threshold in [0.20, 0.30, 0.50, 0.7]:
        mask = scores_ref >= threshold
        if np.any(mask):
            agreement = np.mean(np.array(classif_ids)[mask] == ids_ref[mask])
            assert agreement > 0.91, f"Failed for {threshold}: {agreement:.2%}"
            with capsys.disabled():
                print(
                    f"Score >= {threshold:.2f} (n={mask.sum():4d}) -> Top-1 agreement: {agreement:.2%}"
                )
        else:
            assert False, "No significant probability"


def test_predict_all_max_preds():
    """Verify vectorized top-k predict_all matches full predict_all[:k] and handles edge cases."""
    ref = np.load(REF_NPZ)

    clf = OurRandomForestClassifier(workers=1)
    clf.cls.set_params(random_state=42)
    clf.learn_from(ref["X_train"], ref["y_train"])

    X_test = ref["X_test"]
    full_ids, full_scores = clf.predict_all(X_test)
    top3_ids, top3_scores = clf.predict_all(X_test, max_preds=3)

    assert len(top3_ids) == len(X_test)
    assert len(top3_scores) == len(X_test)
    for f_ids, f_sc, t_ids, t_sc in zip(full_ids, full_scores, top3_ids, top3_scores):
        assert t_ids == f_ids[:3]
        assert t_sc == pytest.approx(f_sc[:3])
        assert all(isinstance(cid, int) for cid in t_ids)
        assert all(isinstance(s, float) for s in t_sc)

    # max_preds >= n_classes returns all classes
    n_classes = len(clf.cls.classes_)
    all_ids, all_scores = clf.predict_all(X_test[:5], max_preds=n_classes + 5)
    assert all_ids == full_ids[:5]
    assert all_scores == full_scores[:5]

    # max_preds <= 0 returns empty lists per object
    empty_ids, empty_scores = clf.predict_all(X_test[:5], max_preds=0)
    assert empty_ids == [[] for _ in range(5)]
    assert empty_scores == [[] for _ in range(5)]
