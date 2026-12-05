# -*- coding: utf-8 -*-
import numpy as np
import pytest

from consts import TEST_DIR
from src.ML.Random_forest_classifier import OurRandomForestClassifier

REF_NPZ = TEST_DIR / "data" / "ref_classification.npz"


@pytest.mark.skip("Comment me to generate reference data")
def test_generate_reference_data():
    import numpy as np
    from sklearn.datasets import make_classification
    from src.ML.Random_forest_classifier import OurRandomForestClassifier

    # Steep power-law distribution: dominant taxa have hundreds of samples,
    # rare taxa have ~8-15 samples (testing class_weight="balanced" + MIN_SAMPLES_LEAF=5)
    n_classes, n_samples, split = 100, 10000, 8000
    raw_weights = 1.0 / np.arange(1, n_classes + 1) ** 0.9
    X, y = make_classification(
        n_samples=n_samples,
        n_features=60,
        n_informative=40,
        n_redundant=15,
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=1.5,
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


def test_exact_parity_with_reference():
    """Verify exact numerical parity against Python 3.8 + scikit-learn 1.0 reference."""
    ref = np.load(REF_NPZ)

    clf = OurRandomForestClassifier(workers=1)
    clf.cls.set_params(random_state=42)
    clf.learn_from(ref["X_train"], ref["y_train"])

    classif_ids, scores = clf.predict(ref["X_test"])
    classif_ids_all, scores_all = clf.predict_all(ref["X_test"])

    assert np.mean(np.array(classif_ids) == ref["classif_ids"]) > 0.999
    assert np.allclose(scores, ref["scores"], atol=1e-12)
    assert np.allclose(scores_all, ref["scores_all"], atol=1e-12)
