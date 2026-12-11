import argparse
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf


def convert_pca_pkl_to_npz(pkl_path: Path, npz_path: Path) -> object:
    """Extrait les matrices d'un sklearn.decomposition.PCA depuis dim_reducer.pickle vers .npz."""
    with pkl_path.open("rb") as f:
        pca = pickle.load(f)

    payload = {
        "components": pca.components_.astype(np.float32),
        "mean": pca.mean_.astype(np.float32),
        "whiten": np.array(bool(getattr(pca, "whiten", False)), dtype=bool),
    }
    if payload["whiten"]:
        payload["explained_variance"] = pca.explained_variance_.astype(np.float32)

    np.savez(npz_path, **payload)
    print(f"[OK] PCA exportée : {pkl_path.name} -> {npz_path.name} (shape={pca.components_.shape})")
    return pca


def apply_numpy_pca(npz_path: Path, features: np.ndarray) -> np.ndarray:
    """Applique la projection PCA depuis dim_reducer.npz sans dépendance scikit-learn."""
    with np.load(npz_path) as data:
        out = (features - data["mean"]) @ data["components"].T
        if bool(data["whiten"]):
            out /= np.sqrt(data["explained_variance"])
    return out


def convert_saved_model_to_onnx(saved_model_dir: Path, onnx_path: Path, opset: int = 17) -> None:
    """Convertit feature_extractor/ (SavedModel) en feature_extractor.onnx."""
    cmd = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--saved-model",
        str(saved_model_dir),
        "--output",
        str(onnx_path),
        "--opset",
        str(opset),
    ]
    subprocess.run(cmd, check=True)
    print(f"[OK] ONNX généré : {saved_model_dir.name}/ -> {onnx_path.name}")


def verify_parity(
    saved_model_dir: Path,
    onnx_path: Path,
    pca_sklearn: object,
    pca_npz_path: Path,
    batch_size: int = 16,
    atol: float = 1e-4,
) -> None:
    """Vérifie la parité numérique bout-en-bout (CNN + PCA) entre TF+sklearn et ONNX+NumPy."""
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    output_name = session.get_outputs()[0].name

    input_shape = [
        batch_size if (dim is None or isinstance(dim, str)) else int(dim)
        for dim in input_meta.shape
    ]
    print(f"[INFO] Entrée détectée : name={input_meta.name!r}, shape={input_shape}, dtype={input_meta.type}")

    rng = np.random.default_rng(42)
    dummy_images = rng.uniform(0.0, 1.0, size=input_shape).astype(np.float32)

    # 1. Pipeline historique : TensorFlow SavedModel + sklearn PCA
    tf_loaded = tf.saved_model.load(str(saved_model_dir))
    infer = tf_loaded.signatures["serving_default"]
    tf_raw_out = infer(tf.constant(dummy_images))
    tf_cnn_features = (
        tf_raw_out[output_name].numpy()
        if output_name in tf_raw_out
        else next(iter(tf_raw_out.values())).numpy()
    )
    ref_final = apply_numpy_pca(pca_npz_path, tf_cnn_features)

    # 2. Nouveau pipeline : ONNX Runtime + NumPy PCA
    (onnx_cnn_features,) = session.run([output_name], {input_meta.name: dummy_images})
    new_final = apply_numpy_pca(pca_npz_path, onnx_cnn_features)

    # 3. Mesures d'écart
    cnn_max_diff = float(np.max(np.abs(tf_cnn_features - onnx_cnn_features)))
    final_max_diff = float(np.max(np.abs(ref_final - new_final)))
    cosine_sim = float(
        np.mean(
            np.sum(ref_final * new_final, axis=1)
            / (np.linalg.norm(ref_final, axis=1) * np.linalg.norm(new_final, axis=1) + 1e-12)
        )
    )

    print(f"[PARITÉ CNN]    max |TF - ONNX| = {cnn_max_diff:.3e}")
    print(f"[PARITÉ FINALE] max |Ancien - Nouveau| = {final_max_diff:.3e}")
    print(f"[PARITÉ FINALE] Similarité cosinus = {cosine_sim:.8f}")

    assert np.allclose(ref_final, new_final, rtol=1e-4, atol=atol), (
        f"Écart trop élevé ({final_max_diff:.3e} > {atol}) !"
    )
    print(f"[SUCCÈS] {saved_model_dir.parent.name} migré et validé !")


def migrate_model_dir(model_dir: Path, opset: int = 17) -> None:
    saved_model_dir = model_dir / "feature_extractor"
    pca_pkl_path = model_dir / "dim_reducer.pickle"
    crop_path = model_dir / "crop.txt"

    if not saved_model_dir.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {saved_model_dir}")
    if not pca_pkl_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {pca_pkl_path}")
    if crop_path.is_file():
        print(f"[INFO] crop.txt conservé tel quel (valeur={crop_path.read_text().strip()!r})")

    onnx_path = model_dir / "feature_extractor.onnx"
    npz_path = model_dir / "dim_reducer.npz"

    pca_sklearn = convert_pca_pkl_to_npz(pca_pkl_path, npz_path)
    convert_saved_model_to_onnx(saved_model_dir, onnx_path, opset=opset)
    verify_parity(saved_model_dir, onnx_path, pca_sklearn, npz_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Migration d'un dossier modèle EcoTaxa (SavedModel + PCA)")
    parser.add_argument("model_dirs", nargs="+", type=Path, help="Chemin(s) vers les dossiers modèles (ex: ./io_ifcb)")
    parser.add_argument("--opset", type=int, default=17, help="Version opset ONNX (défaut: 17)")
    args = parser.parse_args()

    for model_dir in args.model_dirs:
        print(f"\n=== Traitement de {model_dir} ===")
        migrate_model_dir(model_dir.resolve(), opset=args.opset)


if __name__ == "__main__":
    main()
