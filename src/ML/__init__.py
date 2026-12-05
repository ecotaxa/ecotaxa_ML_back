import os

# TensorFlow 2.16+ defaults to Keras 3, while the models and code in this
# package rely on the Keras 2 API. tf-keras provides that API; this flag must
# be set before TensorFlow is imported.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
