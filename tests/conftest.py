#
# As per pytest doc, gather common fixtures in this specially-named file
#
import os

# Tests do not need a GPU. Forcing CPU also avoids failures when the installed
# CUDA/cuDNN runtime does not exactly match the one TensorFlow was built with.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# noinspection PyUnresolvedReferences
from config_fixture import *

# noinspection PyUnresolvedReferences
from db_fixture import *
