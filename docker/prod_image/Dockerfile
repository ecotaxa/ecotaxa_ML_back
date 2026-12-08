FROM ubuntu:24.04 AS builder

#
# @see https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html#install-guide
#
MAINTAINER grololo06 <grololo06@users.noreply.github.com>

RUN apt-get update && \
    apt-get install -y --no-install-recommends software-properties-common ca-certificates gnupg && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      python3.14 python3.14-dev python3.14-venv \
      binutils && \
    rm -rf /var/lib/apt/lists/*

# Get project description from host
COPY pyproject.toml README.md ./

# Create venv, mandatory as we switched away from the python bundled with the OS
RUN python3.14 -m venv /venv
# Install wheel & upgrade pip which is pip-9.0.1 thus knows only manylinux1 repository
RUN /venv/bin/pip install --no-cache-dir --no-compile --upgrade pip wheel setuptools
COPY src ./src
RUN /venv/bin/pip install --no-cache-dir --no-compile .

# Prune BEFORE the final COPY. Deletions in the target stage would only add
# whiteout layers and would not reduce the image size.
RUN set -eux; \
    # Strip native libraries (TF wheels ship large symbol tables).
    find /venv -type f \( -name '*.so' -o -name '*.so.*' \) \
        -exec strip --strip-unneeded {} + 2>/dev/null || true; \
    # C++ headers shipped by TensorFlow, not needed at runtime.
    rm -rf /venv/lib/python3.14/site-packages/tensorflow/include; \
    # CUDA components not used by this single-GPU application.
    # Keep nvidia/nccl only if you add multi-GPU / MirroredStrategy support.
    rm -rf /venv/lib/python3.14/site-packages/nvidia/nvshmem; \
    rm -rf /venv/lib/python3.14/site-packages/nvidia/nccl; \
    rm -rf /venv/lib/python3.14/site-packages/nvidia/cuda_cupti; \
    rm -rf /venv/lib/python3.14/site-packages/nvidia/cuda_cccl; \
    # Declared TensorFlow dependency, unused at runtime here.
    rm -rf /venv/lib/python3.14/site-packages/clang; \
    # No need to ship pip/wheel in the runtime venv.
    rm -rf /venv/lib/python3.14/site-packages/pip \
           /venv/lib/python3.14/site-packages/pip-*.dist-info \
           /venv/lib/python3.14/site-packages/wheel \
           /venv/lib/python3.14/site-packages/wheel-*.dist-info; \
    # Strip a bit more...
    find /venv -name '*.pyc' -delete; \
    find /venv -type d -name __pycache__ -prune -exec rm -rf {} +; \
    rm -rf /venv/share/*; \
    find /venv -type d -name tests -prune -exec rm -rf {} +; \
    find /venv -type f -name '*.exe' -delete

# Get source
WORKDIR /app/
COPY src ./
RUN rm -rf /app/.mypy_cache /app/ecotaxa_ML_back.egg-info && \
    find /app -type d -name __pycache__ -prune -exec rm -rf {} + && \
    find /app -type f -name '*.pyc' -delete

# Get starting script
COPY docker/prod_image/start.sh /app


##### Switch to target #####
FROM ubuntu:24.04 AS target

# Minimum install
RUN apt-get update && \
    apt-get install -y --no-install-recommends software-properties-common ca-certificates gnupg && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends python3.14 libpq5 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /var/log/*

# Copy the venv from builder
RUN mkdir -p /venv
COPY --from=builder --chown=root:root /venv /venv

# Copy the app from builder
RUN mkdir -p /app
COPY --from=builder --chown=root:root /app /app

# For /app/ecotaxa_back_0.log and **/__pycache__, allow non-root user to create inside dirs
# and fix startup script rights
RUN find /venv /app -type d -exec chmod a+w {} \; && \
chmod +x /app/start.sh

# Create an empty config file which can be mounted
RUN touch /config.ini

# Add venv to path
ENV PATH="/venv/bin:$PATH"
# And nvidia libs to LD path
ENV LD_LIBRARY_PATH="/venv/lib/python3.14/site-packages/nvidia/cudnn/lib:/venv/lib/python3.14/site-packages/nvidia/cublas/lib:/venv/lib/python3.14/site-packages/nvidia/cuda_runtime/lib:/venv/lib/python3.14/site-packages/nvidia/cufft/lib:/venv/lib/python3.14/site-packages/nvidia/curand/lib:/venv/lib/python3.14/site-packages/nvidia/cusolver/lib:/venv/lib/python3.14/site-packages/nvidia/cusparse/lib:/venv/lib/python3.14/site-packages/nvidia/nvjitlink/lib:/venv/lib/python3.14/site-packages/nvidia/cuda_nvrtc/lib"

# Stick to legacy Keras
ENV TF_USE_LEGACY_KERAS=1

# Of course the path below is seen from the container. Check your mounts.
# Needed directory content:
# ./app
# ./app/config.cfg
# ./temptask
# ./vault
WORKDIR /app/
ENV APP_CONFIG='/config.ini'
CMD ["./start.sh"]
#CMD["sleep 600"]
