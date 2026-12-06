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
      postgresql-client libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Get project description from host
COPY pyproject.toml README.md ./

# Create venv, mandatory as we switched away from the python bundled with the OS
RUN python3.14 -m venv /venv
# Install wheel & upgrade pip which is pip-9.0.1 thus knows only manylinux1 repository
RUN PATH=/venv/bin pip3 install --upgrade pip wheel setuptools
COPY src ./src
RUN PATH=/venv/bin:$PATH pip3 install --no-cache-dir .

# Strip a bit...
RUN find /venv -name "*.pyc" -delete && \
rm -rf /venv/share/* && \
find /venv -name tests -type d -exec rm -rf {} + && \
find /venv/lib/python3.14/site-packages -name "*.exe" -delete

# Get source
WORKDIR /app/
COPY src ./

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

# Copy distutils from builder, hidden dep of TF
COPY --from=builder --chown=root:root /usr/lib/python3.14/distutils /usr/lib/python3.14/distutils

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
ENV LD_LIBRARY_PATH="/venv/lib/python3.14/site-packages/nvidia/cudnn/lib:/venv/lib/python3.14/site-packages/nvidia/cublas/lib:/venv/lib/python3.14/site-packages/nvidia/cuda_runtime/lib:/venv/lib/python3.14/site-packages/nvidia/cufft/lib:/venv/lib/python3.14/site-packages/nvidia/curand/lib:/venv/lib/python3.14/site-packages/nvidia/cusolver/lib:/venv/lib/python3.14/site-packages/nvidia/cusparse/lib:/venv/lib/python3.14/site-packages/nvidia/nccl/lib:/venv/lib/python3.14/site-packages/nvidia/nvjitlink/lib:/venv/lib/python3.14/site-packages/nvidia/cuda_nvrtc/lib"

# Stick to legacy Keras
ENV TF_USE_LEGACY_KERAS=1

# NO WEB
# EXPOSE 8000
# The number of gunicorn workers
#ENV WEB_CONCURRENCY=8
# Of course the path below is seen from the container. Check your mounts.
# Needed directory content:
# ./appli
# ./appli/config.cfg
# ./temptask
# ./vault
WORKDIR /app/
ENV APP_CONFIG='/config.ini'
CMD ["./start.sh"]
#CMD["sleep 600"]
