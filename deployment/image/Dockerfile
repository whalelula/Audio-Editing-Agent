ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl bzip2 xz-utils git build-essential pkg-config python3 \
    openssh-server openssh-client rsync sudo tmux iproute2 procps net-tools \
    ffmpeg libsndfile1 libgl1 libglib2.0-0 libgomp1 libaio1 libnuma1 \
    libibverbs1 ibverbs-providers librdmacm1 rdma-core \
    && mkdir -p /run/sshd && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*key*
ARG MICROMAMBA_VERSION
RUN curl --fail --location --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION} \
    | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/micromamba PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    MODEL_ROOT=/models/editing-agent EDITING_AGENT_RUNTIME=/runtime/editing-agent \
    HF_HOME=/runtime/editing-agent/cache/huggingface XDG_CACHE_HOME=/runtime/editing-agent/cache \
    EDITING_AGENT_OUTPUT=/runtime/editing-agent/output \
    TORCH_CUDA_ARCH_LIST=8.0 CUDA_HOME=/usr/local/cuda
COPY . /opt/editing-agent/image/
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component main
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component tools
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component auk
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component sam
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component stable_audio
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component ace_step
RUN python3 /opt/editing-agent/image/install_environments.py --config /opt/editing-agent/image/build-config.json --component qwen3_omni
ENV PATH=/opt/envs/speech-editing-agent/bin:/opt/envs/speech-editing-agent-tools/bin:${PATH}
RUN python3 /opt/editing-agent/image/verify_environment.py --config /opt/editing-agent/image/build-config.json \
    && dpkg-query -W > /opt/editing-agent/validation/system-packages.tsv \
    && mkdir -p /runtime/editing-agent/cache /runtime/editing-agent/output /models/editing-agent
WORKDIR /runtime/editing-agent
ENTRYPOINT []
CMD ["/bin/bash"]
