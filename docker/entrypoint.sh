#!/bin/bash
# Start sshd when the host provides a public key (RunPod sets PUBLIC_KEY), expose the image environment to ssh sessions, then run the command.
if [ -n "$PUBLIC_KEY" ]; then
  mkdir -p ~/.ssh /run/sshd; echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys; chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys
  printenv | grep -E '^(PATH|CTCLIP_REPO|MAISI_REPO|HF_TOKEN|HF_HOME|TORCH_HOME|LD_LIBRARY_PATH|NVIDIA_|CUDA_)' >> /etc/environment
  /usr/sbin/sshd
fi
exec "$@"
