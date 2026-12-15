#!/usr/bin/env bash
set -euo pipefail
MF_DIR=/opt/herd/patch/mf
SITE=$(python3 -c "import site;print(site.getsitepackages()[0])")
cp -a "$MF_DIR/memfabric_hybrid/." "$SITE/memfabric_hybrid/"
cp -a "$MF_DIR/memcache_hybrid/." "$SITE/memcache_hybrid/"
echo "[dependency] mf_pool applied; vllm_ascend uses the mounted a5_glm53 repository"
exec bash /opt/herd/bundle/prefiller-0/serve.sh
