#!/bin/bash
# MetaService 独立容器：应用 mf_pool 后前台运行 MetaService（15000/16000/18000）
set -euo pipefail
export MMC_META_CONFIG_PATH=/opt/herd/bundle/config/mmc-meta.conf
MF_DIR=/opt/herd/patch/mf
SITE=$(python3 -c "import site;print(site.getsitepackages()[0])")
cp -a "$MF_DIR/memfabric_hybrid/." "$SITE/memfabric_hybrid/"
cp -a "$MF_DIR/memcache_hybrid/." "$SITE/memcache_hybrid/"
mkdir -p /var/log/herd
echo "[meta] mf_pool applied; launching MetaService on 15000/16000/18000"
exec python3 -c "from memcache_hybrid import MetaService; MetaService.main()"
