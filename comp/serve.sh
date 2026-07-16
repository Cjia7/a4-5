#!/usr/bin/env bash
# 与 codegen_cgh 相同：远程起服务 + 本机 SSH 隧道访问。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 8080=codegen_cgh，8081=sft_cgh2，comp 默认 8082
export PORT="${PORT:-8082}"

cd "${PROJECT_ROOT}"

cat <<EOF
Starting comp Dashboard on port ${PORT}

远程已启动。在本机 PowerShell 开隧道（可与 codegen 同时用）：
  ssh -N -L 8083:localhost:${PORT} root@ubuntu-root

浏览器打开：
  http://localhost:8083/comp/

（对照 codegen：本地 8082→远程 8080；comp：本地 8083→远程 ${PORT}）
EOF

exec python3 -m http.server "${PORT}" --bind 0.0.0.0
