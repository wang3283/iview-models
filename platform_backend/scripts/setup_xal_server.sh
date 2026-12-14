#!/usr/bin/env bash
# 2026-05-27 - 创建 - 安装/更新 X-AnyLabeling-Server 与 EMview 电镜模型配置（M90）
# 用法: bash scripts/setup_xal_server.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMPLATE_DIR="${ROOT_DIR}/scripts/xanylabeling_server"
ENV_NAME="${EMVIEW_ENV:-EMview}"
MAMBA_BIN="${HOME}/micromamba/micromamba"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${HOME}/micromamba}"

XAL_ROOT="${XAL_SERVER_ROOT:-/opt/X-AnyLabeling-Server}"
XAL_REPO="${XAL_SERVER_REPO:-https://github.com/CVHub520/X-AnyLabeling-Server.git}"
XAL_BRANCH="${XAL_SERVER_BRANCH:-main}"
WEIGHTS="${ROOT_DIR}/back_emview/static/ai_models/yolo/plant_organelle_seg/best.pt"
API_KEY_FILE="${XAL_ROOT}/.emview_api_key"
ENV_FILE="${XAL_ROOT}/.emview_env"

micromamba_shell() {
  set +u
  eval "$("${MAMBA_BIN}" shell hook -s bash)"
  set -u
  micromamba activate "${ENV_NAME}"
}

echo "[setup_xal] EMview 根目录: ${ROOT_DIR}"
echo "[setup_xal] XAL-Server 目录: ${XAL_ROOT}"

if [[ ! -f "${WEIGHTS}" ]]; then
  echo "[setup_xal] 权重不存在: ${WEIGHTS}" >&2
  echo "[setup_xal] 请先执行: bash scripts/install_plant_yolo_model.sh" >&2
  exit 1
fi

if [[ -d "${XAL_ROOT}" && ! -d "${XAL_ROOT}/.git" ]]; then
  echo "[setup_xal] 清理非 git 目录: ${XAL_ROOT}"
  rm -rf "${XAL_ROOT}"
fi

if [[ ! -d "${XAL_ROOT}/.git" ]]; then
  echo "[setup_xal] clone ${XAL_REPO} -> ${XAL_ROOT}"
  git clone --depth 1 --branch "${XAL_BRANCH}" "${XAL_REPO}" "${XAL_ROOT}"
else
  echo "[setup_xal] 已存在仓库，拉取更新..."
  git -C "${XAL_ROOT}" fetch --depth 1 origin "${XAL_BRANCH}" || true
  git -C "${XAL_ROOT}" checkout "${XAL_BRANCH}" 2>/dev/null || true
  git -C "${XAL_ROOT}" pull --ff-only origin "${XAL_BRANCH}" 2>/dev/null || true
fi

mkdir -p "${XAL_ROOT}/logs" "${XAL_ROOT}/configs/auto_labeling"

echo "[setup_xal] 安装 Python 依赖 (x-anylabeling-server[ultralytics])..."
micromamba_shell
pip install -U "pip>=24.0" >/dev/null
pip install -e "${XAL_ROOT}[ultralytics]" >/dev/null

echo "[setup_xal] 同步 EMview 配置模板..."
cp -f "${TEMPLATE_DIR}/configs/server.yaml" "${XAL_ROOT}/configs/server.yaml"
cp -f "${TEMPLATE_DIR}/configs/models.yaml" "${XAL_ROOT}/configs/models.yaml"
cp -f "${TEMPLATE_DIR}/configs/auto_labeling/plant_organelle_seg.yaml" \
  "${XAL_ROOT}/configs/auto_labeling/plant_organelle_seg.yaml"

# 写入权重绝对路径
if [[ "$(uname)" == "Darwin" ]]; then
  sed -i '' "s|__PLANT_ORGANELLE_WEIGHTS__|${WEIGHTS}|g" \
    "${XAL_ROOT}/configs/auto_labeling/plant_organelle_seg.yaml"
else
  sed -i "s|__PLANT_ORGANELLE_WEIGHTS__|${WEIGHTS}|g" \
    "${XAL_ROOT}/configs/auto_labeling/plant_organelle_seg.yaml"
fi

echo "[setup_xal] 安装 EMview 模型注册补丁..."
cp -f "${TEMPLATE_DIR}/patches/emview_plant_organelle.py" \
  "${XAL_ROOT}/app/models/emview_plant_organelle.py"

# SAM2 配置模板（默认不启用；按需: bash scripts/setup_xal_sam2.sh，SAM2_VARIANTS 控制尺度）
for _sam2_yaml in sam2_hiera_tiny.yaml sam2_hiera_small.yaml sam2_hiera_base_plus.yaml sam2_hiera_large.yaml; do
  if [[ -f "${TEMPLATE_DIR}/configs/auto_labeling/${_sam2_yaml}" ]]; then
    cp -f "${TEMPLATE_DIR}/configs/auto_labeling/${_sam2_yaml}" \
      "${XAL_ROOT}/configs/auto_labeling/${_sam2_yaml}" 2>/dev/null || true
  fi
done
if [[ -f "${TEMPLATE_DIR}/patches/emview_sam2_variants.py" ]]; then
  cp -f "${TEMPLATE_DIR}/patches/emview_sam2_variants.py" \
    "${XAL_ROOT}/app/models/emview_sam2_variants.py" 2>/dev/null || true
fi
if [[ -f "${TEMPLATE_DIR}/patches/emview_sam2_hiera_tiny.py" ]]; then
  cp -f "${TEMPLATE_DIR}/patches/emview_sam2_hiera_tiny.py" \
    "${XAL_ROOT}/app/models/emview_sam2_hiera_tiny.py" 2>/dev/null || true
fi

# Phase 5 可选模型模板（默认不写入 enabled_models）
for _yaml in yolo11n_seg.yaml qwen3vl_grounding_transformers.yaml segment_anything_3.yaml \
  micro_sam_vit_b_em_organelles.yaml micro_sam_vit_t_em_organelles.yaml micro_sam_vit_b_lm.yaml; do
  if [[ -f "${TEMPLATE_DIR}/configs/auto_labeling/${_yaml}" ]]; then
    cp -f "${TEMPLATE_DIR}/configs/auto_labeling/${_yaml}" \
      "${XAL_ROOT}/configs/auto_labeling/${_yaml}" 2>/dev/null || true
  fi
done
if [[ -f "${TEMPLATE_DIR}/patches/emview_micro_sam.py" ]]; then
  cp -f "${TEMPLATE_DIR}/patches/emview_micro_sam.py" \
    "${XAL_ROOT}/app/models/emview_micro_sam.py" 2>/dev/null || true
fi

if [[ ! -f "${API_KEY_FILE}" ]]; then
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 24 > "${API_KEY_FILE}"
  else
    date +%s | shasum | awk '{print $1}' > "${API_KEY_FILE}"
  fi
  chmod 600 "${API_KEY_FILE}"
  echo "[setup_xal] 已生成 API Key -> ${API_KEY_FILE}"
else
  echo "[setup_xal] 复用已有 API Key: ${API_KEY_FILE}"
fi

XAL_API_KEY="$(tr -d ' \n\r' < "${API_KEY_FILE}")"
cat > "${ENV_FILE}" <<EOF
# 2026-05-27 - EMview XAL-Server 环境（由 setup_xal_server.sh 生成）
export XANYLABELING_API_KEY="${XAL_API_KEY}"
export XAL_GPU_DEVICES="${XAL_GPU_DEVICES:-0,1,2,3}"
export XAL_GPU_PREFER="${XAL_GPU_PREFER:-2}"
export XAL_GPU_TIER="${XAL_GPU_TIER:-A}"
EOF
chmod 600 "${ENV_FILE}"

echo ""
echo "[setup_xal] 完成。下一步:"
echo "  bash ${ROOT_DIR}/scripts/restart_xal_server.sh start"
echo ""
echo "[setup_xal] API Key（请同步到 back_emview/config.py XANYLABELING_SERVER_API_KEY）:"
echo "  ${XAL_API_KEY}"
echo ""
echo "[setup_xal] 桌面 X-AnyLabeling Remote-Server 配置:"
echo "  URL: http://YOUR-PLATFORM-HOST:8008"
echo "  Token: ${XAL_API_KEY}"
echo "  模型: plant_organelle_seg"
echo ""
echo "[setup_xal] 可选 SAM2 交互分割（Tier B）:"
echo "  bash ${ROOT_DIR}/scripts/setup_xal_sam2.sh"
echo "[setup_xal] 可选 Phase 5 模型扩展:"
echo "  P1 yolo11n_seg:    bash ${ROOT_DIR}/scripts/setup_xal_yolo11n_seg.sh"
echo "  P3 SAM3（文本/开放词汇，首选）: bash ${ROOT_DIR}/scripts/setup_xal_sam3.sh"
echo "  P2 Qwen3-VL Grounding（可选/暂缓，SAM3 已覆盖）: bash ${ROOT_DIR}/scripts/setup_xal_text_grounding.sh"
echo "[setup_xal] 可选 μSAM 显微分割（TEM/SEM/LM，Tier B）:"
echo "  bash ${ROOT_DIR}/scripts/setup_xal_micro_sam.sh"
