#!/usr/bin/env bash
# ==============================================================================
# download-minicpm5-15b.sh - Download MiniCPM5-15B-A2.5B GGUF models
# Model:  https://huggingface.co/maternion/MiniCPM5-15B-A2.5B-GGUF
# Base:   https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B
# Draft:  https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models/MiniCPM5-15B-A2.5B-GGUF"
REPO="maternion/MiniCPM5-15B-A2.5B-GGUF"
DSPARK_REPO="openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF"
mkdir -p "${MODELS_DIR}"

show_help() {
    cat << EOF
Usage: $(basename "$0") [choice]

Download MiniCPM5-15B-A2.5B-GGUF files (15B MoE, 2.5B active, 512k native ctx).

Choices:
  1 | q4_k_m         MiniCPM5-15B-A2.5B-Q4_K_M.gguf (9.12 GB / 8.49 GiB) [RECOMMENDED: 512k w/ q4_0 KV or 256k w/ q8_0 KV]
  2 | q5_k_m         MiniCPM5-15B-A2.5B-Q5_K_M.gguf (10.68 GB / 9.95 GiB) [Higher precision (no-imatrix MoE); 384k w/ q4_0 KV]
  3 | q6_k           MiniCPM5-15B-A2.5B-Q6_K.gguf   (12.34 GB / 11.49 GiB) [Near-lossless; 256k w/ q4_0 KV or 128k w/ q8_0 KV]
  4 | q3_k_m         MiniCPM5-15B-A2.5B-Q3_K_M.gguf (7.23 GB / 6.73 GiB)  [Max VRAM headroom; fits 512k w/ q8_0 KV]
  5 | q8_0           MiniCPM5-15B-A2.5B-Q8_0.gguf   (15.97 GB / 14.87 GiB) [Requires partial CPU MoE offload via --n-cpu-moe]
  6 | bf16           MiniCPM5-15B-A2.5B-BF16.gguf   (30.03 GB / 27.97 GiB) [Requires heavy CPU MoE offload via --n-cpu-moe]
  7 | dspark | draft MiniCPM5-15B-A2.5B-DSpark.gguf (0.86 GB / 0.80 GiB)  [Optional DSpark speculative draft model]
  8 | stack-q4       Q4_K_M + DSpark (~9.98 GB / ~9.29 GiB)
  9 | stack-q5       Q5_K_M + DSpark (~11.54 GB / ~10.75 GiB)
  -h | --help        Show this help message
EOF
    exit 0
}

CHOICE="${1:-}"
if [[ "${CHOICE}" == "-h" || "${CHOICE}" == "--help" ]]; then
    show_help
fi

echo -e "${BOLD}${CYAN}================================================================${NC}"
echo -e "${BOLD}${CYAN}  MiniCPM5-15B-A2.5B GGUF Downloader (15B MoE / 512k Context)   ${NC}"
echo -e "${BOLD}${CYAN}================================================================${NC}"

if [[ -z "${CHOICE}" ]]; then
    echo -e "\nSelect MiniCPM5-15B-A2.5B variant to download (RX 9060 XT 16 GB):"
    echo -e "  ${GREEN}[1] MiniCPM5-15B-A2.5B-Q4_K_M.gguf (9.12 GB / 8.49 GiB)${NC} - ${BOLD}RECOMMENDED (512k w/ q4_0 KV or 256k w/ q8_0 KV)${NC}"
    echo -e "  ${GREEN}[2] MiniCPM5-15B-A2.5B-Q5_K_M.gguf (10.68 GB / 9.95 GiB)${NC} - Higher precision (no-imatrix MoE; 384k w/ q4_0 KV or 512k tight)"
    echo -e "  ${GREEN}[3] MiniCPM5-15B-A2.5B-Q6_K.gguf   (12.34 GB / 11.49 GiB)${NC} - Near-lossless (256k w/ q4_0 KV or 128k w/ q8_0 KV)"
    echo -e "  ${GREEN}[4] MiniCPM5-15B-A2.5B-Q3_K_M.gguf (7.23 GB / 6.73 GiB)${NC} - Max VRAM headroom (fits 512k even w/ q8_0 KV)"
    echo -e "  ${YELLOW}[5] MiniCPM5-15B-A2.5B-Q8_0.gguf   (15.97 GB / 14.87 GiB)${NC} - Partial CPU MoE offload (--n-cpu-moe 8)"
    echo -e "  ${YELLOW}[6] MiniCPM5-15B-A2.5B-BF16.gguf   (30.03 GB / 27.97 GiB)${NC} - Heavy CPU MoE offload (--n-cpu-moe 18)"
    echo -e "  ${CYAN}[7] MiniCPM5-15B-A2.5B-DSpark.gguf (0.86 GB / 0.80 GiB)${NC} - Optional DSpark speculative draft model"
    echo -e "  ${GREEN}[8] Complete Stack: Q4_K_M + DSpark (~9.98 GB / ~9.29 GiB)${NC} - Q4_K_M + speculative decoding"
    echo -e "  ${GREEN}[9] Complete Stack: Q5_K_M + DSpark (~11.54 GB / ~10.75 GiB)${NC} - Q5_K_M + speculative decoding"

    read -rp "Enter choice [1-9] (default 1): " USER_INPUT
    CHOICE="${USER_INPUT:-1}"
fi

download_hf_file() {
    local repo="$1"
    local filename="$2"
    local target_path="${MODELS_DIR}/${filename}"
    local part_path="${target_path}.part"
    local download_url="https://huggingface.co/${repo}/resolve/main/${filename}"

    if [[ -f "${target_path}" ]]; then
        echo -e "${YELLOW}[SKIP] File already exists:${NC} ${target_path}"
        return 0
    fi

    echo -e "\n${BOLD}Downloading:${NC} ${filename}"
    echo -e "${BOLD}Repository:${NC}  ${repo}"
    echo -e "${BOLD}Destination:${NC} ${target_path}"
    curl -fL -C - "${download_url}" -o "${part_path}" --progress-bar
    mv "${part_path}" "${target_path}"
    echo -e "${GREEN}[OK] Downloaded: ${filename}${NC}"
}

case "${CHOICE}" in
    1|q4_k_m|Q4_K_M|q4)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
        ;;
    2|q5_k_m|Q5_K_M|q5)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q5_K_M.gguf"
        ;;
    3|q6_k|Q6_K|q6)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q6_K.gguf"
        ;;
    4|q3_k_m|Q3_K_M|q3)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q3_K_M.gguf"
        ;;
    5|q8_0|Q8_0|q8)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q8_0.gguf"
        ;;
    6|bf16|BF16)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-BF16.gguf"
        ;;
    7|dspark|draft)
        download_hf_file "${DSPARK_REPO}" "MiniCPM5-15B-A2.5B-DSpark.gguf"
        ;;
    8|stack-q4|stack|all|full)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
        download_hf_file "${DSPARK_REPO}" "MiniCPM5-15B-A2.5B-DSpark.gguf"
        ;;
    9|stack-q5)
        download_hf_file "${REPO}" "MiniCPM5-15B-A2.5B-Q5_K_M.gguf"
        download_hf_file "${DSPARK_REPO}" "MiniCPM5-15B-A2.5B-DSpark.gguf"
        ;;
    *)
        echo -e "${RED}Invalid choice: ${CHOICE}${NC}"
        exit 1
        ;;
esac

echo -e "\n${GREEN}${BOLD}Download completed!${NC}"
echo -e "Launch with: ${YELLOW}./start-minicpm5-15b.sh${NC}"
