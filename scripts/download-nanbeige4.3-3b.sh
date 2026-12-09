#!/usr/bin/env bash
# ==============================================================================
# download-nanbeige4.3-3b.sh - Download Nanbeige4.3-3B GGUF models
# Model:  https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF
# Base:   https://huggingface.co/Nanbeige/Nanbeige4.3-3B
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models/Nanbeige4.3-3B-GGUF"
REPO="Nanbeige/Nanbeige4.3-3B-GGUF"
mkdir -p "${MODELS_DIR}"

show_help() {
    cat << EOF
Usage: $(basename "$0") [choice]

Download Nanbeige4.3-3B-GGUF files (3B non-embedding / 4.17B total,
22 physical x 2 looped = 44 logical KV layers, 512k native ctx).

Choices:
  1 | q6_k           Nanbeige4.3-3B-Q6_K.gguf   (3.72 GB / 3.47 GiB) [RECOMMENDED: QAD + RL-QAT; 96k w/ q8_0 KV or 128k-192k w/ q4_0 KV]
  2 | q8_0           Nanbeige4.3-3B-Q8_0.gguf   (4.43 GB / 4.13 GiB) [Highest local precision; verified q8_0 KV @ 96k or 128k w/ q4_0 KV]
  3 | q4_k_m         Nanbeige4.3-3B-Q4_K_M.gguf (2.79 GB / 2.60 GiB) [Max speed & headroom; 128k-192k w/ q4_0 KV or 96k w/ q8_0 KV]
  4 | bf16           Nanbeige4.3-3B-BF16.gguf   (8.34 GB / 7.77 GiB) [Full precision reference; 64k w/ q8_0 KV or 128k tight w/ q4_0 KV]
  -h | --help        Show this help message
EOF
    exit 0
}

CHOICE="${1:-}"
if [[ "${CHOICE}" == "-h" || "${CHOICE}" == "--help" ]]; then
    show_help
fi

echo -e "${BOLD}${CYAN}================================================================${NC}"
echo -e "${BOLD}${CYAN}  Nanbeige4.3-3B GGUF Downloader (Looped 2x22 / 512k Context)   ${NC}"
echo -e "${BOLD}${CYAN}================================================================${NC}"

if [[ -z "${CHOICE}" ]]; then
    echo -e "\nSelect Nanbeige4.3-3B variant to download (RX 9060 XT 16 GB):"
    echo -e "  ${GREEN}[1] Nanbeige4.3-3B-Q6_K.gguf   (3.72 GB / 3.47 GiB)${NC} - ${BOLD}RECOMMENDED (QAD + RL-QAT; 96k w/ q8_0 KV or 128k-192k w/ q4_0 KV)${NC}"
    echo -e "  ${GREEN}[2] Nanbeige4.3-3B-Q8_0.gguf   (4.43 GB / 4.13 GiB)${NC} - Highest local precision (96k w/ q8_0 KV or 128k w/ q4_0 KV)"
    echo -e "  ${GREEN}[3] Nanbeige4.3-3B-Q4_K_M.gguf (2.79 GB / 2.60 GiB)${NC} - Max speed & VRAM headroom (128k-192k w/ q4_0 KV or 96k w/ q8_0 KV)"
    echo -e "  ${YELLOW}[4] Nanbeige4.3-3B-BF16.gguf   (8.34 GB / 7.77 GiB)${NC} - Full precision reference (64k w/ q8_0 KV or 128k tight w/ q4_0 KV)"

    read -rp "Enter choice [1-4] (default 1): " USER_INPUT
    CHOICE="${USER_INPUT:-1}"
fi

download_hf_file() {
    local filename="$1"
    local target_path="${MODELS_DIR}/${filename}"
    local part_path="${target_path}.part"
    local download_url="https://huggingface.co/${REPO}/resolve/main/${filename}"

    if [[ -f "${target_path}" ]]; then
        echo -e "${YELLOW}[SKIP] File already exists:${NC} ${target_path}"
        return 0
    fi

    echo -e "\n${BOLD}Downloading:${NC} ${filename}"
    echo -e "${BOLD}Repository:${NC}  ${REPO}"
    echo -e "${BOLD}Destination:${NC} ${target_path}"
    curl -fL -C - "${download_url}" -o "${part_path}" --progress-bar
    mv "${part_path}" "${target_path}"
    echo -e "${GREEN}[OK] Downloaded: ${filename}${NC}"
}

case "${CHOICE}" in
    1|q6_k|Q6_K|q6)
        download_hf_file "Nanbeige4.3-3B-Q6_K.gguf"
        ;;
    2|q8_0|Q8_0|q8)
        download_hf_file "Nanbeige4.3-3B-Q8_0.gguf"
        ;;
    3|q4_k_m|Q4_K_M|q4)
        download_hf_file "Nanbeige4.3-3B-Q4_K_M.gguf"
        ;;
    4|bf16|BF16)
        download_hf_file "Nanbeige4.3-3B-BF16.gguf"
        ;;
    *)
        echo -e "${RED}Invalid choice: ${CHOICE}${NC}"
        exit 1
        ;;
esac

echo -e "\n${GREEN}${BOLD}Download completed!${NC}"
echo -e "Launch with: ${YELLOW}./start-nanbeige4.3-3b.sh${NC}"
