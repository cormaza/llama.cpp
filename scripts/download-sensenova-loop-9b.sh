#!/usr/bin/env bash
# ==============================================================================
# download-sensenova-loop-9b.sh - Download SenseNova-Loop-9B GGUF models
# Model:  https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF
# Base:   https://huggingface.co/sensenova/SenseNova-Loop-9B
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models/SenseNova-Loop-9B-GGUF"
REPO="sensenova/SenseNova-Loop-9B-GGUF"
mkdir -p "${MODELS_DIR}"

show_help() {
    cat << EOF
Usage: $(basename "$0") [choice]

Download SenseNova-Loop-9B-GGUF files (all text GGUFs include the 1-layer MTP head).

Choices:
  1 | q5_k_m         SenseNova-Loop-9B-Q5_K_M.gguf (6.67 GB / 6.21 GiB)
  2 | q4_k_m         SenseNova-Loop-9B-Q4_K_M.gguf (5.82 GB / 5.42 GiB)
  3 | q8_0           SenseNova-Loop-9B-Q8_0.gguf   (9.80 GB / 9.13 GiB)
  4 | bf16           SenseNova-Loop-9B-BF16.gguf   (18.42 GB / 17.16 GiB)
  5 | mmproj         mmproj-SenseNova-Loop-9B-F16.gguf (0.92 GB / 0.86 GiB)
  6 | stack | all    Q5_K_M + mmproj-F16 (~7.59 GB) [RECOMMENDED for RX 9060 XT 16 GB @ 128k]
  7 | stack-q4       Q4_K_M + mmproj-F16 (~6.74 GB) [128k-256k + max VRAM headroom]
  8 | stack-q8       Q8_0 + mmproj-F16 (~10.72 GB)  [needs q4_0 KV @ 128k on 16 GB]
  -h | --help        Show this help message
EOF
    exit 0
}

CHOICE="${1:-}"
if [[ "${CHOICE}" == "-h" || "${CHOICE}" == "--help" ]]; then
    show_help
fi

echo -e "${BOLD}${CYAN}================================================================${NC}"
echo -e "${BOLD}${CYAN}  SenseNova-Loop-9B GGUF Downloader (MTP + Vision Projector)    ${NC}"
echo -e "${BOLD}${CYAN}================================================================${NC}"

if [[ -z "${CHOICE}" ]]; then
    echo -e "\nSelect SenseNova-Loop-9B variant to download:"
    echo -e "  ${GREEN}[1] SenseNova-Loop-9B-Q5_K_M.gguf    (6.67 GB / 6.21 GiB)${NC} - Text + MTP (best quality/VRAM balance @ 128k)"
    echo -e "  ${GREEN}[2] SenseNova-Loop-9B-Q4_K_M.gguf    (5.82 GB / 5.42 GiB)${NC} - Text + MTP (max VRAM headroom / 128k-256k)"
    echo -e "  ${GREEN}[3] SenseNova-Loop-9B-Q8_0.gguf      (9.80 GB / 9.13 GiB)${NC} - Text + MTP (needs q4_0 KV @ 128k on 16 GB)"
    echo -e "  ${YELLOW}[4] SenseNova-Loop-9B-BF16.gguf      (18.42 GB / 17.16 GiB)${NC} - Text + MTP (exceeds 16 GB VRAM; CPU offload)"
    echo -e "  ${GREEN}[5] mmproj-SenseNova-Loop-9B-F16.gguf (0.92 GB / 0.86 GiB)${NC} - Shared vision projector (F16)"
    echo -e "  ${GREEN}[6] Complete Stack: Q5_K_M + mmproj-F16 (~7.59 GB / ~7.07 GiB)${NC} - ${BOLD}RECOMMENDED for RX 9060 XT 16 GB (128k, q8_0 KV)${NC}"
    echo -e "  ${GREEN}[7] Complete Stack: Q4_K_M + mmproj-F16 (~6.74 GB / ~6.28 GiB)${NC} - ${BOLD}RECOMMENDED for 128k-256k + max VRAM headroom${NC}"
    echo -e "  ${GREEN}[8] Complete Stack: Q8_0 + mmproj-F16   (~10.72 GB / ~9.98 GiB)${NC} - High precision (use q4_0 KV @ 128k)"

    read -rp "Enter choice [1-8] (default 6): " USER_INPUT
    CHOICE="${USER_INPUT:-6}"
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
    echo -e "${BOLD}Destination:${NC} ${target_path}"
    curl -fL -C - "${download_url}" -o "${part_path}" --progress-bar
    mv "${part_path}" "${target_path}"
    echo -e "${GREEN}[OK] Downloaded: ${filename}${NC}"
}

case "${CHOICE}" in
    1|q5_k_m|Q5_K_M|q5)
        download_hf_file "SenseNova-Loop-9B-Q5_K_M.gguf"
        ;;
    2|q4_k_m|Q4_K_M|q4)
        download_hf_file "SenseNova-Loop-9B-Q4_K_M.gguf"
        ;;
    3|q8_0|Q8_0|q8)
        download_hf_file "SenseNova-Loop-9B-Q8_0.gguf"
        ;;
    4|bf16|BF16)
        download_hf_file "SenseNova-Loop-9B-BF16.gguf"
        ;;
    5|mmproj|mmproj-f16|f16)
        download_hf_file "mmproj-SenseNova-Loop-9B-F16.gguf"
        ;;
    6|stack|stack-q5|all|full)
        download_hf_file "SenseNova-Loop-9B-Q5_K_M.gguf"
        download_hf_file "mmproj-SenseNova-Loop-9B-F16.gguf"
        ;;
    7|stack-q4)
        download_hf_file "SenseNova-Loop-9B-Q4_K_M.gguf"
        download_hf_file "mmproj-SenseNova-Loop-9B-F16.gguf"
        ;;
    8|stack-q8)
        download_hf_file "SenseNova-Loop-9B-Q8_0.gguf"
        download_hf_file "mmproj-SenseNova-Loop-9B-F16.gguf"
        ;;
    *)
        echo -e "${RED}Invalid choice: ${CHOICE}${NC}"
        exit 1
        ;;
esac

echo -e "\n${GREEN}${BOLD}Download completed!${NC}"
echo -e "Launch with: ${YELLOW}./start-sensenova-loop-9b.sh${NC}"
echo -e "${YELLOW}[NOTE]${NC} SenseNova-Loop requires a llama.cpp build with sensenova_loop support (PR #32588)."
