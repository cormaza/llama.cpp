#!/usr/bin/env bash
# ==============================================================================
# start-sensenova-loop-9b.sh - Launcher for SenseNova-Loop-9B (VLM + MTP)
# Model:    https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF
# Base:     https://huggingface.co/sensenova/SenseNova-Loop-9B
# Hardware: AMD Radeon RX 9060 XT (16GB VRAM, ROCm / HIP gfx1200)
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${SCRIPT_DIR}/build-amd/bin"
SERVER_BIN="${SERVER_BIN:-${BIN_DIR}/llama-server}"
MODELS_DIR="${SCRIPT_DIR}/models/SenseNova-Loop-9B-GGUF"

MODEL_PATH=""
MMPROJ_PATH=""
ENABLE_MMPROJ=1
ENABLE_MTP=1
DRAFT_N_MAX=3
REASONING="on"

HOST="0.0.0.0"
PORT=8080
SLOTS=2
ENABLE_KV_UNIFIED=1
CTX_SIZE=131072
BATCH_SIZE=2048
UBATCH_SIZE=512
CHECKPOINT_MIN_STEP=2048
KV_QUANT=""
GPU_LAYERS=99
THREADS=8
IMAGE_MIN_TOKENS=1024
REASONING_BUDGET=""
TEMP="0.6"
TOP_P="0.95"
TOP_K="20"
MIN_P="0.0"
PRESENCE_PENALTY="0.0"
ALIAS="sensenova-loop-9b,sensenova-loop,loop-9b"
SKIP_ARCH_CHECK=0

parse_tokens() {
    local val="${1,,}"
    val="${val//[[:space:]]/}"
    case "${val}" in
        512k|524288) echo 524288; return ;;
        384k|393216) echo 393216; return ;;
        256k|262144) echo 262144; return ;;
        192k|196608) echo 196608; return ;;
        128k|131072) echo 131072; return ;;
        64k|65536)   echo 65536; return ;;
        32k|32768)   echo 32768; return ;;
        16k|16384)   echo 16384; return ;;
    esac
    if [[ "${val}" =~ ^([0-9]+)k$ ]]; then
        echo $(( BASH_REMATCH[1] * 1024 ))
    elif [[ "${val}" =~ ^([0-9]+)m$ ]]; then
        echo $(( BASH_REMATCH[1] * 1024 * 1024 ))
    elif [[ "${val}" =~ ^[0-9]+$ ]]; then
        echo "${val}"
    else
        echo -e "${RED}[ERROR] Invalid token count: $1${NC}" >&2
        exit 1
    fi
}

format_tokens_k() {
    local n="$1"
    if [[ $(( n % 1024 )) -eq 0 ]]; then
        echo "$(( n / 1024 ))k"
    else
        echo "${n}"
    fi
}

LOCAL_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{print $7}' | head -n1 || echo "127.0.0.1")"

show_help() {
    cat << EOF
Usage: $(basename "$0") [options]

Starts llama-server for SenseNova-Loop-9B (32 physical -> 56 looped layers,
42 linear + 14 full attention, embedded MTP draft head, vision projector).
Tuned for AMD Radeon RX 9060 XT (16 GB VRAM, ROCm / HIP gfx1200) with >=128k context.

Recommended defaults (tuned for Hermes agent + RX 9060 XT 16 GB):
  - Q5_K_M + mmproj-F16 + q8_0 KV @ 128k, -np 2 -kvu (~12.6 GiB total VRAM)
  - Q5_K_M + mmproj-F16 + q8_0 KV @ 192k, -np 2 -kvu (~14.4 GiB, tight with vision)
  - Q5_K_M + mmproj-F16 + q4_0 KV @ 256k, -np 2 -kvu (~12.8-13.1 GiB, native max before YaRN)
  - Q4_K_M + mmproj-F16 + q4_0 KV @ 256k (~12.0 GiB) or 384k (~14.1 GiB)
  - Q8_0 + mmproj-F16 auto-selects q4_0 KV at >=128k (~13.7 GiB)
  - Unified KV (-kvu) + 2 slots (-np 2) + checkpoints (-cms 2048) prevent aux calls from evicting main chat
  - MTP enabled (--spec-type draft-mtp --spec-draft-n-max 3)
  - Agent sampling: temp 0.6, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0

Options:
  -m, --model PATH             Path to GGUF file (auto-detected if omitted)
  -a, --alias NAMES            Model alias list (default: ${ALIAS})
  --mmproj PATH                Path to mmproj GGUF (auto-detected if omitted)
  --no-mmproj                  Disable vision projector (text-only mode, frees ~1 GiB VRAM)
  --image-min-tokens N         Minimum image tokens for mmproj grounding (default: ${IMAGE_MIN_TOKENS}, 0 = omit)
  --no-mtp                     Disable MTP speculative decoding
  --draft-n N                  MTP max draft tokens (default: ${DRAFT_N_MAX})
  -c, --ctx, --ctx-size N      Context size: 128k/192k/256k/384k/512k (default: ${CTX_SIZE})
  -np, --slots N               Parallel slots (default: ${SLOTS})
  -kvu, --kv-unified           Share single unified KV buffer across slots (default: enabled)
  -no-kvu, --no-kv-unified     Disable unified KV buffer
  -cms, --checkpoint-min-step N  Context checkpoint min step in tokens (default: ${CHECKPOINT_MIN_STEP})
  -ngl, --gpu-layers N         GPU layers to offload (default: ${GPU_LAYERS})
  -b, --batch-size N           Logical batch size (default: ${BATCH_SIZE})
  -ub, --ubatch-size N         Physical micro-batch size (default: ${UBATCH_SIZE})
  --kv-quant TYPE              KV cache quant: f16|q8_0|q4_0 (auto: q8_0 <=192k, q4_0 >192k or Q8_0)
  --reasoning MODE             Reasoning mode: on|off|auto (default: ${REASONING})
  --reasoning-budget N         Thinking token budget (-1 unlimited, 0 instant end; default: unset)
  --thinking                   Alias for --reasoning on
  --no-thinking                Alias for --reasoning off
  --creative                   Use upstream default temp=1.0 instead of agent temp=0.6
  --temp N                     Sampling temperature (default: ${TEMP})
  --top-p N                    Top-p sampling (default: ${TOP_P})
  --top-k N                    Top-k sampling (default: ${TOP_K})
  --min-p N                    Min-p sampling (default: ${MIN_P})
  --presence-penalty N         Presence penalty (default: ${PRESENCE_PENALTY})
  -t, --threads N              CPU threads (default: ${THREADS})
  -p, --port PORT              Server port (default: ${PORT})
  --host HOST                  Host address to bind (default: ${HOST})
  --skip-arch-check            Skip binary check for sensenova_loop support
  -h, --help                   Show this help message
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model) MODEL_PATH="$2"; shift 2 ;;
        -a|--alias) ALIAS="$2"; shift 2 ;;
        --mmproj) MMPROJ_PATH="$2"; shift 2 ;;
        --no-mmproj) ENABLE_MMPROJ=0; shift ;;
        --image-min-tokens) IMAGE_MIN_TOKENS="$2"; shift 2 ;;
        --no-mtp) ENABLE_MTP=0; shift ;;
        --draft-n) DRAFT_N_MAX="$2"; shift 2 ;;
        -c|--ctx|--ctx-size) CTX_SIZE="$(parse_tokens "$2")"; shift 2 ;;
        -np|--slots) SLOTS="$2"; shift 2 ;;
        -kvu|--kv-unified) ENABLE_KV_UNIFIED=1; shift ;;
        -no-kvu|--no-kv-unified) ENABLE_KV_UNIFIED=0; shift ;;
        -cms|--checkpoint-min-step) CHECKPOINT_MIN_STEP="$2"; shift 2 ;;
        -ngl|--gpu-layers) GPU_LAYERS="$2"; shift 2 ;;
        -b|--batch-size) BATCH_SIZE="$2"; shift 2 ;;
        -ub|--ubatch-size) UBATCH_SIZE="$2"; shift 2 ;;
        --kv-quant) KV_QUANT="$2"; shift 2 ;;
        --reasoning) REASONING="$2"; shift 2 ;;
        --reasoning-budget) REASONING_BUDGET="$2"; shift 2 ;;
        --thinking) REASONING="on"; shift ;;
        --no-thinking) REASONING="off"; shift ;;
        --creative) TEMP="1.0"; shift ;;
        --temp) TEMP="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --top-k) TOP_K="$2"; shift 2 ;;
        --min-p) MIN_P="$2"; shift 2 ;;
        --presence-penalty) PRESENCE_PENALTY="$2"; shift 2 ;;
        -t|--threads) THREADS="$2"; shift 2 ;;
        -p|--port) PORT="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --skip-arch-check) SKIP_ARCH_CHECK=1; shift ;;
        -h|--help) show_help ;;
        *) echo -e "${RED}[ERROR] Unknown option: $1${NC}"; exit 1 ;;
    esac
done

case "${REASONING}" in
    on|off|auto) ;;
    *) echo -e "${RED}[ERROR] Invalid --reasoning mode '${REASONING}'. Use on, off, or auto.${NC}"; exit 1 ;;
esac

if [[ ! -x "${SERVER_BIN}" ]]; then
    echo -e "${RED}[ERROR] llama-server binary not found at ${SERVER_BIN}${NC}"
    echo -e "Build first with: ${YELLOW}./scripts/build-amd-rocm.sh${NC}"
    exit 1
fi

if [[ "${SKIP_ARCH_CHECK}" -eq 0 ]]; then
    CHECK_TARGET="${SERVER_BIN}"
    if [[ -r "${BIN_DIR}/libllama.so" ]]; then
        CHECK_TARGET="${BIN_DIR}/libllama.so"
    fi
    if ! grep -aq "sensenova_loop" "${CHECK_TARGET}" && ! grep -aq "sensenova_loop" "${SERVER_BIN}"; then
        echo -e "${RED}[ERROR] Current build does not include 'sensenova_loop' architecture support.${NC}"
        echo -e "Upstream support is tracked in: ${CYAN}https://github.com/ggml-org/llama.cpp/pull/32588${NC}"
        echo -e "Apply PR #32588 and rebuild with: ${YELLOW}./scripts/build-amd-rocm.sh${NC}"
        echo -e "Use ${YELLOW}--skip-arch-check${NC} to bypass this preflight check."
        exit 1
    fi
fi

if [[ -z "${MODEL_PATH}" ]]; then
    for candidate_name in \
        SenseNova-Loop-9B-Q5_K_M.gguf \
        SenseNova-Loop-9B-Q4_K_M.gguf \
        SenseNova-Loop-9B-Q8_0.gguf \
        SenseNova-Loop-9B-BF16.gguf; do
        candidate="${MODELS_DIR}/${candidate_name}"
        if [[ -f "${candidate}" ]]; then
            MODEL_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}" ]]; then
    echo -e "${RED}[ERROR] No SenseNova-Loop-9B GGUF found in ${MODELS_DIR}${NC}"
    echo -e "Download first with: ${YELLOW}./scripts/download-sensenova-loop-9b.sh${NC}"
    exit 1
fi

MODEL_BASENAME="$(basename "${MODEL_PATH}")"

if [[ -z "${KV_QUANT}" ]]; then
    if [[ "${CTX_SIZE}" -gt 196608 ]]; then
        KV_QUANT="q4_0"
        echo -e "${YELLOW}[INFO] Context > 192k (${CTX_SIZE}); auto-selecting KV cache quant: q4_0${NC}"
    elif [[ "${MODEL_BASENAME}" == *"Q8_0"* && "${CTX_SIZE}" -ge 131072 ]]; then
        KV_QUANT="q4_0"
        echo -e "${YELLOW}[INFO] Q8_0 weights with >=128k context on 16 GB VRAM; auto-selecting KV cache quant: q4_0${NC}"
    else
        KV_QUANT="q8_0"
    fi
fi

if [[ "${MODEL_BASENAME}" == *"BF16"* && "${GPU_LAYERS}" -ge 99 ]]; then
    echo -e "${YELLOW}[WARN] BF16 weights (~17.16 GiB) exceed 16 GB VRAM at -ngl ${GPU_LAYERS}. Lower -ngl (e.g. -ngl 20) if OOM occurs.${NC}"
fi

MTP_ARGS=()
MTP_STATUS="Disabled"
if [[ "${ENABLE_MTP}" -eq 1 ]]; then
    MTP_ARGS=(--spec-type draft-mtp --spec-draft-n-max "${DRAFT_N_MAX}")
    MTP_STATUS="Enabled (draft-mtp, n_max=${DRAFT_N_MAX})"
fi

MMPROJ_ARGS=()
MMPROJ_STATUS="Disabled"
if [[ "${ENABLE_MMPROJ}" -eq 1 ]]; then
    if [[ -z "${MMPROJ_PATH}" ]]; then
        candidate_mmproj="${MODELS_DIR}/mmproj-SenseNova-Loop-9B-F16.gguf"
        if [[ -f "${candidate_mmproj}" ]]; then
            MMPROJ_PATH="${candidate_mmproj}"
        fi
    fi
    if [[ -n "${MMPROJ_PATH}" && -f "${MMPROJ_PATH}" ]]; then
        MMPROJ_ARGS=("--mmproj" "${MMPROJ_PATH}")
        if [[ "${IMAGE_MIN_TOKENS}" -gt 0 ]]; then
            MMPROJ_ARGS+=("--image-min-tokens" "${IMAGE_MIN_TOKENS}")
            MMPROJ_STATUS="${MMPROJ_PATH} (min_tokens=${IMAGE_MIN_TOKENS})"
        else
            MMPROJ_STATUS="${MMPROJ_PATH}"
        fi
    else
        echo -e "${YELLOW}[WARN] mmproj not found; running text-only.${NC}"
    fi
fi

KVU_ARG="-no-kvu"
KVU_STATUS="split"
if [[ "${ENABLE_KV_UNIFIED}" -eq 1 ]]; then
    KVU_ARG="-kvu"
    KVU_STATUS="unified"
fi

REASONING_ARGS=(--reasoning "${REASONING}")
REASONING_STATUS="${REASONING}"
if [[ -n "${REASONING_BUDGET}" ]]; then
    REASONING_ARGS+=(--reasoning-budget "${REASONING_BUDGET}")
    REASONING_STATUS="${REASONING} (budget=${REASONING_BUDGET})"
fi

echo -e "${BOLD}${CYAN}=== SenseNova-Loop-9B Server (ROCm / HIP) ===${NC}"
echo -e "${BOLD}Model:${NC}            ${CYAN}${MODEL_PATH}${NC}"
echo -e "${BOLD}Architecture:${NC}     ${GREEN}sensenova_loop (32 physical -> 56 looped layers + mHC)${NC}"
echo -e "${BOLD}MTP Speculative:${NC}  ${GREEN}${MTP_STATUS}${NC}"
echo -e "${BOLD}Vision Projector:${NC} ${GREEN}${MMPROJ_STATUS}${NC}"
echo -e "${BOLD}Context:${NC}          ${GREEN}${CTX_SIZE} ($(format_tokens_k "${CTX_SIZE}"), slots=${SLOTS}, ${KVU_STATUS}, KV=${KV_QUANT}, cms=${CHECKPOINT_MIN_STEP})${NC}"
echo -e "${BOLD}Batch / uBatch:${NC}   ${GREEN}${BATCH_SIZE} / ${UBATCH_SIZE}${NC}"
echo -e "${BOLD}GPU Layers (-ngl):${NC}${GREEN}${GPU_LAYERS} (-sm none, -fa on)${NC}"
echo -e "${BOLD}Reasoning:${NC}        ${GREEN}${REASONING_STATUS}${NC}"
echo -e "${BOLD}Sampling:${NC}         ${GREEN}temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY}${NC}"
echo -e "${BOLD}Web UI:${NC}           ${CYAN}http://${LOCAL_IP}:${PORT}${NC}"
echo -e "${BOLD}OpenAI API Base:${NC}  ${CYAN}http://${LOCAL_IP}:${PORT}/v1${NC}\n"

exec "${SERVER_BIN}" \
    -m "${MODEL_PATH}" \
    --alias "${ALIAS}" \
    --host "${HOST}" \
    --port "${PORT}" \
    -c "${CTX_SIZE}" \
    -np "${SLOTS}" \
    "${KVU_ARG}" \
    -cms "${CHECKPOINT_MIN_STEP}" \
    -b "${BATCH_SIZE}" \
    -ub "${UBATCH_SIZE}" \
    -ctk "${KV_QUANT}" \
    -ctv "${KV_QUANT}" \
    -ngl "${GPU_LAYERS}" \
    -sm none \
    -fa on \
    -t "${THREADS}" \
    --jinja \
    "${REASONING_ARGS[@]}" \
    --temp "${TEMP}" \
    --top-p "${TOP_P}" \
    --top-k "${TOP_K}" \
    --min-p "${MIN_P}" \
    --presence-penalty "${PRESENCE_PENALTY}" \
    "${MTP_ARGS[@]}" \
    "${MMPROJ_ARGS[@]}"
