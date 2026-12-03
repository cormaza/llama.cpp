#!/usr/bin/env bash
# ==============================================================================
# start-minicpm5-15b.sh - Launcher for MiniCPM5-15B-A2.5B (MoE, 512k context)
# Model:    https://huggingface.co/maternion/MiniCPM5-15B-A2.5B-GGUF
# Base:     https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B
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
MODELS_DIR="${SCRIPT_DIR}/models/MiniCPM5-15B-A2.5B-GGUF"

MODEL_PATH=""
DRAFT_MODEL_PATH=""
ENABLE_DSPARK=1
DRAFT_N_MAX=3
DRAFT_KV_QUANT=""
DRAFT_UBATCH_SIZE=64
REASONING="on"
CREATIVE=0
ANTI_REPEAT=0

HOST="0.0.0.0"
PORT=8080
SLOTS=2
ENABLE_KV_UNIFIED=1
CTX_SIZE=""
BATCH_SIZE=2048
UBATCH_SIZE=""
CHECKPOINT_MIN_STEP=2048
KV_QUANT=""
GPU_LAYERS=99
N_CPU_MOE=""
THREADS=8
REASONING_BUDGET=""
TEMP=""
TOP_P=""
TOP_K=""
MIN_P="0.0"
PRESENCE_PENALTY=""
REPEAT_PENALTY=""
ALIAS="minicpm5-15b,minicpm5,MiniCPM5-15B-A2.5B"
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

Starts llama-server for MiniCPM5-15B-A2.5B (28 layers: 1 dense + 27 MoE,
160 routed experts with 16 active + 1 shared, GQA 32 Q / 2 KV heads, 512k native ctx).
Tuned for AMD Radeon RX 9060 XT (16 GB VRAM, ROCm / HIP gfx1200) to maximize context.

Auto-sized defaults for RX 9060 XT 16 GB (100% GPU unless Q8_0 / BF16):
  - Q4_K_M (8.49 GiB): 512k ctx + q4_0 KV (~13.4 GiB without DSpark, ~15.5 GiB w/ DSpark: ~456 MiB free)
                        Pass -c 384k for extra desktop headroom, --no-dspark for ~2.4 GiB free at 512k,
                        or -c 256k for q8_0 KV
  - Q5_K_M (9.95 GiB): 384k ctx + q4_0 KV (256k default if DSpark active; -c 512k tight ~14.9 GiB w/o DSpark)
  - Q6_K  (11.49 GiB): 256k ctx + q4_0 KV (128k default if DSpark active) or -c 128k w/ q8_0 KV
  - Q3_K_M (6.73 GiB): 512k ctx + q4_0 KV (~11.7 GiB) or -c 384k w/ q8_0 KV
  - Q8_0  (14.87 GiB): 256k ctx + q4_0 KV + auto --n-cpu-moe 8 (partial CPU MoE offload)
  - BF16  (27.97 GiB): 128k ctx + q4_0 KV + auto --n-cpu-moe 18 (heavy CPU MoE offload)

Sampling defaults (OpenBMB official recipe, --min-p 0.0 avoids repetition loops):
  - Thinking (--reasoning on, default): temp=1.0, top_p=0.95, top_k=0, min_p=0.0
  - Non-thinking (--no-thinking):       temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence=1.5

Options:
  -m, --model PATH               Path to GGUF file (auto-detected if omitted)
  -a, --alias NAMES              Model alias list (default: ${ALIAS})
  --draft-model PATH             Path to DSpark draft GGUF (auto-detected if present)
  --no-dspark                    Disable DSpark speculative decoding even if draft exists
  --draft-n N                    DSpark max draft tokens (default: ${DRAFT_N_MAX})
  --draft-kv-quant TYPE          DSpark KV cache quant: f16|q8_0|q4_0 (default: matches --kv-quant)
  --draft-ubatch N               DSpark draft physical micro-batch size (default: ${DRAFT_UBATCH_SIZE})
  -c, --ctx, --ctx-size N        Context size: 128k/192k/256k/384k/512k (default: auto by quant)
  -np, --slots N                 Parallel slots (default: ${SLOTS})
  -kvu, --kv-unified             Share single unified KV buffer across slots (default: enabled)
  -no-kvu, --no-kv-unified       Disable unified KV buffer
  -cms, --checkpoint-min-step N  Context checkpoint min step in tokens (default: ${CHECKPOINT_MIN_STEP})
  -ngl, --gpu-layers N           GPU layers to offload (default: ${GPU_LAYERS})
  -ncmoe, --n-cpu-moe N          Keep first N MoE layers' experts on CPU (default: auto by quant)
  -b, --batch-size N             Logical batch size (default: ${BATCH_SIZE})
  -ub, --ubatch-size N           Physical micro-batch size (default: auto 256 w/ DSpark >=384k, else 512)
  --kv-quant TYPE                KV cache quant: f16|q8_0|q4_0 (default: auto by quant and ctx)
  --reasoning MODE               Reasoning mode: on|off|auto (default: ${REASONING})
  --reasoning-budget N           Thinking token budget (-1 unlimited, 0 instant end; default: unset)
  --thinking                     Alias for --reasoning on
  --no-thinking                  Alias for --reasoning off
  --creative                     Use OpenBMB creative writing sampling preset
  --anti-repeat                  Enable repeat_penalty=1.05 in thinking mode
  --temp N                       Sampling temperature override
  --top-p N                      Top-p sampling override
  --top-k N                      Top-k sampling override
  --min-p N                      Min-p sampling override (default: ${MIN_P})
  --presence-penalty N           Presence penalty override
  --repeat-penalty N             Repeat penalty override
  -t, --threads N                CPU threads (default: ${THREADS})
  -p, --port PORT                Server port (default: ${PORT})
  --host HOST                    Host address to bind (default: ${HOST})
  --skip-arch-check              Skip binary check for minicpm5_moe support
  -h, --help                     Show this help message
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model) MODEL_PATH="$2"; shift 2 ;;
        -a|--alias) ALIAS="$2"; shift 2 ;;
        --draft-model|-md) DRAFT_MODEL_PATH="$2"; shift 2 ;;
        --no-dspark) ENABLE_DSPARK=0; shift ;;
        --draft-n) DRAFT_N_MAX="$2"; shift 2 ;;
        --draft-kv-quant) DRAFT_KV_QUANT="$2"; shift 2 ;;
        --draft-ubatch) DRAFT_UBATCH_SIZE="$2"; shift 2 ;;
        -c|--ctx|--ctx-size) CTX_SIZE="$(parse_tokens "$2")"; shift 2 ;;
        -np|--slots) SLOTS="$2"; shift 2 ;;
        -kvu|--kv-unified) ENABLE_KV_UNIFIED=1; shift ;;
        -no-kvu|--no-kv-unified) ENABLE_KV_UNIFIED=0; shift ;;
        -cms|--checkpoint-min-step) CHECKPOINT_MIN_STEP="$2"; shift 2 ;;
        -ngl|--gpu-layers) GPU_LAYERS="$2"; shift 2 ;;
        -ncmoe|--n-cpu-moe) N_CPU_MOE="$2"; shift 2 ;;
        -b|--batch-size) BATCH_SIZE="$2"; shift 2 ;;
        -ub|--ubatch-size) UBATCH_SIZE="$2"; shift 2 ;;
        --kv-quant) KV_QUANT="$2"; shift 2 ;;
        --reasoning) REASONING="$2"; shift 2 ;;
        --reasoning-budget) REASONING_BUDGET="$2"; shift 2 ;;
        --thinking) REASONING="on"; shift ;;
        --no-thinking) REASONING="off"; shift ;;
        --creative) CREATIVE=1; shift ;;
        --anti-repeat) ANTI_REPEAT=1; shift ;;
        --temp) TEMP="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --top-k) TOP_K="$2"; shift 2 ;;
        --min-p) MIN_P="$2"; shift 2 ;;
        --presence-penalty) PRESENCE_PENALTY="$2"; shift 2 ;;
        --repeat-penalty) REPEAT_PENALTY="$2"; shift 2 ;;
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
    if ! grep -aq "minicpm5_moe" "${CHECK_TARGET}" && ! grep -aq "minicpm5_moe" "${SERVER_BIN}"; then
        echo -e "${RED}[ERROR] Current build does not include 'minicpm5_moe' architecture support.${NC}"
        echo -e "Rebuild with: ${YELLOW}./scripts/build-amd-rocm.sh${NC}"
        echo -e "Use ${YELLOW}--skip-arch-check${NC} to bypass this preflight check."
        exit 1
    fi
fi

if [[ -z "${MODEL_PATH}" ]]; then
    for candidate_name in \
        MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
        MiniCPM5-15B-A2.5B-Q5_K_M.gguf \
        MiniCPM5-15B-A2.5B-Q6_K.gguf \
        MiniCPM5-15B-A2.5B-Q3_K_M.gguf \
        MiniCPM5-15B-A2.5B-Q8_0.gguf \
        MiniCPM5-15B-A2.5B-BF16.gguf; do
        candidate="${MODELS_DIR}/${candidate_name}"
        if [[ -f "${candidate}" ]]; then
            MODEL_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}" ]]; then
    echo -e "${RED}[ERROR] No MiniCPM5-15B-A2.5B GGUF found in ${MODELS_DIR}${NC}"
    echo -e "Download first with: ${YELLOW}./scripts/download-minicpm5-15b.sh${NC}"
    exit 1
fi

MODEL_BASENAME="$(basename "${MODEL_PATH}")"

DSPARK_ACTIVE=0
if [[ "${ENABLE_DSPARK}" -eq 1 ]]; then
    if [[ -z "${DRAFT_MODEL_PATH}" ]]; then
        candidate_draft="${MODELS_DIR}/MiniCPM5-15B-A2.5B-DSpark.gguf"
        if [[ -f "${candidate_draft}" ]]; then
            DRAFT_MODEL_PATH="${candidate_draft}"
        fi
    fi
    if [[ -n "${DRAFT_MODEL_PATH}" && -f "${DRAFT_MODEL_PATH}" ]]; then
        DSPARK_ACTIVE=1
    fi
fi

if [[ "${MODEL_BASENAME}" == *"Q4_K_M"* ]]; then
    CTX_SIZE="${CTX_SIZE:-524288}"
    if [[ -z "${KV_QUANT}" ]]; then
        if [[ ( "${DSPARK_ACTIVE}" -eq 1 && "${CTX_SIZE}" -le 196608 ) || ( "${DSPARK_ACTIVE}" -eq 0 && "${CTX_SIZE}" -le 262144 ) ]]; then
            KV_QUANT="q8_0"
        else
            KV_QUANT="q4_0"
        fi
    fi
    N_CPU_MOE="${N_CPU_MOE:-0}"
elif [[ "${MODEL_BASENAME}" == *"Q3_K_M"* ]]; then
    CTX_SIZE="${CTX_SIZE:-524288}"
    if [[ -z "${KV_QUANT}" ]]; then
        if [[ "${CTX_SIZE}" -le 393216 ]]; then
            KV_QUANT="q8_0"
        else
            KV_QUANT="q4_0"
        fi
    fi
    N_CPU_MOE="${N_CPU_MOE:-0}"
elif [[ "${MODEL_BASENAME}" == *"Q5_K_M"* ]]; then
    if [[ "${DSPARK_ACTIVE}" -eq 1 ]]; then
        CTX_SIZE="${CTX_SIZE:-262144}"
    else
        CTX_SIZE="${CTX_SIZE:-393216}"
    fi
    if [[ -z "${KV_QUANT}" ]]; then
        if [[ "${CTX_SIZE}" -le 131072 ]]; then
            KV_QUANT="q8_0"
        else
            KV_QUANT="q4_0"
        fi
    fi
    N_CPU_MOE="${N_CPU_MOE:-0}"
    if [[ "${DSPARK_ACTIVE}" -eq 1 && "${CTX_SIZE}" -gt 262144 && "${N_CPU_MOE}" -eq 0 ]]; then
        echo -e "${YELLOW}[WARN] Q5_K_M + DSpark with >256k context may exceed 16 GB VRAM. Pass -c 256k, --no-dspark, or --n-cpu-moe 2.${NC}"
    elif [[ "${CTX_SIZE}" -ge 524288 && "${N_CPU_MOE}" -eq 0 ]]; then
        echo -e "${YELLOW}[WARN] Q5_K_M @ 512k (~14.9 GiB) is tight on 16 GB VRAM. Reduce -c 384k or pass --n-cpu-moe 2 if OOM occurs.${NC}"
    fi
elif [[ "${MODEL_BASENAME}" == *"Q6_K"* ]]; then
    if [[ "${DSPARK_ACTIVE}" -eq 1 ]]; then
        CTX_SIZE="${CTX_SIZE:-131072}"
    else
        CTX_SIZE="${CTX_SIZE:-262144}"
    fi
    if [[ -z "${KV_QUANT}" ]]; then
        if [[ "${CTX_SIZE}" -le 131072 ]]; then
            KV_QUANT="q8_0"
        else
            KV_QUANT="q4_0"
        fi
    fi
    N_CPU_MOE="${N_CPU_MOE:-0}"
    if [[ "${DSPARK_ACTIVE}" -eq 1 && "${CTX_SIZE}" -gt 131072 && "${N_CPU_MOE}" -eq 0 ]]; then
        echo -e "${YELLOW}[WARN] Q6_K + DSpark with >128k context may exceed 16 GB VRAM. Pass -c 128k, --no-dspark, or --n-cpu-moe 4.${NC}"
    elif [[ "${CTX_SIZE}" -gt 262144 && "${N_CPU_MOE}" -eq 0 ]]; then
        echo -e "${YELLOW}[WARN] Q6_K (11.49 GiB) with >256k context exceeds 16 GB VRAM. Pass --n-cpu-moe 4 or use -c 256k.${NC}"
    fi
elif [[ "${MODEL_BASENAME}" == *"Q8_0"* ]]; then
    CTX_SIZE="${CTX_SIZE:-262144}"
    KV_QUANT="${KV_QUANT:-q4_0}"
    N_CPU_MOE="${N_CPU_MOE:-8}"
    echo -e "${YELLOW}[INFO] Q8_0 (14.87 GiB) exceeds 16 GB VRAM with KV; using --n-cpu-moe ${N_CPU_MOE}.${NC}"
elif [[ "${MODEL_BASENAME}" == *"BF16"* ]]; then
    CTX_SIZE="${CTX_SIZE:-131072}"
    KV_QUANT="${KV_QUANT:-q4_0}"
    N_CPU_MOE="${N_CPU_MOE:-18}"
    echo -e "${YELLOW}[WARN] BF16 (27.97 GiB) is tight for 30 GiB system RAM; using --n-cpu-moe ${N_CPU_MOE}.${NC}"
else
    CTX_SIZE="${CTX_SIZE:-262144}"
    KV_QUANT="${KV_QUANT:-q4_0}"
    N_CPU_MOE="${N_CPU_MOE:-0}"
fi

if [[ -z "${UBATCH_SIZE}" ]]; then
    if [[ "${DSPARK_ACTIVE}" -eq 1 && "${CTX_SIZE}" -ge 393216 ]]; then
        UBATCH_SIZE=256
    else
        UBATCH_SIZE=512
    fi
fi

if [[ "${REASONING}" == "off" ]]; then
    TEMP="${TEMP:-0.7}"
    TOP_P="${TOP_P:-0.80}"
    TOP_K="${TOP_K:-20}"
    if [[ -z "${PRESENCE_PENALTY}" ]]; then
        if [[ "${CREATIVE}" -eq 1 ]]; then
            PRESENCE_PENALTY="0.5"
        else
            PRESENCE_PENALTY="1.5"
        fi
    fi
    if [[ -z "${REPEAT_PENALTY}" ]]; then
        if [[ "${ANTI_REPEAT}" -eq 1 ]]; then
            REPEAT_PENALTY="1.05"
        else
            REPEAT_PENALTY="1.0"
        fi
    fi
else
    if [[ -z "${TEMP}" ]]; then
        if [[ "${CREATIVE}" -eq 1 ]]; then
            TEMP="0.7"
        else
            TEMP="1.0"
        fi
    fi
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-0}"
    PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
    if [[ -z "${REPEAT_PENALTY}" ]]; then
        if [[ "${CREATIVE}" -eq 1 || "${ANTI_REPEAT}" -eq 1 ]]; then
            REPEAT_PENALTY="1.05"
        else
            REPEAT_PENALTY="1.0"
        fi
    fi
fi

DSPARK_ARGS=()
DSPARK_STATUS="Disabled"
if [[ "${DSPARK_ACTIVE}" -eq 1 ]]; then
    DRAFT_KV_QUANT="${DRAFT_KV_QUANT:-${KV_QUANT}}"
    DSPARK_ARGS=(
        -md "${DRAFT_MODEL_PATH}"
        --spec-type draft-dspark
        --spec-draft-n-max "${DRAFT_N_MAX}"
        --spec-draft-p-min 0
        --n-gpu-layers-draft 99
        -ctkd "${DRAFT_KV_QUANT}"
        -ctvd "${DRAFT_KV_QUANT}"
        --spec-draft-n-ubatch "${DRAFT_UBATCH_SIZE}"
    )
    DSPARK_STATUS="Enabled (${DRAFT_MODEL_PATH}, KV=${DRAFT_KV_QUANT}, ub=${DRAFT_UBATCH_SIZE}, n_max=${DRAFT_N_MAX})"
fi

NCMOE_ARGS=()
NCMOE_STATUS="0 (100% GPU)"
if [[ "${N_CPU_MOE}" -gt 0 ]]; then
    NCMOE_ARGS=(--n-cpu-moe "${N_CPU_MOE}")
    NCMOE_STATUS="${N_CPU_MOE} MoE layers on CPU"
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

echo -e "${BOLD}${CYAN}=== MiniCPM5-15B-A2.5B Server (ROCm / HIP) ===${NC}"
echo -e "${BOLD}Model:${NC}            ${CYAN}${MODEL_PATH}${NC}"
echo -e "${BOLD}Architecture:${NC}     ${GREEN}minicpm5_moe (15B total / 2.5B active, 2 KV heads, 512k native)${NC}"
echo -e "${BOLD}DSpark Draft:${NC}     ${GREEN}${DSPARK_STATUS}${NC}"
echo -e "${BOLD}Context:${NC}          ${GREEN}${CTX_SIZE} ($(format_tokens_k "${CTX_SIZE}"), slots=${SLOTS}, ${KVU_STATUS}, KV=${KV_QUANT}, cms=${CHECKPOINT_MIN_STEP})${NC}"
echo -e "${BOLD}Batch / uBatch:${NC}   ${GREEN}${BATCH_SIZE} / ${UBATCH_SIZE}${NC}"
echo -e "${BOLD}GPU / MoE CPU:${NC}    ${GREEN}-ngl ${GPU_LAYERS}, n-cpu-moe=${NCMOE_STATUS} (-sm none, -fa on)${NC}"
echo -e "${BOLD}Reasoning:${NC}        ${GREEN}${REASONING_STATUS}${NC}"
echo -e "${BOLD}Sampling:${NC}         ${GREEN}temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY}${NC}"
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
    "${NCMOE_ARGS[@]}" \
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
    --repeat-penalty "${REPEAT_PENALTY}" \
    "${DSPARK_ARGS[@]}"
