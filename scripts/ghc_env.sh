# Source this on a GHC machine:   source scripts/ghc_env.sh
# Sets up CUDA, picks the nvcc arch for the local GPU, and decides whether the
# H.265 codec stage can run (needs ffmpeg built with libx265).

# --- CUDA toolkit: prefer the newest /usr/local/cuda-* (newer nvcc accepts newer gcc)
NEWEST=$(ls -d /usr/local/cuda-*/bin 2>/dev/null | sort -V | tail -1)
for d in $NEWEST /usr/local/cuda/bin /opt/cuda/bin; do
  if [ -x "$d/nvcc" ]; then export PATH="$d:$PATH"; export LD_LIBRARY_PATH="$(dirname "$d")/lib64:${LD_LIBRARY_PATH:-}"; break; fi
done
if ! command -v nvcc >/dev/null 2>&1; then
  command -v module >/dev/null 2>&1 && module load cuda >/dev/null 2>&1
fi
if command -v nvcc >/dev/null 2>&1; then
  NVREL=$(nvcc --version | grep -o 'release [0-9.]*' | awk '{print $2}')
  echo "[env] nvcc: $(command -v nvcc) (release $NVREL)"
  # host compiler: nvcc 11.x supports gcc <= 11, nvcc 12.0-12.3 gcc <= 12, 12.4+ gcc <= 13
  case "$NVREL" in 11.*) MAXGCC=11;; 12.[0-3]) MAXGCC=12;; *) MAXGCC=13;; esac
  GCCV=$(gcc -dumpversion | cut -d. -f1)
  export NVCC_HOSTFLAGS=""
  if [ "$GCCV" -gt "$MAXGCC" ]; then
    for v in $(seq "$MAXGCC" -1 7); do
      if command -v g++-$v >/dev/null 2>&1; then export NVCC_HOSTFLAGS="-ccbin g++-$v"; break; fi
    done
    [ -z "$NVCC_HOSTFLAGS" ] && export NVCC_HOSTFLAGS="-allow-unsupported-compiler"
  fi
  echo "[env] default gcc $GCCV, nvcc supports <= $MAXGCC -> host flags: ${NVCC_HOSTFLAGS:-(none)}"
else
  echo "[env] WARNING: nvcc not found; only the CPU build will run"
fi

# --- GPU arch (GHC RTX 2080 = sm_75)
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
export ARCH="sm_${CAP:-75}"
echo "[env] GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)  -> ARCH=$ARCH"

# --- codec (also looks for a static ffmpeg unpacked under ~/opt, see README)
for d in $HOME/opt/ffmpeg*-static $HOME/bin; do
  [ -x "$d/ffmpeg" ] && export PATH="$d:$PATH" && break
done
if command -v ffmpeg >/dev/null 2>&1 && ffmpeg -hide_banner -encoders 2>/dev/null | grep libx265 >/dev/null; then
  export CODEC=${CODEC:-1}
  echo "[env] ffmpeg with libx265 found ($(command -v ffmpeg)) -> codec round trip enabled"
else
  export CODEC=0
  echo "[env] ffmpeg/libx265 not available -> kernel-only benchmarks (CODEC=0)"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
echo "[env] CPU: $(lscpu 2>/dev/null | grep 'Model name' | sed 's/.*: *//'), OMP_NUM_THREADS=$OMP_NUM_THREADS"
