#!/bin/bash
# Report what this cluster actually has, and what to set because of it.
#
# Read-only: installs nothing, loads nothing permanently, submits no jobs.
# Run it on a LOGIN NODE and paste the output back.
#
#   bash slurm/probe_msi.sh
#
# It answers three questions that otherwise get guessed:
#   - which Boltz is here, and how is it invoked;
#   - which GPUs can be requested, and how much VRAM each has (this decides
#     FOLD_MODEL_ID and FOLD_CHUNK_SIZE, and nothing else does);
#   - is the Python environment this pipeline needs already usable.

say() { printf '\n== %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "======================================================================"
echo "RedAA environment probe"
echo "  host : $(hostname 2>/dev/null)"
echo "  user : ${USER:-$(whoami 2>/dev/null)}"
echo "  date : $(date -u '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null)"
echo "======================================================================"

say "scheduler"
if have sinfo; then
  echo "  slurm: $(sinfo --version 2>/dev/null)"
  echo "  partitions with GPUs:"
  sinfo -o '%20P %8D %12G %10m %20f' 2>/dev/null \
    | awk 'NR==1 || /gpu|GPU/' | sed 's/^/    /' | head -25
else
  echo "  no sinfo on PATH -- not a Slurm login node?"
fi

say "GPU types and VRAM (this is what sets FOLD_MODEL_ID)"
# Ask Slurm rather than nvidia-smi: a login node usually has no GPU, so
# nvidia-smi there reports nothing even where the cluster is full of them.
if have scontrol; then
  scontrol show node 2>/dev/null \
    | tr ' ' '\n' | grep -E '^(Gres|RealMemory|ActiveFeatures)=' \
    | grep -i -E 'gpu' | sort | uniq -c | sort -rn | head -15 | sed 's/^/    /'
fi
if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
  echo "  this node has GPUs:"
  nvidia-smi --query-gpu=name,memory.total,compute_cap \
    --format=csv,noheader 2>/dev/null | sed 's/^/    /'
else
  echo "  (no GPU on this login node, which is normal)"
  echo "  To see one, ask for a short interactive job and re-run this script:"
  echo "    srun --partition=<gpu-partition> --gres=gpu:1 --time=0:10:00 --pty bash"
fi

say "Boltz"
found_boltz=0
if have module; then
  echo "  module avail boltz:"
  ( module avail boltz ) 2>&1 | sed 's/^/    /' | head -12
fi
if have boltz; then
  found_boltz=1
  echo "  boltz on PATH: $(command -v boltz)"
  echo "  version: $(boltz --version 2>&1 | head -2 | tr '\n' ' ')"
  echo "  subcommands:"
  ( boltz --help ) 2>&1 | sed -n '1,25p' | sed 's/^/    /'
else
  echo "  no 'boltz' on PATH right now"
fi
# The package version is the decisive answer: Boltz-1 and Boltz-2 are both
# invoked as 'boltz predict' but differ in what the input YAML may contain.
for py in python python3; do
  if have "$py"; then
    v=$("$py" -m pip show boltz 2>/dev/null | awk '/^Version:/{print $2}')
    [ -n "$v" ] && { echo "  pip ($py) reports boltz version: $v"; found_boltz=1; }
  fi
done
if have conda; then
  echo "  conda environments (boltz may live in one of these):"
  ( conda env list ) 2>&1 | sed 's/^/    /' | head -20
  echo "  searching them for boltz (package metadata and executable):"
  hit=0
  for envdir in $(conda env list 2>/dev/null | awk '!/^#/ && NF>1 {print $NF}'); do
    [ -d "$envdir" ] || continue
    # The executable is the quicker tell, and survives an install this
    # script cannot see into.
    if [ -x "$envdir/bin/boltz" ]; then
      echo "    $(basename "$envdir"): has bin/boltz"
      hit=1
    fi
    for p in "$envdir"/lib*/python*/site-packages; do
      [ -d "$p" ] || continue
      for d in "$p"/boltz-*.dist-info "$p"/boltz*.egg-info; do
        [ -e "$d" ] && { echo "    $(basename "$envdir"): $(basename "$d")"; hit=1; }
      done
    done
  done
  [ "$hit" = 0 ] && echo "    (none found in a conda env)"
fi
[ "$found_boltz" = 0 ] && cat <<'EOF'
    Nothing found yet. Boltz is often installed per-user rather than as a
    module, so also try, in whichever environment you use it from:
      conda activate <your-env> && pip show boltz && boltz --help | head -20
    and check for a cached weights directory, which names the version:
      ls -la ~/.boltz 2>/dev/null; ls -la "$HOME"/.cache/boltz 2>/dev/null
EOF
# The cache names the version, and it is there whether or not the package is
# findable: Boltz-1 writes boltz1_conf.ckpt, Boltz-2 writes boltz2_conf.ckpt
# and boltz2_aff.ckpt. A 7.5 GB cache with no importable package is the
# normal state of an install made from some other environment.
echo "  weight caches (the checkpoint names give the version):"
cache_seen=0
for d in "$HOME/.boltz" "$HOME/.cache/boltz" "/scratch.global/$USER/boltz"; do
  [ -d "$d" ] || continue
  cache_seen=1
  echo "    $d  ($(du -sh "$d" 2>/dev/null | cut -f1))"
  ls -la "$d" 2>/dev/null | awk 'NR>1 {printf "      %s  %s\n", $5, $NF}' | head -20
  if ls "$d" 2>/dev/null | grep -qi 'boltz2'; then
    echo "      -> Boltz-2 checkpoints present"
  elif ls "$d" 2>/dev/null | grep -qi 'boltz1'; then
    echo "      -> Boltz-1 checkpoints present"
  fi
done
[ "$cache_seen" = 0 ] && echo "    (none)"

say "python environment for this pipeline"
if have python; then
  pyver=$(python -c 'import sys;print(sys.version.split()[0])' 2>/dev/null)
  echo "  python: $pyver at $(command -v python)"
  python - <<'EOF'
import sys
if sys.version_info < (3, 10):
    print("    WARNING: this pipeline is developed on 3.11 and uses syntax")
    print("    that 3.8/3.9 reject. Make a 3.11 environment rather than")
    print("    installing into this one.")
EOF
  python - <<'EOF' 2>/dev/null
mods = ("numpy", "torch", "transformers", "huggingface_hub", "prody",
        "biotite", "tmtools", "scipy")
import importlib
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"    {m:18} {getattr(mod, '__version__', 'present')}")
    except Exception as exc:
        print(f"    {m:18} MISSING ({type(exc).__name__})")
try:
    import torch
    print(f"    torch cuda build   {torch.version.cuda}")
    print(f"    torch sees cuda    {torch.cuda.is_available()}")
except Exception:
    pass
EOF
else
  echo "  no python on PATH; 'module load conda' first"
fi

say "storage"
for d in "/home/$USER" "/scratch.global/$USER" "$PWD"; do
  [ -d "$d" ] && printf '    %-34s %s\n' "$d" "$(df -h "$d" 2>/dev/null | awk 'NR==2{print $4" free of "$2}')"
done
have groups && echo "    groups: $(groups 2>/dev/null)"

say "what to paste back"
cat <<'EOF'
    All of the above. The parts that change what gets configured are:
      - the GPU table (VRAM decides FOLD_MODEL_ID and FOLD_CHUNK_SIZE);
      - the Boltz version line, if any;
      - which of the python modules are MISSING.
EOF
