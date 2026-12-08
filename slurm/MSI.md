# Running this on MSI

Three ways to drive it, worst to best.

**OnDemand, copying and pasting.** Works, and needs nothing set up. Painful
past the first hour.

**Claude Code on your laptop, reaching MSI over `ssh`.** Works. Every command
is a separate `ssh` round trip, so it cannot see MSI's filesystem directly or
watch a job; it drives the cluster at arm's length.

**Claude Code on an MSI login node.** This is the one to want. It then works
in your project directory on MSI, submits `sbatch` jobs, reads the logs they
write, and edits the scripts in place. Claude Code needs Node 18+ and
outbound HTTPS, both of which a login node normally has:

```bash
module load nodejs    # or: conda create -n cc nodejs>=18 && conda activate cc
node --version        # must be >= 18
npm install -g @anthropic-ai/claude-code   # installs under ~/.npm-global
```

If `npm -g` is refused, point it somewhere you own first:

```bash
npm config set prefix ~/.npm-global && export PATH="$HOME/.npm-global/bin:$PATH"
```

Login nodes are for editing and submitting, not for computing. Never run a
fold there -- `srun` an interactive GPU job, or `sbatch` the array.

---

## Known-good facts on MSI Agate

Probed 2026-12-08 on `ahl02`. Re-run `slurm/probe_msi.sh` rather than trusting
this if anything behaves oddly -- a cluster changes under you.

**Branch.** This repository's default branch is an older one
(`claude/esm-fold2-mpnn-optimization-brhedz`), so a plain `git clone` does
*not* give you this work. Clone with `-b claude/trusting-rubin-sri1ce`.

**GPU partitions.** `a100-4` and `a100-4-long` (21 nodes, 4x A100),
`a100-8`/`a100-8-long` (4 nodes, 8x A100), `msigpu`/`msigpu-long` (also 5
nodes of 4x **H100**), `interactive-gpu`/`preempt-gpu` (L40S, A40), and
`v100`. Every one of A100/H100/L40S/A40 has at least 40 GB, so **leave
`FOLD_MODEL_ID` at `Synthyra/ESMFold2-Fast` and `FOLD_CHUNK_SIZE` at 0**:
the 12.7 GB ESMC-6B backbone is affordable here, unlike on a 16 GB card.
`a100-4-long` is the one to want for a many-chain run.

**Do not use the `base` conda environment.** It is Python 3.8.3, and this
pipeline needs 3.10+; installing into it fails later and confusingly.

**Use the `esmfold2` environment.** Python 3.12.14, torch 2.11.0+cu130,
transformers 4.57.6 -- already right for this pipeline. Check the rest with
the import loop in step 1 and `pip install` only what is missing, rather than
building a new environment.

**Boltz-2 is installed**, with its weights already downloaded to
`~/.boltz` (7.5 GB: `boltz2_conf.ckpt`, `boltz2_aff.ckpt`, `mols.tar`). That
path is on home, so compute nodes can read it and nothing needs staging. The
`boltz` executable is not on `PATH` in `base`; find it with the probe, which
searches every environment `conda env list` reports.

---

## Step 0: probe the cluster

Before anything is installed, find out what is there:

```bash
git clone https://github.com/pjwinslow/MaLAtium_2.0 && cd MaLAtium_2.0
bash slurm/probe_msi.sh
```

Read-only. It reports the GPU types and their VRAM, which Boltz is present
and how it is invoked, and which Python packages are missing. Two of those
decide settings that nothing else decides:

- **VRAM picks `FOLD_MODEL_ID`.** ESMFold2-Fast and ESMFold2 load
  `biohub/ESMC-6B`, a 6.35 B-parameter backbone that is ~12.7 GB of weights
  in bf16 before a single activation. ESMFold2-600 and ESMFold2-300 use
  0.58 B and 0.33 B (~1.2 and ~0.7 GB) with the same 24-layer folding trunk.
  On an 80 GB A100 the big backbone is affordable; under ~26 GB it is not.
- **The Boltz version decides the input format.** Boltz-1 and Boltz-2 are
  both invoked as `boltz predict`, and `pip show boltz` is what separates
  them.

The probe cannot see a GPU from a login node, which is normal. For the GPU
table, re-run it inside a short interactive job:

```bash
srun --partition=a100-4 --gres=gpu:a100:1 --time=0:10:00 --cpus-per-task=4 --mem=32g --pty bash
bash slurm/probe_msi.sh
```

## Step 1: environment

Deliberately not scripted: `torch` has to match the CUDA module you load in
the batch script, and only you know which that is.

```bash
module load conda
conda create -y -n redaa python=3.11 && conda activate redaa
# pick the index-url for your CUDA module from pytorch.org:
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python run_redaa.py --self-test          # no GPU needed; should end ALL SUITES PASSED
```

## Step 2: stage everything a compute node cannot fetch

Compute nodes usually have no outbound network, and ten array tasks each
pulling tens of gigabytes of weights is not a plan.

```bash
export REDAA_SCRATCH=/scratch.global/$USER
bash slurm/prepare_msi.sh
```

This clones LigandMPNN, downloads only the checkpoints the three usable
model types resolve to, installs the fold model's own declared dependencies,
and pre-caches the weights into a shared `HF_HOME`. Export `HF_TOKEN` first
if you have one -- anonymous Hub traffic is rate limited, which is felt at
this size.

## Step 3: preflight, once, on a GPU

```bash
srun --partition=a100-4 --gres=gpu:a100:1 --time=0:40:00 --cpus-per-task=4 --mem=48g --pty bash
conda activate redaa
export HF_HOME=/scratch.global/$USER/hf MPNN_REPO=/scratch.global/$USER/LigandMPNN
export INPUT_PDB_DIR=/scratch.global/$USER/redaa_inputs
export SEARCH_MODE=site_aware SITE_PRESET=alars
python run_redaa.py --preflight
```

Preflight does one of everything -- load both models, featurise, design with
the site held, fold, measure, fold the native sequence -- in a few minutes.
**Do not submit the array until it has passed once.** If it fails on a
download, the compute nodes have no outbound network and whatever it tried to
fetch needs staging too.

## Step 4: submit

```bash
export INPUT_PDB_DIR=/scratch.global/$USER/redaa_inputs
export OUTPUT_ROOT=/scratch.global/$USER/redaa_outputs
export MPNN_REPO=/scratch.global/$USER/LigandMPNN
sbatch --export=ALL slurm/redaa_array.slurm
```

Every setting the script reads is listed in it with a comment. The site
gating settings default to `auto` and are derived from the site's own shape;
set one only to overrule that.

## A many-chain assembly

For something a folding model cannot take whole -- a ribosome -- decompose it
first. Each chain becomes its own input, carrying its neighbours as cropped
context:

```bash
python run_redaa.py --decompose 7k00 --decompose-only \
    --input-dir /scratch.global/$USER/redaa_inputs
```

On 7K00 that writes 49 inputs of 38-271 residues. Then raise the array size
so the chunks cover them, and read `describe_limits` in the output: a
per-chain run establishes less than it looks like it does, and the gap is
written out there rather than left to be assumed.
