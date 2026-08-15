# MatTen on Roihu (AMD EPYC/Turin, x86_64, CPU-only)
---
📄 Author: **Ouail Zakary**
- 📧 Email: [Ouail.Zakary@oulu.fi](mailto:Ouail.Zakary@oulu.fi)
- 🔗 ORCID: [0000-0002-7793-3306](https://orcid.org/0000-0002-7793-3306)
- 🌐 Website: [cc.oulu.fi/~nmrwww/members/Ouail_Zakary.html](https://cc.oulu.fi/~nmrwww/members/Ouail_Zakary.html)
- 📁 Personal Website: [ozakary.github.io](https://ozakary.github.io/)
---
**Account:** `<project>`
**Login node:** `roihu-cpu.csc.fi` (x86_64 login node — required, `roihu-gpu.csc.fi` builds are aarch64 and will not run here)
**Last verified working:** 15 August 2026
> Replace `<project>` with your CSC project/billing account name and
> `<username>` with your CSC username throughout this document and the
> companion scripts.

This README covers installing MatTen on Roihu-CPU and running CPU-only
inference (prediction). It is a companion to the Roihu-GPU README —
both environments coexist independently on the same shared filesystem,
so switching between them is just a matter of which venv and modules
you load.

---

## 1. Background

Roihu-CPU nodes use AMD EPYC/Turin x86_64 CPUs, with **no GPU** and a
**separate software stack** from Roihu-GPU (GH200/aarch64). Unlike the
GPU side, **there is currently no `python-pytorch` module on Roihu-CPU**
— CSC only publishes that module for Roihu-GPU (it bundles CUDA, which
is meaningless on a CPU-only node). This install therefore pip-installs
PyTorch's official CPU-only wheel directly, on top of CSC's `python-data`
base module.

> Software built on the CPU (x86_64) login node only runs on CPU compute
> nodes. Always run this installation from `roihu-cpu.csc.fi`, not the
> GPU/ARM login node — and vice versa, the GPU venv will not run here.

This CPU environment was set up specifically for **inference**
(`predict_atomic_tensor.py`), not training. Training was left on
Roihu-GPU since it needs the throughput; the steps below only cover what
was verified for prediction.

---

## 2. Installation

### Step 1: Load the CPU-side Python module

```bash
module load python-data
```

There is no version pin to check here in the way `module avail
python-pytorch` matters on the GPU side — `python-data` is just the base
interpreter + common scientific packages (numpy, pandas, venv support).
PyTorch itself is installed manually in Step 3.

### Step 2: Create the virtual environment

Unlike the GPU install, do **not** use `--system-site-packages` — there
is no module-provided `torch` to inherit here, so PyTorch is installed
directly into the venv.

```bash
cd /scratch/<project>/<username>/packages/matten_installation
python3 -m venv matten_env_cpu
source matten_env_cpu/bin/activate
pip install --upgrade pip
```

### Step 3: Install PyTorch (CPU build) and pin numpy/scipy together

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

Pinned to `2.10.0` to match the version used on Roihu-GPU, so every
torch-2.10-era compatibility patch below (weights_only, ReduceLROnPlateau
`verbose`) applies identically to both environments.

**Pin `numpy` and `scipy` together immediately after, before any other
dependency:**

```bash
pip install "numpy>=1.26,<2.0" "scipy<1.13"
```

This order matters. If you instead install `pymatgen`/`torch-geometric`
first and pin `numpy` afterward (as originally tried), pip auto-resolves
a `scipy>=2.0`-only build during those installs, and the later numpy
downgrade leaves a mismatched scipy behind — see Known Issues.

### Step 4: Install MatTen's remaining dependencies

```bash
pip install torch-geometric==2.3.1
pip install pytorch-lightning==2.0.7
pip install torchmetrics==0.11.4
pip install e3nn==0.5.1
pip install ase==3.22.1
pip install pymatgen==2023.8.10
pip install loguru==0.7.3
pip install torchtyping==0.1.4
pip install wandb==0.23.1

# fix pydantic v1/v2 conflict (pymatgen pulls in pydantic 1.x, which
# breaks pytorch_lightning's optional mlflow logger import chain,
# since mlflow/fastapi in the environment require v2)
pip install "pydantic>=2,<3"
```

pip may print a conflict warning here (`pymatgen 2023.8.10 requires
pydantic<2.0.0, but you have pydantic X.Y.Z`). Confirm what actually
landed with `pip show pydantic | grep Version` rather than trusting
pip's "Successfully installed" summary line — see Known Issues.

### Step 5: Reuse the existing MatTen clone and patches

MatTen's source is pure Python — no compiled extensions — so the
**already-cloned and already-patched** repo from the GPU install
(`/scratch/<project>/<username>/packages/matten_installation/matten`)
can be reused as-is. No need to re-clone or re-apply the `torchtyping`
sed patch.

```bash
cd /scratch/<project>/<username>/packages/matten_installation/matten
pip install -e . --no-deps --ignore-requires-python
```

If setting up on a system that doesn't already have the repo:

```bash
git clone https://github.com/wengroup/matten
cd matten
grep -rl "from torchtyping import TensorType" src/ | while read -r f; do
    sed -i 's/from torchtyping import TensorType/TensorType = list  # patched: torchtyping incompatible with torch 2.10/' "$f"
done
pip install -e . --no-deps --ignore-requires-python
```

`matten_compat.py` (the `torch.load` weights_only patch) is also shared
as-is — same file, same requirement to sit next to every script that
loads a checkpoint. No CPU-specific changes needed.

### Step 6: Verify the installation

**Import check** (no allocation needed):

```bash
python3 -c "
import torch, pytorch_lightning, torch_geometric, e3nn, matten
print('torch', torch.__version__)
print('lightning', pytorch_lightning.__version__)
print('pyg', torch_geometric.__version__)
print('e3nn', e3nn.__version__)
print('CUDA available:', torch.cuda.is_available())
print('matten OK')
"
```

`CUDA available: False` is expected and correct here.

**Full functional test** (also runs fine on the login node, no
allocation needed — unlike the GPU version, there's no device to
reserve):

```bash
python3 -c "
import matten_compat
from pymatgen.core import Structure
from matten.predict import predict

a = 5.46
lattice = [[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]]
basis = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
Si = Structure(lattice, ['Si', 'Si'], basis)

result = predict(Si)
print(result)
"
```

Confirmed working on 15 August 2026: returns the same 3×3×3×3 elasticity
tensor for Si with correct cubic symmetry as the GPU install, running on
CPU.

---

## 3. Requesting a CPU allocation for testing

```bash
srun --account=<project> --partition=small --ntasks=1 --cpus-per-task=1 \
     --mem=4G --time=00:15:00 --pty bash
```

Reactivate the environment in the new shell (it does not carry over):

```bash
module load python-data
source /scratch/<project>/<username>/packages/matten_installation/matten_env_cpu/bin/activate
```

For production inference jobs, submit to `small` (run `sinfo` to see
current partition limits).

---

## 4. Repository layout

```
matten_installation/
├── matten_env/                          # GPU venv (Roihu-GPU README)
├── matten_env_cpu/                      # CPU venv (this document)
├── matten/                              # cloned + patched MatTen repo — shared by both envs
└── <your inference project dir>/
    ├── matten_compat.py                 # torch.load patch — shared by both envs
    ├── predict_atomic_tensor.py         # inference script
    ├── script_predict.job               # SLURM script — GPU version
    └── script_predict_cpu.job           # SLURM script — CPU version (this document)
```

### CPU job script

```bash
#!/bin/bash
#SBATCH --job-name=matten_predict_cpu
#SBATCH --partition=small
#SBATCH --account=<project>
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8GB
#SBATCH --time=0-36:00:00
#SBATCH --output=nmr-ml_matten-output_%j.txt
#SBATCH --error=nmr-ml_matten-errors_%j.txt

module load python-data
source /scratch/<project>/<username>/packages/matten_installation/matten_env_cpu/bin/activate
ulimit -s unlimited
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python3 -u predict_atomic_tensor.py <input>.xyz <output>.csv \
  --save_every 50 \
  --model_path "<path to checkpoint directory>" \
  --checkpoint "<checkpoint file>.ckpt"
```

Same `--model_path` requirements as the GPU version apply: it must
contain both the `.ckpt` file and `config_final.yaml` side by side.

---

## 5. Known issues / quick reference

| Symptom | Cause | Fix |
|---|---|---|
| `AttributeError: module 'numpy' has no attribute 'long'` on `import torch_geometric` | Installing `pymatgen`/`torch-geometric` before pinning numpy pulls in a `scipy>=2.0`-only build; pinning `numpy<2.0` afterward leaves a mismatched scipy behind | Pin `numpy` and `scipy` together immediately after the torch install: `pip install "numpy>=1.26,<2.0" "scipy<1.13"`, before `pymatgen`/`torch-geometric` (see Step 3) |
| `pip show pydantic` reports a different version than the install log implied | pip's "Successfully installed" summary line during a resolver conflict doesn't reliably reflect the final state | Always confirm with `pip show pydantic \| grep Version` rather than trusting the install log. `pydantic 2.13.4` was confirmed working with the functional test in this install — no downgrade needed unless an actual pydantic error (mentioning `BaseModel`/`validator`) shows up at runtime, in which case `pip install "pydantic<2.0.0"` |
| `-bash: syntax error near unexpected token` when pasting a multi-line command | Left a literal `<placeholder>` (e.g. `<project>`, `<your project dir>`) in a command — bash reads `<` as input redirection, not a placeholder marker | Replace every `<...>` with the actual value before running |
| `ModuleNotFoundError: No module named 'matten_compat'` | Running the functional test from the wrong directory — `matten_compat.py` must be in the current working directory | `cd` into the directory containing `matten_compat.py` first, or use `find /scratch/<project>/<username> -name "matten_compat.py"` to locate it |
| `pip install numpy==<old version>` fails to build | No Python 3.12 wheel for old numpy | Use `"numpy>=1.26,<2.0"` instead |
| `Cannot subclass _TensorBase directly` | `torchtyping` incompatible with torch ≥2.4 | Re-apply the sed patch in Step 5 to any new file importing `torchtyping` directly (only relevant if extending the shared `matten` clone) |
| `Weights only load failed` / `Unsupported global` | `torch.load` defaults to `weights_only=True` since torch 2.6 | `import matten_compat` before any checkpoint load |
| `ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'` | `verbose` removed from torch's `ReduceLROnPlateau` | Remove `verbose: true` from the `lr_scheduler` section of any training config (shared issue with the GPU install) |
| `FileNotFoundError: ... config_final.yaml` on every structure | `config_final.yaml` isn't in the same directory as the checkpoint passed to `--model_path` | Copy/symlink `config_final.yaml` next to the `.ckpt` file |

If Roihu ever publishes a proper CPU-side PyTorch module, re-verify
whether Steps 1–3 still apply, or whether the module can be used
instead of a manual pip install.
