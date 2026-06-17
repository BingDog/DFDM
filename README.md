# DFDM: Dynamic Fusion Diffusion Model for Molecular Generation

This repository contains the core implementation used for the DFDM molecular graph generation experiments. DFDM combines a GINE-based spatial branch, a Chebyshev spectral branch, and an SNR-guided dynamic fusion mechanism for denoising 2D molecular graphs.

## Repository Structure

- `main.py`: command-line entry point for training and evaluation.
- `run_lib.py`: training, sampling, and evaluation routines.
- `configs/`: dataset-specific configuration files.
- `models/dfdm.py`: DFDM model definition.
- `models/hmpb.py`: hybrid spatial-spectral message passing block.
- `datasets.py`: QM9 and ZINC250k preprocessing/loading utilities.
- `evaluation/`: molecular generation metrics and evaluators.
- `requirements.txt`: Python dependencies.

## Environment

Create a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

RDKit, PyTorch, PyTorch Geometric, and MOSES-related metric dependencies are required. Use CUDA-compatible PyTorch/PyG wheels that match your local GPU driver.

## Data Preparation

Place the processed or downloaded datasets under:

```text
data/
```

The default configurations expect:

- QM9: `configs/vp_qm9_dfdm.py`
- ZINC250k: `configs/vp_zinc_dfdm.py`

Adjust `config.data.root` in the corresponding configuration file if your data directory is different.

## Run Order

### 1. Train on QM9

```bash
python main.py --config configs/vp_qm9_dfdm.py --mode train --workdir exp/vpsde_qm9_dfdm
```

### 2. Evaluate or sample on QM9

```bash
python main.py --config configs/vp_qm9_dfdm.py --mode eval --workdir exp/vpsde_qm9_dfdm --config.eval.begin_ckpt 200 --config.eval.end_ckpt 200
```

### 3. Train on ZINC250k

```bash
python main.py --config configs/vp_zinc_dfdm.py --mode train --workdir exp/vpsde_zinc_dfdm
```

### 4. Evaluate or sample on ZINC250k

```bash
python main.py --config configs/vp_zinc_dfdm.py --mode eval --workdir exp/vpsde_zinc_dfdm --config.eval.begin_ckpt 200 --config.eval.end_ckpt 200
```
