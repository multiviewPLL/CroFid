# Cross-Fitted Disambiguation for Multi-View Partial Label Learning (CroFiD)

This repository provides the PyTorch CUDA implementation of **Cross-Fitted Disambiguation for Multi-View Partial Label Learning**. The included `demo.py` evaluates all **55 manuscript settings with five-fold cross-validation**, recording accuracy, training time and test time for every fold.

CroFiD learns feature-only multi-view kernels, combines graph and classifier evidence, and disambiguates candidate labels using reference models that exclude each protected group. A final kernel classifier is fitted to the resulting soft labels. The implementation uses double-precision tensors and a Nyström kernel solver. The public API and experiment entry points require an available CUDA device.

The source code and datasets are in [`CroFiD/`](CroFiD/). Three large CCV feature files use [Git LFS](https://git-lfs.com/). Install Git LFS and retrieve the complete dataset files before running the experiments:

```bash
git lfs install
git clone https://github.com/multiviewPLL/CroFid.git
cd CroFid
git lfs pull
cd CroFiD
```

Run the installation and experiment commands below from this `CroFiD/` directory.

## 1. Installation

The experiment environment uses Python **3.12**, a CUDA-capable NVIDIA GPU and a compatible driver. The recorded software configuration is PyTorch **2.10.0+cu128**, NumPy **1.26.4**, SciPy **1.17.1** and scikit-learn **1.8.0**; dependency versions are listed in `requirements.txt`. 
From the directory containing `demo.py`:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 2. Datasets

The `CroFiD/data/datasets/` directory includes **101 input arrays**, shared across **55 settings**. Each dataset has its own named directory. Feature files are named `view1.npy`, `view2.npy`, etc., 

For the six datasets with generated candidate settings, the layout is:

```text
data/datasets/Scene15/
  view1.npy
  view2.npy
  view3.npy
  true_labels.npy
  candidates/
    r1_p0.3.npy
    r1_p0.5.npy
    r2_p0.3.npy
    r2_p0.5.npy
    r3_p0.3.npy
    r3_p0.5.npy
```

Lostnew, MSRC2new, WhichDog, YahooNews50 and YahooNews100 instead contain one `partialY.npy` candidate matrix alongside their views and `true_labels.npy`.

Each view is a finite `n_samples x n_features` matrix. Candidate matrices are binary `n_samples x n_classes` arrays, and `true_labels.npy` is a zero-based integer vector. The manifest records each setting's **ordered input paths**, dimensions and SHA256 hashes. The loader follows that per-setting order, preserving the original experiment's selected views and initialization order. Views are modeled separately. Training receives the training views and candidate labels; ground truth is used for stratified splitting, input checks and held-out scoring.

## 3. Run the experiments

### All 55 settings

```bash
python demo.py
```

This runs **275 fresh fits** with fixed parameters and no hyperparameter search. Each fold runs in an isolated subprocess, with at most one active fit per device. Models and fitted kernels are not reused between folds.

  
## 4. Citation

If you use this work, please cite the accompanying manuscript, **Cross-Fitted Disambiguation for Multi-View Partial Label Learning**, using its final publication metadata.

```bibtex
@misc{crofid,
  author = {Anonymous},
  title = {Cross-Fitted Disambiguation for Multi-View Partial Label Learning},
  note = {Submitted to IEEE Transactions on Neural Networks and Learning Systems}
}
```
