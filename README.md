# DSC 180A · D32 — EDM on CIFAR-10 and CFG on MNIST

Quarter 1 project reproducing parts of EDM (Karras et al., NeurIPS 2022,
https://arxiv.org/abs/2206.00364, code: https://github.com/NVlabs/edm), with classifier-free guidance (CFG)
on CIFAR-10 and MNIST. As an extension, it also replicates the CIFAR-10 experiment (Table 2) of NA-RFM, which steers an
unconditional diffusion model toward a class without retraining it (Wang, Belkin and Wang, ICML 2026,
https://arxiv.org/abs/2602.11395, code: https://github.com/isotrivial/na-rfm). See [NA-RFM extension](#na-rfm-extension).

## Setup
You need an NVIDIA GPU (I used a UCSD DataHub server with 1 GPU, `scipy-ml-notebook`). Pick one of the three options.

    git clone https://github.com/andrewyounucsd/dsc180a-edm-project.git
    cd dsc180a-edm-project

**Conda**

    conda env create -f environment.yml
    conda activate dsc180a-edm

**Docker** (mounts the repo so outputs stay on your machine)

    docker build -t dsc180a-edm .
    docker run --gpus all --rm -v "$PWD":/workspace dsc180a-edm python run.py all

**pip** (e.g. on DataHub, which already has PyTorch)

    pip install -r requirements.txt

Note: I had an old installed version of PyTorch that was being used instead of the built in one so I had to `pip uninstall torch torchvision` and restart the kernel.

## Running
`run.py` runs the notebooks top to bottom with `jupyter nbconvert` and writes figures to `figures/` and numbers to `results/`.

| Command | What it does |
|---|---|
| `python run.py all --quick` | Short test of the whole pipeline. Outputs go to `build/quick/`, so the real results are not overwritten |
| `python run.py mnist` | `guidance_mnist.ipynb` (writes `mnist_guidance_lab.py` and gets the weights), then `mnist_cfg_train.ipynb` |
| `python run.py cifar` | `cifar10_edm_lab.ipynb`, parts 1 to 6; also measures the full run if one exists |
| `python run.py all` | `mnist`, then `cifar` |
| `python run.py full_run --duration 0.5` | EDM's `train.py` on all 50,000 images (run `cifar` first); then rerun `cifar` to measure it. My run: about 1.5 h for 0.55M images |
| `python run.py clean` | Deletes `build/` |

Executed copies of the notebooks are saved in `build/executed/`. Add `--dry-run` to any command to print what it would run.

## Downloads
The notebooks download everything on the first run.
- EDM's code and its pretrained CIFAR-10 networks (NVIDIA)
- EDM's FID reference statistics for CIFAR-10
- a pretrained CIFAR-10 classifier (ResNet-56)
- CIFAR-10
- the MNIST guidance lab's frozen digit classifier
- MNIST via `torchvision.datasets.MNIST`

## Reproducing each figure and table
`python run.py all` does this, or run the notebooks top to bottom yourself on a GPU (Quick is False on a GPU unless `LAB_QUICK=1`). Figures are saved to the figures folder and numbers are saved to the results folder.

| Result | Notebook and section | Output |
|---|---|---|
| Unconditional sample grid | `cifar10_edm_lab.ipynb`, part 1 | `figures/samples_uncond.png` |
| Conditional samples, one row per class | part 2 | `figures/samples_cond.png` |
| Trajectories: conditional (w = 1) and CFG (w = 4), class cat, seed 3 | part 3, "Your turn" cell | `figures/trajectory_cond_w1.png`, `figures/trajectory_cfg_w4.png` |
| Accuracy / FID / FID_class vs w (1,000 images per w) | part 5 | `figures/cfg_sweep.png`, `results/cfg_sweep_n1000.json` |
| Loss and FID across snapshots (100 and 1,000 training images) | part 6 | `figures/part6_00.png`, `results/part6_fids.json` |
| Samples at each snapshot | part 6 | `figures/part6_01.png`, `figures/part6_02.png` |
| Samples next to nearest training images | part 6, "Is it memorization?" | `figures/part6_03.png`, `figures/part6_04.png` |
| CFG grids with my trained network | part 6, "The effect of CFG" | `figures/part6_05.png`, `figures/part6_06.png` |
| MNIST CFG: loss, sample grid, accuracy and FID vs w | `mnist_cfg_train.ipynb` (run the first 3 cells of `guidance_mnist.ipynb` first) | `figures/mnist_00.png`–`mnist_02.png`, `results/mnist_cfg_n1000.json` |
| Full EDM run on all 50,000 images: loss and FID across snapshots | `python run.py full_run`, then `cifar10_edm_lab.ipynb`, "Encouraged: an actual training run". My run: EDM `train.py` for 0.55M images (~1.5 h), then continued from the 0.5M snapshot with `--transfer` (weights kept, optimizer restarted) to 2.5M images in total (~6 h). The cell combines both runs on one axis | `figures/full_run.png`, `results/full_run.json` |

## NA-RFM extension
`notebooks/narfm_cifar10_replication.ipynb` replicates NA-RFM's Table 2 with the paper's public code. It was first done as
the Nov 4 assignment, part 4 (also in its own repo, https://github.com/andrewyounucsd/dsc180a-narfm-replication).

**Run it in Colab**, not with `run.py`: it installs its own packages and saves to Google Drive.
1. Open [the notebook in Colab](https://colab.research.google.com/github/andrewyounucsd/dsc180a-edm-project/blob/main/notebooks/narfm_cifar10_replication.ipynb), then Runtime → Change runtime type → T4 GPU.
2. Run the cells top to bottom. It mounts Google Drive and saves to `MyDrive/dsc180_narfm/`; each step skips work already saved there, so after a disconnect rerun the setup cells and continue.
3. Copy the outputs into `figures/narfm/` and `results/narfm/`.

It takes about 4.5 hours on a T4: about 30 minutes for sections 0 to 4, 30 minutes for Part A, 3 hours for Part B and 10 minutes for Parts C and D.

**Fixed versions:** na-rfm at commit [`8e9619b`](https://github.com/isotrivial/na-rfm/tree/8e9619bc6735b03d73056bfdc13dd3659b96e127) and
Training-Free-Guidance (TFG) at commit [`f8d17f3`](https://github.com/YWolfeee/Training-Free-Guidance/tree/f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77),
plus `datasets scikit-learn scipy transformers gdown pandas` and Colab's PyTorch. The setup cell makes two fixes for current
library versions: the CIFAR-10 dataset name (`uoft-cs/cifar10`) in na-rfm's FID script, and a SciPy 1.16 import in TFG's
`torch_sqrtm.py`.

**Data and model**, downloaded by the notebook (about 700 MB): CIFAR-10 from Hugging Face (`uoft-cs/cifar10`), OpenAI's
improved-DDPM U-Net for CIFAR-10 (`openai_cifar10.pt`, from TFG's Google Drive, checked against MD5
`2754c3e3c778ef6e0ab98e8aacaefaf9`), and the paper's evaluator, a ConvNeXt-Tiny fine-tuned on CIFAR-10.

**Settings:** 256 images per class, seeds 0 to 255, 100 DDIM steps, batch size 64.

| Setting | Noise alignment | RFM steering |
|---|---|---|
| Unguided | none | none |
| Noise alignment only, λ = 3 | λ = 3 while σ ≥ 3.33 | none |
| Noise alignment only, λ = 8 | λ = 8 while σ ≥ 3.33 | none |
| RFM only (all steps) | none | w_RFM = 1, CFG scale s = 2, every step |
| NA-RFM | λ = 3 while σ ≥ 3.33 | w_RFM = 1, s = 2, while σ ∈ [0.01, 11.69] |

| Result | Notebook section | Output |
|---|---|---|
| RFM direction and held-out AUC for each class | Part A | `results/narfm/rfm_auc.csv` |
| Mean image and first PCA directions for cat and ship | Part A | `figures/narfm/pca_two_classes.png` |
| Table 2 replication: accuracy and FID per setting | Parts B to D | `results/narfm/table2_replication.csv`, `results/narfm/table2_replication.tex` |
| Accuracy and FID per class | Part D | `results/narfm/per_class_acc_fid.csv` |
| Sampling time per image | Part C | `results/narfm/times.json` |
| First 16 images of every class, per setting | Part D | `figures/narfm/grid_*.png` |

Sections 0 to 4 of the notebook are the course's starter, by Qingsong Wang.

## Repository structure
| Path | Contents |
|---|---|
| `notebooks/` | `cifar10_edm_lab.ipynb` (EDM and CFG on CIFAR-10), `guidance_mnist.ipynb` (MNIST guidance lab), `mnist_cfg_train.ipynb` (MNIST CFG network trained from scratch), `part2_mnist.ipynb` (an earlier course lab, not used in the report), `narfm_cifar10_replication.ipynb` (NA-RFM extension, run in Colab) |
| `figures/`, `results/` | Saved figures and numbers used in the report; the NA-RFM ones are in `narfm/` subfolders |
| `NOTES.md` | Answers to the notebook questions and predictions |
| `run.py` | Build script |
| `requirements.txt`, `environment.yml`, `Dockerfile` | Software environment |

## AI Contribution
AI was used to help generate code to save figures directly from the notebook into the figures folder along with creating the "Reproducing each figure and table" portion of the README. AI was also used to help create mnist_cfg_train.ipynb. AI was also used to help write `run.py`, `requirements.txt`, `environment.yml` and the `Dockerfile`. For the NA-RFM extension, AI helped write section 5 of the notebook and its README section. AI was also used to help some parts of the report read more concise but all ideas and concepts were given by me.
