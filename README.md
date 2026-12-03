# DSC 180A · D32 — EDM on CIFAR-10 and CFG on MNIST

Quarter 1 project reproducing parts of EDM (Karras et al., NeurIPS 2022,
https://arxiv.org/abs/2206.00364, code: https://github.com/NVlabs/edm), with classifier-free guidance (CFG)
on CIFAR-10 and MNIST.

## Setup
You need an NVIDIA GPU (I used a UCSD DataHub server with 1 GPU, `scipy-ml-notebook`). Pick one of the three options.

    git clone https://github.com/andrewyounucsd/dsc180a-edm-checkpoint.git
    cd dsc180a-edm-checkpoint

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
| Full EDM run on all 50,000 images: loss and FID across snapshots | `python run.py full_run`, then `cifar10_edm_lab.ipynb`, "Encouraged: an actual training run" (EDM `train.py`, ~1.5 h, 0.55M images) | `figures/full_run.png`, `results/full_run.json` |

## Repository structure
| Path | Contents |
|---|---|
| `notebooks/` | `cifar10_edm_lab.ipynb` (EDM and CFG on CIFAR-10), `guidance_mnist.ipynb` (MNIST guidance lab), `mnist_cfg_train.ipynb` (MNIST CFG network trained from scratch), `part2_mnist.ipynb` (an earlier course lab, not used in the report) |
| `figures/`, `results/` | Saved figures and numbers used in the report |
| `NOTES.md` | Answers to the notebook questions and predictions |
| `run.py` | Build script |
| `requirements.txt`, `environment.yml`, `Dockerfile` | Software environment |

## AI Contribution
AI was used to help generate code to save figures directly from the notebook into the figures folder along with creating the "Reproducing each figure and table" portion of the README. AI was also used to help create mnist_cfg_train.ipynb. AI was also used to help write `run.py`, `requirements.txt`, `environment.yml` and the `Dockerfile`. AI was also used to help some parts of the report read more concise but all ideas and concepts were given by me.