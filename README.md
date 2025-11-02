# Deepfake Detection and Prevention

A small research/utility project for detecting and preventing deepfakes. The repository contains training, prediction, and a small app to run inference. This README gives a quick overview, setup, and usage instructions.

## Repository structure

Code/
- app.py        # small app (web or CLI) to run inference or demo
- predict.py    # script to run prediction on image(s) or video(s)
- train.py      # training script to train models on dataset(s)

## Requirements

- Python 3.8+ recommended
- Typical ML dependencies used by this project (examples):
  - numpy, pandas
  - opencv-python
  - torch, torchvision (if using PyTorch)
  - scikit-learn
  - tqdm

This project doesn't include an exhaustive `requirements.txt`. If one exists in the repo root, install from it; otherwise, install the packages your workflow requires.

## Setup (Windows PowerShell)

1. Create a virtual environment and activate it:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies (if `requirements.txt` exists):

```powershell
pip install -r requirements.txt
```

If there's no `requirements.txt`, install the packages you need, for example:

```powershell
pip install numpy pandas opencv-python torch torchvision scikit-learn tqdm
```

## Usage

1. Train a model

```powershell
python Code\train.py
```

Optional flags or config may be available in `train.py` — check the script for CLI arguments or configuration variables (dataset path, epochs, batch size, output model path).

2. Run prediction on a single file or a folder

```powershell
python Code\predict.py --input path\to\image_or_video
```

Check `predict.py` for supported arguments (model path, device, threshold, output path).

3. Run the app (demo / API)

```powershell
python Code\app.py
```

The app may start a small web server or CLI UI. Inspect `app.py` for details and configurable ports.

## Notes and assumptions

- The README is intentionally minimal. The project scripts live in the `Code/` folder. Adjust any paths or configurations inside those scripts before running.
- If you want, I can generate a `requirements.txt` by inspecting imports in the code, or add examples for running training and prediction with common flags.

## Contributing

PRs and issues are welcome. When opening a PR, include: what you changed, why, and any small test or example demonstrating the change.

## License

Specify a license file in the repo (e.g., `LICENSE`). If none exists, add one (MIT/Apache-2.0) or tell me which license you prefer and I can add it.

## Contact

Owner: yashmahto


