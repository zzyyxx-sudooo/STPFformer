# STPFformer

Reference implementation of **STPFformer**, a spatio-temporal patch Transformer for
long-term prediction of millet quality indicators under different storage conditions.

A 30-day window of three quality indicators (fatty acid value, MDA content, amylose
content) is split into patches, encoded by a Transformer, and projected into three
variable tokens. A conditioning signal (storage method embedding, temperature and
moisture) is injected into the cross-attention query, and the fused latent is decoded
into the next 7 days for each indicator.

## Repository contents

| File | Description |
| --- | --- |
| `model.py` | Architecture and hyperparameters (`Cfg`): patch embedding, conditional cross-attention, spatio-temporal fusion, prediction head. |
| `inference.py` | Loads the five seed checkpoints, rebuilds the train/val/test split and reports per-seed and mean ± std MSE / MAE / RMSE. |
| `stpf_weights_seed{3,17,53,83,90}.pth` | Checkpoints of the five seeds (47 tensors, 3.2M parameters each). |

The training script is not included in this repository.

## Environment

Python 3.10+ and PyTorch 2.x.

```bash
pip install torch numpy pandas scikit-learn
```

A GPU is used automatically when available.

## Data

`millet.csv` holds the normalized time series of 27 storage conditions (3 storage
methods × temperature × moisture), 180 days each, 4860 rows:

```
storage_method, temperature, moisture_content, storage_days,
fatty_acid_value, mda_content, amylose_content
```

The dataset is hosted on Hugging Face:

```
https://huggingface.co/datasets/zzyyxx-sudooo/STPFformer-data
```

Download it and put `millet.csv` next to `inference.py`:

```bash
hf download zzyyxx-sudooo/STPFformer-data millet.csv --repo-type dataset --local-dir .
```

## Usage

```bash
python inference.py
```

The script rebuilds the condition-wise 60 / 20 / 20 split (shuffled with a fixed seed,
so that all 180 days of a condition stay in the same split) and prints the metrics of
each seed together with their mean and standard deviation.

## Citation

If you use this code, please cite the corresponding paper on STPFformer-based millet
quality assessment under storage environments.
