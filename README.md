# MIGI

Multi-scale Graph Interaction Network for Whole Slide Image Classification

## Project Structure

```
core/
├── main_laMerge.py                   # Main entry (5-fold cross validation)
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
├── yamls/
│   └── la_patch.yaml                 # Configuration file
├── utils/
│   ├── par.py                        # Parameter structure conversion utilities
│   └── func.py                       # Utility functions (loss calculation, weight update, etc.)
├── datasets/
│   ├── new_datasets.py               # PyTorch Dataset class (pt file format)
│   └── datasets_old.py               # Original Dataset class (image file format)
├── model/
│   ├── ResNet_fullAtten_laMerge.py   # MIGI main model
│   └── ResMLP_fullAtten_laMerge2.py  # ResMLP feature extractor
└── model_0112_patchWeight/
    └── ResMLP_patch_weight2.py       # Multi-scale interaction network module
```

## Requirements

Install dependencies using pip:

```bash
pip install -r requirements.txt
```

## Configuration

The configuration file is located at `yamls/la_patch.yaml`. Key parameters:

| Parameter | Description | Default |
|-----------|-------------|---------|
| seed | Random seed | 42 |
| batch_size | Batch size | 32 |
| num_workers | Number of data loading threads | 4 |
| learning_rate1 | Upstream learning rate | 0.0001 |
| learning_rate2 | Downstream learning rate | 0.0001 |
| Lambda | Loss weight coefficient | 5 |
| num_epoch | Number of training epochs | 25 |
| CUDA_VISIBLE_DEVICES | GPU device | '0' |
| split_id | Cross validation fold | 0 |
| split_dir | Dataset split directory | 'csv/Camelyon16/split/811' |
| cp_loss | Whether to use cell-patch loss | 1 |

## Dataset Preparation

### Dataset Structure

The dataset uses bag-level segmentation for WSI (Whole Slide Image):

```
csv/
└── Camelyon16/
    ├── split/
    │   └── 811/
    │       └── {split_id}/
    │           ├── case_train.csv    # Training set labels
    │           ├── case_val.csv      # Validation set labels
    │           └── case_test.csv     # Test set labels
    └── bags/                         # Bag pt file directory
        └── {wsi_name}/
            └── {bag_id}.pt           # Single bag data (1024x1024 image)
```

### CSV File Format

Each CSV file contains the following columns:
- `wsi`: WSI file path
- `bag_id`: Bag ID
- `type`: Class label (0 or 1)

## Training

```bash
python main.py
```

During training, the following will be saved automatically:
- Training log: `run/test_time/{output_dir2}/log.txt`
- Model weights: `run/test_time/{output_dir2}/checkpoint.pth`
- Per-epoch weights: `run/test_time/{output_dir2}/cp_{epoch}.pth`

## Validation

Set `val: 1` in the configuration file to enable validation mode, which loads the best model weights for testing.