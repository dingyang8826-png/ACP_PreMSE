# ACP-PreMSE

This repository provides the training code for the optimal ACP-PreMSE model selected for this release. The model classifies anticancer peptides from amino acid sequences using a frozen ESM2-35M encoder, a width-5 convolution with 96 channels, masked global max pooling, and a three-segment amino acid composition branch.

## CPU environment

Run the commands from the directory containing `train.py`. Use Python 3.10 (the reference environment used Python 3.10.20). In a fresh environment on Windows or Linux:

```shell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The original Windows environment used PyTorch 2.5.1+cu121 for CPU execution. Exact floating-point results may vary with the PyTorch build and CPU backend.

## Data

Download the four original FASTA files into `data/` from the [version used for training](https://github.com/zixuan-su/ACP-ML/tree/27b41a77ccb005267b5979053828ec3552f98de9/datasets). From the repository root, run:

```shell
python -c "from pathlib import Path; from urllib.request import urlretrieve; d=Path('data'); d.mkdir(exist_ok=True); base='https://raw.githubusercontent.com/zixuan-su/ACP-ML/27b41a77ccb005267b5979053828ec3552f98de9/datasets/'; [urlretrieve(base+n,d/n) for n in ('Train_P.fasta','Train_N.fasta','Test_1_P.fasta','Test_1_N.fasta') if not (d/n).exists()]"
```

The four FASTA files under `data/` originate from the benchmark described by Bian et al., [ACP-ML](https://pubmed.ncbi.nlm.nih.gov/38301519/). The raw training files contain 487 positive and 1,479 negative sequences. The ACP135 files (`Test_1_P.fasta` and `Test_1_N.fasta`) contain 135 positive and 360 negative sequences. Third-party data rights are governed by the original source.

Both training modes open only `Train_P.fasta` and `Train_N.fasta`. They derive the label from the input file, normalize case, retain lengths 5–50 and canonical residues, filter within-file duplicates and reject retained cross-class duplicates. This yields 453 positive and 1,331 negative training sequences. Use `--data DIRECTORY` to supply these two files from another directory.

