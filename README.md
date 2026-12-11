# ACP-PreMSE training

This release trains the C3 model for anticancer peptide classification. It uses a frozen ESM2-35M encoder, a width-5 convolution with 96 channels, masked global max pooling and a three-segment amino acid composition branch.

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

## Training

```shell
python train.py --out runs/full
python train.py --mode cv --out runs/cv
```

Each invocation extracts the last-layer residue embeddings once into CPU memory using the pinned ESM2-35M revision in `config.json`. The first run requires access to the model on Hugging Face or a local snapshot. For an offline run, append `--offline` for an already cached revision or `--model-dir PATH_TO_35M_SNAPSHOT` for the corresponding local model directory. Allow about 164 MiB for the embeddings alone, plus memory for ESM2, its activations and the training head.

Both modes compute residue frequencies in three contiguous, approximately equal-length segments and project the standardized 60 features to 32 dimensions. The training partition supplies the AAC means, population standard deviations and positive class weight. Each checkpoint stores the classifier parameters, AAC scaler, training seed, selected epoch and configuration. Frozen encoder weights come from the pinned upstream model.

Full training uses all retained Train sequences. Seeds 42–46 run for 17, 11, 11, 18 and 11 epochs respectively, using the historical C3 fold-based epoch choices. For a single member, add `--seed 42`. The original ensemble takes the arithmetic mean of the five sigmoid probabilities and uses a 0.5 decision threshold.

Cross-validation reconstructs similarity groups on Train using global alignment (BLOSUM62, gap open −10, extension −0.5), identity ≥0.80 and coverage ≥0.80 on both sequences. Stratified grouped folds use seed 42 across all training seeds. Checkpoints are selected by validation MCC with validation loss as the tie-breaker, up to 80 epochs with patience 12. The run directory contains the fold mapping, validation predictions and fitted members. Choose a new output directory for each invocation.
