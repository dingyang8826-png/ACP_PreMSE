# ACP-PreMSE

ACP-PreMSE classifies peptide sequences using frozen ESM2-35M embeddings, a width-5 CNN with masked max pooling and three-segment amino acid composition. This release contains the five trained classifiers for the AAC model (C3). No retraining is required for prediction. Scores are research outputs and do not establish experimental activity or safety.

## Install on CPU

Download and extract this repository or run the following commands. Run all subsequent commands from the repository root, using Python 3.10 in a fresh environment.

~~~sh
git clone https://github.com/dingyang8826-png/ACP_PreMSE.git
cd ACP_PreMSE
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

The first prediction or training run needs internet access to obtain [ESM2-35M](https://huggingface.co/facebook/esm2_t12_35M_UR50D/tree/6fbf070e65b0b7291e7bbcd451118c216cff79d8) at the revision in [config.json](config.json). For cached weights add `--offline`, or use `--model-dir PATH` with a local snapshot of that revision. Unused lm_head weights are expected when loading the encoder.

## Predict from FASTA

~~~sh
python Code/predict.py --input example.fasta --out runs/example.csv
~~~

Replace example.fasta with your own unlabelled FASTA. Use a nonempty header per record and 5 to 50 canonical amino acids per sequence. Multiline records and lowercase letters are supported. Invalid sequences stop prediction with a header line number. No sequence is truncated. Input order and full headers are preserved. Use a new output path on every run.

The CSV gives id, probability and prediction. Each file in [weights](weights) contains one trained network and its 60 AAC means and scales. Seeds 42 through 46 contribute equal weights. The reported score is the mean of the five sigmoid probabilities. Scores at or above 0.5 give class 1 (predicted ACP), otherwise class 0. Features are held in memory, so split large files into smaller batches if needed.

## Data and validation

The four original FASTAs are included under [data](data). Source: [Bian et al., ACP-ML](https://pubmed.ncbi.nlm.nih.gov/38301519/) and the [source data revision](https://github.com/zixuan-su/ACP-ML/tree/27b41a77ccb005267b5979053828ec3552f98de9/datasets). The upstream Test_1 files are named Test here. Third-party rights remain with the original providers.

| File | Label | Raw | Retained |
|---|---:|---:|---:|
| Train_P.fasta | 1 | 487 | 453 |
| Train_N.fasta | 0 | 1479 | 1331 |
| Test_P.fasta | 1 | 135 | 121 |
| Test_N.fasta | 0 | 360 | 328 |

~~~sh
python Code/prepare.py --benchmark --out prepared
python Code/predict.py --input prepared/benchmark.fasta --out runs/benchmark.csv
python Code/check.py prepared/benchmark.csv runs/benchmark.csv
~~~

The [prepared tables](reference) include sequence IDs, sequences, labels and source indices. The development CSV also gives the validation fold. Matching FASTAs use the same IDs. excluded.csv records removals. Cleaning normalizes case, keeps canonical sequences of length 5–50 and removes within-file sequence duplicates. Use unique headers within each file. Conflicting retained labels and exact train/test overlap fail validation in benchmark preparation.

Only Train records enter StratifiedGroupKFold (five folds, shuffled with seed 42). Global alignment uses BLOSUM62 with gap opening −10 and extension −0.5. Pairs with identity of at least 80% including gap columns in the denominator and coverage of at least 80% on both sequences form edges. Connected components stay together. The original audit found 45 cross-set pairs meeting this criterion, with no exact duplicates. ACP135 is a previously examined historical benchmark. Its C3 evaluation followed the original baseline freeze and does not establish independent generalization.

Expected on 449 retained records: TN 323, FP 5, FN 23, TP 98, accuracy 93.8%, MCC 0.839. The check compares IDs and confusion counts. Minor score differences may occur across CPU builds.

## Retrain or use your own labelled data

~~~sh
python Code/train.py --mode cv --out runs/cv
python Code/train.py --mode full --out runs/full
python Code/predict.py --weights runs/full --input example.fasta --out runs/retrained.csv
~~~

Training reads only the two Train files and repeats preparation internally. CV writes folds.csv, validation scores and per-fold checkpoints. Scaling and class weights use each training partition only. Validation MCC selects checkpoints with loss as the tie-breaker. Full training uses 17, 11, 11, 18 and 11 epochs for seeds 42–46, respectively, from the original development runs. Use all five full checkpoints for prediction.

For new labelled data place Train_P.fasta and Train_N.fasta in my_data. The same filtering and grouping rules apply. The splitter tries three folds if five cannot retain at least ten examples per class per validation fold, and fails if neither passes. Reassess the original training schedule on new data.

~~~sh
python Code/prepare.py --data my_data --out runs/my_tables
python Code/train.py --data my_data --mode cv --out runs/my_cv
python Code/train.py --data my_data --mode full --out runs/my_full
~~~

For optional held-out data add Test_P.fasta and Test_N.fasta to my_data and include --benchmark in the preparation command. Use the resulting benchmark.fasta for inference. The supplied check script is specific to the historical ACP135 counts.
