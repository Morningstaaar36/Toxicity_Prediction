# Reproduce the SACA-Tox baseline benchmarks

This folder documents the six baseline methods evaluated against SACA-Tox. It includes the adapted eToxPred, Chemprop, and SCAGE code and a shared prediction scorer. For hERGAT, MolToxPred, and ToxinPredictor, it provides upstream links and the benchmark protocol. The commands for the bundled methods use the published DeepPK splits under `data/dataset_deep_pk/` and save results under `baseline_runs/`.

## Upstream implementations

| Baseline | Source | Code supplied here |
| --- | --- | --- |
| eToxPred | [Pu et al. (2019), eToxPred](https://github.com/pulimeng/eToxPred), updated implementation | `etoxpred/LICENSE` (GPLv3) |
| MolToxPred | [Setiya et al. (2024), MolToxPred](https://github.com/bioinformatics-cdac/MolToxPred) | Upstream link and benchmark protocol |
| ToxinPredictor (ToxinPred in Table 2) | [Goel et al. (2025), ToxinPredictor](https://github.com/cosylabiiit/ToxinPredictor) | Upstream link and benchmark protocol |
| Chemprop | [Heid et al. (2024), Chemprop](https://github.com/chemprop/chemprop), v1.7.1 | `chemprop/chemprop-v1/LICENSE.txt` (MIT) |
| SCAGE | [Qiao et al. (2025), SCAGE](https://github.com/KazeDog/scage) | `scage/SCAGE-master/LICENSE` (MIT) |
| hERGAT | [Lee and Yoo (2025), hERGAT](https://github.com/DOHYEON7222/hERGAT) | Upstream link and benchmark protocol |

The upstream repositories for hERGAT, MolToxPred, and ToxinPredictor do not declare a software license. The linked upstream code provides the original methods. The protocol below documents the benchmark-specific adaptations that were used for the reported runs.

## Set up the environments

Use separate environments for the toolchains. The commands below are intended for Linux. Use a writable checkout for SCAGE's compiled extension.

- **eToxPred.** Install RDKit, NumPy, pandas, scikit-learn and joblib. See `etoxpred/requirements.txt` for the historical upstream package versions. Its original release targets Python 3.7.
- **Chemprop.** In a Python 3.8 environment, run `python -B -m pip install -e baselines/chemprop/chemprop-v1`.
- **SCAGE.** Start with `baselines/scage/SCAGE-master/environment.yml` (environment name `loong`). Install a C compiler and the additional imports `cython<3`, `future`, `ipython`, `lmdb` and `pubchempy`, then build the extension from the SCAGE directory with `(cd data_process && python -B setup.py build_ext --inplace)`. Use a GPU-compatible PyTorch environment.

### SCAGE pretrained weights

SCAGE fine-tunes its upstream pretrained weights. The five other baselines fit fresh models. Retrieve `weights/pretrain/pretrain.pth` from the [SCAGE upstream repository](https://github.com/KazeDog/scage), copy it to the matching location, and check its SHA-256 before use.

```bash
SCAGE_SOURCE="$(mktemp -d)"
git clone --depth 1 https://github.com/KazeDog/scage.git "$SCAGE_SOURCE"
mkdir -p baselines/scage/SCAGE-master/weights/pretrain
cp "$SCAGE_SOURCE/weights/pretrain/pretrain.pth" baselines/scage/SCAGE-master/weights/pretrain/
sha256sum --check <<'EOF'
0f63f10540e0e058241891c25b25c4b2aa8f9e008172cc76a0b114fa4b133603  baselines/scage/SCAGE-master/weights/pretrain/pretrain.pth
EOF
```

The reference binary is 77,897,562 bytes. The checksum identifies the benchmark copy independently of the current upstream branch.

## Run training and held-out evaluation

Run from the repository root. The example endpoint is `herg`. The other folder names are `ames`, `biodegradation`, `eye_corrosion`, `eye_irritation` and `sr_p53`. Run each supported method with seeds `300 400 500 600 700`. Use the matching environment for each block.

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1
B="$PWD/baselines"
DATA_ROOT="$PWD/data/dataset_deep_pk"
ENDPOINT=herg
SEED=300
OUT="$PWD/baseline_runs/deeppk/$ENDPOINT"
TRAIN="$DATA_ROOT/$ENDPOINT/${ENDPOINT}_train.csv"
VAL="$DATA_ROOT/$ENDPOINT/${ENDPOINT}_val.csv"
TEST="$DATA_ROOT/$ENDPOINT/${ENDPOINT}_test.csv"
for name in etoxpred chemprop scage; do
  mkdir -p "$OUT/$name"
done
```

**eToxPred.** Extra Trees with 550 trees, a minimum split size of 16, a minimum leaf size of 3, and `max_features` set to 10. The inputs are radius-2, 1,024-bit Morgan fingerprints with explicit hydrogens.

```bash
R="$OUT/etoxpred"
python -B "$B/etoxpred/etoxpred_predict.py" --mode train --trainfile "$TRAIN" \
  --modelfile "$R/model_seed$SEED.joblib" --seed "$SEED"
python -B "$B/etoxpred/etoxpred_predict.py" --mode test --testfile "$TEST" \
  --modelfile "$R/model_seed$SEED.joblib" --outputfile "$R/test_preds_seed$SEED.csv"
```

**Chemprop.** Supply the existing validation file for model selection and set `--split_sizes 1 0 0` to use the entire training file. Use `label` as the sole prediction target.

```bash
R="$OUT/chemprop/seed$SEED"
mkdir -p "$R"
python -B "$B/chemprop/chemprop-v1/train.py" --data_path "$TRAIN" \
  --separate_val_path "$VAL" --split_sizes 1 0 0 --smiles_columns smiles_standarized \
  --target_columns label --dataset_type classification --metric auc \
  --extra_metrics prc-auc mcc f1 accuracy --class_balance --epochs 30 \
  --seed "$SEED" --pytorch_seed "$SEED" --save_dir "$R"
python -B "$B/chemprop/chemprop-v1/predict.py" --test_path "$TEST" \
  --smiles_columns smiles_standarized --checkpoint_dir "$R" --preds_path "$R/test_preds.csv"
```

**SCAGE.** Fine-tune from `pretrain.pth` and select on validation. Defaults include 100 epochs, batch size 32, learning rate `5e-5`, weight decay `1e-4`, dropout 0.1 and patience 10.

```bash
R="$OUT/scage"
(
  cd "$B/scage/SCAGE-master"
  python -B prepare_data_v3.py --task "$ENDPOINT" --deeppk_root "$DATA_ROOT" \
    --datatarget "$R/features" --splits train val
  python -B finetune_mpp_v3.py --task "$ENDPOINT" --seed "$SEED" \
    --dataroot "$R/features" --model_save_path "$R/checkpoints" --ckpt pretrain
  python -B prepare_data_v3.py --task "$ENDPOINT" --deeppk_root "$DATA_ROOT" \
    --datatarget "$R/features" --splits test
  python -B evaluate_mpp_v3.py --task "$ENDPOINT" --seed "$SEED" \
    --dataroot "$R/features" --model_save_path "$R/checkpoints" --results_dir "$R"
)
```

### Score a held-out run

Pass the split CSV and the method's prediction CSV. Use `--prob-col label` for eToxPred, MolToxPred, ToxinPredictor and Chemprop (the default). Add `--strict-threshold` for the Chemprop native decision rule. Use `--prob-col prob --pred-col pred` for hERGAT and SCAGE. The scorer checks SMILES alignment and computes the benchmark metrics using the shared evaluation helper. Average the five seed scores and use population SD to match the table.

```bash
python -B "$B/score_predictions.py" "$TEST" "$OUT/etoxpred/test_preds_seed$SEED.csv"
```

## Benchmark protocol for upstream methods

Use the same published DeepPK partitions and seeds (300, 400, 500, 600, and 700). The upstream packages have their own interfaces and defaults. The following settings describe the adaptations used for this benchmark.

| Method | Benchmark adaptation | Endpoint coverage |
| --- | --- | --- |
| hERGAT | Fit feature scaling on the training partition and select the checkpoint using validation AUPRC. Use up to 100 epochs, patience 10, batch size 64, learning rate `1e-5`, and weight decay `0.0074`. Reuse the checkpoint and fitted scaler on the test partition and export the positive-class score and the decision at 0.5. | All except `sr_p53` |
| MolToxPred | Retain its PaDEL/RDKit feature pipeline and selected feature columns. Refit the scaler and stacked classifier on each endpoint's training partition, then reload those fitted objects to score the held-out test partition. Use the feature lists and PaDEL definitions from the upstream package. | All except `sr_p53` |
| ToxinPredictor | Generate PaDEL and RDKit features, fit preprocessing and feature selection on the training partition, and train the probability-enabled SVM. Reapply the fitted transformations and model to the held-out test partition. | All except `ames` and `sr_p53` |

To use the shared scorer with predictions from a separate checkout, export the original `smiles_standarized` strings in the same order as the DeepPK test file, with a positive-class probability in `prob`. Pass `--prob-col prob` and, if the file also contains the model's binary decisions in `pred`, pass `--pred-col pred`.
