import argparse

import pandas as pd

from rdkit import Chem
from rdkit import rdBase
from rdkit.Chem import AllChem

import numpy as np

from joblib import dump, load                                # PATCH
from sklearn.ensemble import ExtraTreesClassifier            # PATCH
import sklearn

rdBase.DisableLog('rdApp.error')

def myargs():
    parser = argparse.ArgumentParser()                                              
    parser.add_argument('--mode', required=True, choices=['train', 'test'])  # PATCH
    parser.add_argument('--trainfile', required=False,                   # PATCH
                        help='deeppk train csv, --mode train')
    parser.add_argument('--testfile', required=False,                    # PATCH
                        help='deeppk test csv, --mode test')
    parser.add_argument('--modelfile', required=True,                    # PATCH
                        help='model written by --mode train, read by --mode test')
    parser.add_argument('--seed', required=False, type=int,              # PATCH
                        help='seed for the forest, --mode train')
    parser.add_argument('--outputfile', required=False, default='./results.csv',
                        help='output file to save the result')
    args = parser.parse_args()
    return args

def load_data(filename, with_label=False):                       # PATCH
    """
    Loading data from .smi file. And generating Morgan's fingerprints and labels 
    for the smiles data.
    Input: filename -> path to the .smi file in the format of SmilesString\tCompoundName\tLabel
    Output: two arrays X -> fingerprints, y -> labels
    """
    # PATCH: deeppk csv, not .smi. usecols is the leakage guard: with_label is
    # False for the test split, so its label column is never even parsed.
    cols = ['smiles_standarized', 'label'] if with_label else ['smiles_standarized']
    df = pd.read_csv(filename, usecols=cols)
    smiles_list = df['smiles_standarized'].tolist()
    mols = [Chem.MolFromSmiles(x) for x in smiles_list]
    X = []
    cnt = 0
    for mol in mols:
        if mol is None:
            # PATCH: was `continue`, which drops a row from X while smiles_list
            # keeps it, silently misaligning predictions with labels.
            raise SystemExit('cannot parse SMILES {}'.format(smiles_list[cnt]))
        mol = Chem.AddHs(mol)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
        fp_string = fp.ToBitString()
        tmpX = np.array(list(fp_string),dtype=float)
        X.append(tmpX)
        cnt += 1
    X = np.array(X)
    y = df['label'].astype(int).values if with_label else None       # PATCH
    return X, smiles_list, y

def train(opt):
    # PATCH: fit on the train split. Hyperparameters are upstream's own, quoted
    # in README.md as the best setup. Stock defaults, seed is the only knob.
    X, _, y = load_data(opt.trainfile, with_label=True)
    print('...fitting', sklearn.__version__, 'seed', opt.seed, X.shape)
    clf = ExtraTreesClassifier(n_estimators=550, min_samples_split=16,
                               min_samples_leaf=3, max_features=10,
                               random_state=opt.seed)
    clf.fit(X, y)
    dump(clf, opt.modelfile)
    print('...saved', opt.modelfile)

def predict(opt):
    clf = load(opt.modelfile)
    Xt, smiles_list, _ = load_data(opt.testfile)
    print('...starts prediction')
    tox_score = clf.predict_proba(Xt)[:, 1]
    print('...prediction done!')
    df = pd.DataFrame({'smiles_standarized': smiles_list, 'label': tox_score})
    df.to_csv(opt.outputfile, index=False)

if __name__ == "__main__":
    opt = myargs()
    if opt.mode == 'train':          # PATCH
        train(opt)
    else:
        predict(opt)