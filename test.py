import os
import torch
import numpy as np
import random
import logging
import time
from absl import flags
from torch.utils import tensorboard
from torch_geometric.loader import DataLoader, DenseDataLoader
import pickle
from rdkit import RDLogger, Chem
from moses.metrics.metrics import get_all_metrics

from models import dfdm
import losses
import sampling
from models import utils as mutils
from models.ema import ExponentialMovingAverage
import datasets
from evaluation import get_FCDMetric, get_nspdk_eval
import sde_lib
import visualize
from utils import *

FLAGS = flags.FLAGS

def set_random_seed(config):
    seed = config.seed
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    from configs.vp_zinc_dfdm import get_config
    config = get_config()
    set_random_seed(config)

    train_ds, _, test_ds, n_node_pmf = datasets.get_dataset(config)
    n_node_pmf = torch.from_numpy(n_node_pmf).to(config.device)

    pkl_file_path = 'path/to/your/molecules.pkl'
    try:
        with open(pkl_file_path, 'rb') as f:
            molecules = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: The file {pkl_file_path} was not found.")
        return
    except Exception as e:
        print(f"An error occurred while loading the file: {e}")
        return

    smile_list = []
    for mol in molecules:
        if mol is not None:
            try:
                smiles = Chem.MolToSmiles(mol)
                smile_list.append(smiles)
            except:
                continue

    try:
        scores = get_all_metrics(gen=smile_list, k=len(smile_list), device=config.device, n_jobs=8,
                                 test=test_ds.sub_smiles, train=train_ds.sub_smiles)
        print(scores)
    except Exception as e:
        print(f"An error occurred during evaluation: {e}")


if __name__ == "__main__":
    main()
