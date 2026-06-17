"""Training and evaluation routines for DFDM."""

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
from moses.metrics.metrics import get_all_metrics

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


def mol_sde_train(config, workdir):
    RDLogger.DisableLog('rdApp.error')
    RDLogger.DisableLog('rdApp.warning')

    sample_dir = os.path.join(workdir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    tb_dir = os.path.join(workdir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    writer = tensorboard.SummaryWriter(tb_dir)

    score_model = mutils.create_model(config)
    if torch.cuda.device_count() > 1 and not isinstance(score_model, torch.nn.DataParallel):
        score_model = torch.nn.DataParallel(score_model)
    score_model = score_model.to(config.device)

    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    optimizer = losses.get_optimizer(config, score_model.parameters())
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)

    checkpoint_dir = os.path.join(workdir, "checkpoints")
    checkpoint_meta_dir = os.path.join(workdir, "checkpoints-meta", "checkpoint.pth")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_meta_dir), exist_ok=True)
    state = restore_checkpoint(checkpoint_meta_dir, state, config.device)
    initial_step = int(state['step'])

    train_ds, eval_ds, test_ds, n_node_pmf = datasets.get_dataset(config)
    train_loader = DenseDataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)
    eval_loader = DenseDataLoader(eval_ds, batch_size=config.training.eval_batch_size, shuffle=False)
    test_loader = DenseDataLoader(test_ds, batch_size=config.training.eval_batch_size, shuffle=False)
    n_node_pmf = torch.from_numpy(n_node_pmf).to(config.device)

    train_iter = iter(train_loader)
    scaler = datasets.get_data_scaler(config)
    inverse_scaler = datasets.get_data_inverse_scaler(config)

    if config.training.sde.lower() == 'vpsde':
        atom_sde = sde_lib.VPSDE(beta_min=config.model.node_beta_min, beta_max=config.model.node_beta_max,
                                 N=config.model.num_scales)
        bond_sde = sde_lib.VPSDE(beta_min=config.model.edge_beta_min, beta_max=config.model.edge_beta_max,
                                 N=config.model.num_scales)
        sampling_eps = 1e-3
    else:
        raise NotImplementedError(f"SDE {config.training.sde} unknown.")

    optimize_fn = losses.optimization_manager(config)
    continuous = config.training.continuous
    reduce_mean = config.training.reduce_mean
    likelihood_weighting = config.training.likelihood_weighting
    train_step_fn = losses.get_step_fn((atom_sde, bond_sde), train=True, optimize_fn=optimize_fn,
                                       reduce_mean=reduce_mean, continuous=continuous,
                                       likelihood_weighting=likelihood_weighting)
    eval_step_fn = losses.get_step_fn((atom_sde, bond_sde), train=False, optimize_fn=optimize_fn,
                                      reduce_mean=reduce_mean, continuous=continuous,
                                      likelihood_weighting=likelihood_weighting)

    test_FCDMetric = get_FCDMetric(test_ds.sub_smiles, device=config.device)
    eval_FCDMetric = get_FCDMetric(eval_ds.sub_smiles, device=config.device)

    if config.training.snapshot_sampling:
        sampling_atom_shape = (config.training.eval_batch_size, config.data.max_node, config.data.atom_channels)
        sampling_bond_shape = (config.training.eval_batch_size, config.data.bond_channels,
                               config.data.max_node, config.data.max_node)
        sampling_fn = sampling.get_mol_sampling_fn(config, atom_sde, bond_sde, sampling_atom_shape, sampling_bond_shape,
                                                   inverse_scaler, sampling_eps)

    fusion_strategy = config.fusion.strategy if hasattr(config, 'fusion') else 'none'
    logging.info("=" * 80)
    logging.info(f"Starting training loop at step {initial_step}")
    logging.info(f"Fusion Strategy: {fusion_strategy}")
    logging.info(f"Number of GPUs: {torch.cuda.device_count()}")
    logging.info("=" * 80)

    num_train_steps = config.training.n_iters
    for step in range(initial_step, num_train_steps + 1):
        try:
            graphs = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            graphs = next(train_iter)

        batch = dense_mol(graphs, scaler, config.data.dequantization)
        loss = train_step_fn(state, batch)
        
        if step % config.training.log_freq == 0:
            log_msg = f"step: {step}, training_loss: %.5e, fusion_strategy: {fusion_strategy}" % (loss.item(),)
            
            model_module = state['model'].module if hasattr(state['model'], 'module') else state['model']
            fusion_metrics = model_module.fusion_metrics if hasattr(model_module, 'fusion_metrics') else None

            w_s_mean = None
            w_s_std = None
            w_s_max = None
            w_s_min = None
            w_f_mean = None
            w_f_std = None
            w_f_max = None
            w_f_min = None
            log_snr_mean = None
            gamma = None
            delta = None

            if fusion_metrics is not None and len(fusion_metrics['w_s_mean']) > 0:
                w_s_list = fusion_metrics.get('w_s_mean', [])
                w_f_list = fusion_metrics.get('w_f_mean', [])
                log_snr_list = fusion_metrics.get('log_snr_mean', [])

                if len(w_s_list) > 0 and len(w_f_list) > 0:
                    all_w_s = torch.cat(w_s_list)
                    all_w_f = torch.cat(w_f_list)
                    log_snr_mean = np.mean(log_snr_list) if len(log_snr_list) > 0 else 0.0

                    w_s_mean = all_w_s.mean().item()
                    w_s_std = all_w_s.std().item()
                    w_s_max = all_w_s.max().item()
                    w_s_min = all_w_s.min().item()
                    w_f_mean = all_w_f.mean().item()
                    w_f_std = all_w_f.std().item()
                    w_f_max = all_w_f.max().item()
                    w_f_min = all_w_f.min().item()

                if fusion_strategy == "sigmoid":
                    fusion_layers = [m for m in model_module.modules() if hasattr(m, 'dynamic_fusion') and m.dynamic_fusion is not None]
                    if fusion_layers:
                        gamma = fusion_layers[0].dynamic_fusion.gamma.detach().cpu().item()
                        delta = fusion_layers[0].dynamic_fusion.delta.detach().cpu().item()

            if fusion_strategy == "sigmoid" and w_s_mean is not None:
                log_msg += f"\n  === Sigmoid fusion weights (step {step}) ==="
                log_msg += f"\n    w_s (spatial weight):"
                log_msg += f"\n      mean: {w_s_mean:.4f}, std: {w_s_std:.4f}, max: {w_s_max:.4f}, min: {w_s_min:.4f}"
                log_msg += f"\n    w_f (spectral weight):"
                log_msg += f"\n      mean: {w_f_mean:.4f}, std: {w_f_std:.4f}, max: {w_f_max:.4f}, min: {w_f_min:.4f}"
                log_msg += f"\n    log_SNR mean: {log_snr_mean:.4f}"
                if gamma is not None and delta is not None:
                    log_msg += f"\n    Sigmoid parameters: gamma={gamma:.4f}, delta={delta:.4f}"
                if 'all_w_s' in locals():
                    log_msg += f"\n    first 10 w_s values: {all_w_s[:10].numpy()}"
            elif fusion_strategy == "fixed":
                log_msg += f", w_s_mean: {w_s_mean:.4f}, " \
                           f"w_f_mean: {w_f_mean:.4f}, " \
                           f"log_snr: {log_snr_mean:.4f}"
            else:
                log_msg += f", w_s_mean: {w_s_mean if w_s_mean else 0.5:.4f}, " \
                           f"w_f_mean: {w_f_mean if w_f_mean else 0.5:.4f}, " \
                           f"log_snr: {log_snr_mean if log_snr_mean else 0.0:.4f}"
            
            logging.info(log_msg)
            writer.add_scalar("training_loss", loss, step)
            
            if fusion_strategy == "sigmoid" and w_s_mean is not None:
                writer.add_scalar("fusion/w_s_mean", w_s_mean, step)
                writer.add_scalar("fusion/w_s_std", w_s_std, step)
                writer.add_scalar("fusion/log_snr_mean", log_snr_mean, step)
                if gamma is not None:
                    writer.add_scalar("fusion/sigmoid_gamma", gamma, step)
                if delta is not None:
                    writer.add_scalar("fusion/sigmoid_delta", delta, step)

            if fusion_strategy == "sigmoid" and step % 200 == 0:
                weight_log_dir = os.path.join(workdir, "fusion_weights")
                os.makedirs(weight_log_dir, exist_ok=True)
                with open(os.path.join(weight_log_dir, "weight_log.txt"), "a", encoding="utf-8") as f:
                    f.write(f"Step {step} | Loss: {loss.item():.5e} | "
                            f"w_s: {w_s_mean:.4f} +/- {w_s_std:.4f} | "
                            f"log_SNR: {log_snr_mean:.4f} | "
                            f"gamma: {gamma:.4f}, delta: {delta:.4f}\n")

        if step != 0 and step % config.training.snapshot_freq_for_preemption == 0:
            save_checkpoint(checkpoint_meta_dir, state)

        if step % config.training.eval_freq == 0:
            score_model.eval()
            with torch.no_grad():
                eval_losses = []
                for eval_graphs in eval_loader:
                    eval_batch = dense_mol(eval_graphs, scaler)
                    eval_loss = eval_step_fn(state, eval_batch)
                    eval_losses.append(eval_loss.item())
                    break
                eval_loss = np.mean(eval_losses)
                logging.info(f"step: {step}, eval_loss: {eval_loss:.5e}")
                writer.add_scalar("eval_loss", eval_loss, step)

                test_losses = []
                for test_graphs in test_loader:
                    test_batch = dense_mol(test_graphs, scaler)
                    test_loss = eval_step_fn(state, test_batch)
                    test_losses.append(test_loss.item())
                    break
                test_loss = np.mean(test_losses)
                logging.info(f"step: {step}, test_loss: {test_loss:.5e}")
                writer.add_scalar("test_loss", test_loss, step)
            score_model.train()

        if step != 0 and step % config.training.snapshot_freq == 0 or step == num_train_steps:
            save_step = step // config.training.snapshot_freq
            save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_{save_step}.pth'), state)

            if config.training.snapshot_sampling:
                score_model.eval()
                ema.store(score_model.parameters())
                ema.copy_to(score_model.parameters())

                with torch.no_grad():
                    atom_sample, bond_sample, sample_steps, sample_nodes = sampling_fn(score_model, n_node_pmf)
                    sample_list, valid_wd = tensor2mol(atom_sample, bond_sample, sample_nodes, config.data.atom_list,
                                                       correct_validity=True, largest_connected_comp=True)
                    smile_list = [Chem.MolToSmiles(mol) for mol in sample_list if mol is not None]
                    fcd_test = test_FCDMetric(smile_list) if len(smile_list) > 0 else 1.0
                    fcd_eval = eval_FCDMetric(smile_list) if len(smile_list) > 0 else 1.0

                valid_rate = np.sum(valid_wd) / len(valid_wd) if len(valid_wd) > 0 else 0.0
                logging.info(f"step: {step}, fusion: {fusion_strategy}, "
                             f"valid_rate: {valid_rate:.4f}, fcd_eval: {fcd_eval:.4f}, fcd_test: {fcd_test:.4f}")

                ema.restore(score_model.parameters())
                score_model.train()

                this_sample_dir = os.path.join(sample_dir, f"iter_{step}")
                os.makedirs(this_sample_dir, exist_ok=True)
                visualize.visualize_mols(sample_list[:16], this_sample_dir, config)

    writer.close()
    logging.info("Training completed!")


def mol_sde_evaluate(config, workdir, eval_folder="eval"):
    RDLogger.DisableLog('rdApp.error')
    RDLogger.DisableLog('rdApp.warning')

    eval_dir = os.path.join(workdir, eval_folder)
    os.makedirs(eval_dir, exist_ok=True)

    train_ds, _, test_ds, n_node_pmf = datasets.get_dataset(config)
    n_node_pmf = torch.from_numpy(n_node_pmf).to(config.device)

    scaler = datasets.get_data_scaler(config)
    inverse_scaler = datasets.get_data_inverse_scaler(config)

    score_model = mutils.create_model(config)
    if torch.cuda.device_count() > 1 and not isinstance(score_model, torch.nn.DataParallel):
        score_model = torch.nn.DataParallel(score_model)
    score_model = score_model.to(config.device)

    optimizer = losses.get_optimizer(config, score_model.parameters())
    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)

    checkpoint_dir = os.path.join(workdir, "checkpoints")

    if config.training.sde.lower() == 'vpsde':
        atom_sde = sde_lib.VPSDE(beta_min=config.model.node_beta_min, beta_max=config.model.node_beta_max,
                                 N=config.model.num_scales)
        bond_sde = sde_lib.VPSDE(beta_min=config.model.edge_beta_min, beta_max=config.model.edge_beta_max,
                                 N=config.model.num_scales)
        sampling_eps = 1e-3
    else:
        raise NotImplementedError(f"SDE {config.training.sde} unknown.")

    if config.eval.enable_sampling:
        sampling_atom_shape = (config.eval.batch_size, config.data.max_node, config.data.atom_channels)
        sampling_bond_shape = (config.eval.batch_size, config.data.bond_channels,
                               config.data.max_node, config.data.max_node)
        sampling_fn = sampling.get_mol_sampling_fn(config, atom_sde, bond_sde, sampling_atom_shape, sampling_bond_shape,
                                                   inverse_scaler, sampling_eps)

    fusion_strategy = config.fusion.strategy if hasattr(config, 'fusion') else 'none'
    logging.info(f"Starting evaluation - fusion strategy: {fusion_strategy}")
    logging.info(f"Checkpoint range: {config.eval.begin_ckpt} to {config.eval.end_ckpt}")

    for ckpt in range(config.eval.begin_ckpt, config.eval.end_ckpt + 1):
        ckpt_filename = os.path.join(checkpoint_dir, f"checkpoint_{ckpt}.pth")
        if not os.path.exists(ckpt_filename):
            logging.warning(f"Checkpoint {ckpt} not found, skipping...")
            continue

        state = restore_checkpoint(ckpt_filename, state, device=config.device)
        ema.copy_to(score_model.parameters())
        score_model.eval()

        if config.eval.enable_sampling:
            num_sampling_rounds = int(np.ceil(config.eval.num_samples / config.eval.batch_size))
            all_samples = []
            all_valid_wd = []

            with torch.no_grad():
                for r in range(num_sampling_rounds):
                    logging.info(f"Evaluating ckpt {ckpt}, round {r+1}/{num_sampling_rounds}")
                    atom_sample, bond_sample, sample_steps, sample_nodes = sampling_fn(score_model, n_node_pmf)
                    sample_list, valid_wd = tensor2mol(atom_sample, bond_sample, sample_nodes, config.data.atom_list,
                                                       correct_validity=True, largest_connected_comp=True)
                    all_samples += sample_list
                    all_valid_wd += valid_wd

            all_samples = all_samples[:config.eval.num_samples]
            all_valid_wd = all_valid_wd[:config.eval.num_samples]
            smile_list = [Chem.MolToSmiles(mol) for mol in all_samples if mol is not None]

            if config.eval.save_graph:
                save_path = os.path.join(eval_dir, f"fusion_{fusion_strategy}_ckpt_{ckpt}.pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(smile_list, f)

            valid_rate = np.sum(all_valid_wd) / len(all_valid_wd) if len(all_valid_wd) > 0 else 0.0
            logging.info(f"ckpt {ckpt} | fusion: {fusion_strategy} | "
                         f"n_mols: {len(all_samples)} | valid_rate: {valid_rate:.4f}")

            if len(smile_list) > 0:
                scores = get_all_metrics(gen=smile_list, k=len(smile_list), device=config.device, n_jobs=8,
                                         test=test_ds.sub_smiles, train=train_ds.sub_smiles)
                for metric, value in scores.items():
                    logging.info(f"ckpt {ckpt} | fusion: {fusion_strategy} | {metric}: {value:.4f}")

            if config.eval.nspdk and len(all_samples) > 0:
                nspdk_eval = get_nspdk_eval(config)
                test_mols = [Chem.MolFromSmiles(s) for s in test_ds.sub_smiles if s is not None]
                gen_mols = [mol for mol in all_samples if mol is not None]
                if len(test_mols) > 0 and len(gen_mols) > 0:
                    test_nx = mols_to_nx(test_mols)
                    gen_nx = mols_to_nx(gen_mols)
                    nspdk_res = nspdk_eval(test_nx, gen_nx)
                    logging.info(f"ckpt {ckpt} | fusion: {fusion_strategy} | NSPDK: {nspdk_res:.4f}")

        score_model.train()


run_train_dict = {
    'mol_sde': mol_sde_train
}
run_eval_dict = {
    'mol_sde': mol_sde_evaluate,
}


def train(config, workdir):
    set_random_seed(config)
    run_train_dict[config.model_type](config, workdir)


def evaluate(config, workdir, eval_folder='eval'):
    set_random_seed(config)
    run_eval_dict[config.model_type](config, workdir, eval_folder)