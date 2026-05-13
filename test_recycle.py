"""
Run validation-only evaluation (same loss/metrics as train_recycle.validate).
Checkpoint loading matches generate_new.py: torch.load(config.model.checkpoint) + ckpt['model'].
Data: only validation DataLoader (split key 'val', falling back to 'test' if missing).
"""
import argparse
import copy
import os

import esm
import torch

import conda_ld_path  # noqa: F401  # after torch: library path for PyG CUDA extensions

import torch.utils.tensorboard
from functools import partial
from torch.utils.data import DataLoader, Subset
from torch_geometric.transforms import Compose
from tqdm import tqdm

from models.PD import Pocket_Design_new, sample_from_categorical
from utils.data import collate_mols_block
from utils.datasets import get_dataset
from utils.esm_ckpt_remap import load_esm_lora_submodule_state, remap_esmadapter_flat_proj_to_lora_linear

from utils.misc import get_logger, get_new_log_dir, load_config, seed_all
from utils.transforms import FeaturizeLigandAtom, FeaturizeProteinAtom


def run_validate(model, val_loader, device, logger, writer, step_tag=0):
    sum_loss, sum_n = 0.0, 0
    aar, rmsd = 0.0, 0.0
    with torch.no_grad():
        model.eval()
        for batch in tqdm(val_loader, desc="Validate"):
            for key in batch:
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(device)

            residue_mask = batch["protein_edit_residue"]
            label_ligand = copy.deepcopy(batch["ligand_pos"])
            atom_mask = model.residue_atom_mask[batch["amino_acid"][residue_mask]].bool()
            label_X = copy.deepcopy(batch["residue_pos"])
            res_H, res_X, res_S, res_batch, pred_ligand, ligand_feat, ligand_mask, edit_residue_num, residue_mask = (
                model.init(batch)
            )
            for _ in range(3):
                res_H, res_X, ligand_pos, ligand_feat, pred_res_type = model(
                    res_H,
                    res_X,
                    res_S,
                    res_batch,
                    pred_ligand,
                    ligand_feat,
                    ligand_mask,
                    edit_residue_num,
                    residue_mask,
                )
            ligand_mask = batch["ligand_mask"].bool()
            sampled_type, _ = sample_from_categorical(pred_res_type.detach())
            loss = model.huber_loss(
                res_X[residue_mask][atom_mask], label_X[residue_mask][atom_mask]
            ) + model.huber_loss(ligand_pos[ligand_mask], label_ligand[ligand_mask])
            loss += model.pred_loss(
                pred_res_type, model.standard2alphabet[batch["amino_acid"][residue_mask] - 1]
            )
            loss += 2 * model.proteinloss.structure_loss(
                res_X[residue_mask],
                label_X[residue_mask],
                batch["amino_acid"][residue_mask] - 1,
                batch["res_idx"][residue_mask],
                batch["amino_acid_batch"][residue_mask],
            )
            sum_loss += loss.item()
            sum_n += 1
            aar += (
                model.standard2alphabet[batch["amino_acid"][residue_mask] - 1] == sampled_type
            ).sum() / len(res_S[residue_mask])
            rmsd += torch.sqrt(
                (res_X[residue_mask][:, :4].reshape(-1, 3) - label_X[residue_mask][:, :4].reshape(-1, 3))
                .norm(dim=1)
                .sum()
                / len(res_S[residue_mask])
                / 4
            )

    avg_loss = sum_loss / max(sum_n, 1)
    aar = aar / max(sum_n, 1)
    rmsd = rmsd / max(sum_n, 1)

    logger.info("[Validate] step %05d | Loss %.6f | AAR %.6f | RMSD %.6f" % (step_tag, avg_loss, aar, rmsd))
    if writer is not None:
        writer.add_scalar("val/loss", avg_loss, step_tag)
        writer.add_scalar("val/aar", aar, step_tag)
        writer.add_scalar("val/rmsd", rmsd, step_tag)
        writer.flush()
    return avg_loss, aar, rmsd


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/train_model.yml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--logdir", type=str, default="./logs")
    parser.add_argument(
        "--strict_load",
        action="store_true",
        help="若与 checkpoint 结构完全一致再打开；否则用默认非严格加载以跳过多余键（如 structural adapter）",
    )
    parser.add_argument(
        "--remap_esm_lora",
        action="store_true",
        help="将旧 checkpoint 中 esmadapter 的 q_proj/v_proj 平铺权重映射为 "
        "LoRALinearWrapper 的 linear.*，再 load（与当前 encoder.esm=esm1 结构对齐）",
    )
    parser.add_argument(
        "--esm_lora_ckpt",
        type=str,
        default=None,
        help="train_esm2_lora.py 保存的 esm2_lora_*.pt；在加载主 checkpoint 之后按 esmadapter. 前缀合并",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    config_name = os.path.basename(args.config)[: os.path.basename(args.config).rfind(".")]
    seed_all(config.train.seed)

    log_dir = get_new_log_dir(args.logdir, prefix=config_name + "_test_recycle")
    logger = get_logger("test_recycle", log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)

    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    transform = Compose([protein_featurizer, ligand_featurizer])

    # 与 PD.py 一致：alphabet 来自固定 Hub（与 encoder.esm 模式无关）
    esm2_hub = "esm2_t33_650M_UR50D"
    pretrained_model, alphabet = esm.pretrained.load_model_and_alphabet_hub(esm2_hub)
    batch_converter = alphabet.get_batch_converter()
    del pretrained_model

    logger.info("Loading dataset...")
    _, subsets = get_dataset(config=config.dataset, transform=transform)
    if "val" in subsets:
        val_set = subsets["val"]
    else:
        val_set = subsets["test"]
        logger.warning("split has no 'val' key; using 'test' subset as validation loader.")

    val_loader = DataLoader(
        val_set,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=partial(collate_mols_block, batch_converter=batch_converter),
    )


    logger.info("Building model and loading checkpoint...")
    try:
        ckpt = torch.load(config.model.checkpoint, map_location=args.device, weights_only=False)
    except TypeError:
        ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    model = Pocket_Design_new(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        device=args.device,
    ).to(args.device)
    # missing, unexpected = model.load_state_dict(ckpt["model"], strict=args.strict_load)
    sd = ckpt["model"]
    if args.remap_esm_lora:
        sd, n_remap = remap_esmadapter_flat_proj_to_lora_linear(sd)
        logger.info(
            "remap_esm_lora: 已将 %d 个 esmadapter q_proj/v_proj 平铺键改为 .linear.weight/.bias",
            n_remap,
        )
    missing, unexpected = model.load_state_dict(sd, strict=args.strict_load)
    if not args.strict_load and unexpected:
        logger.warning(
            "load_state_dict(strict=False): 忽略 %d 个 checkpoint 中当前模型没有的键（encoder.esm 模式 / 不同 ESM 头）",
            len(unexpected),
        )
        for k in list(unexpected)[:5]:
            logger.warning("  unexpected: %s", k)
        if len(unexpected) > 5:
            logger.warning("  ...")
    if missing:
        logger.warning(
            "load_state_dict: checkpoint 缺少 %d 个当前模型参数，仍为随机初始化: %s",
            len(missing),
            list(missing)[:5],
        )

    if args.esm_lora_ckpt:
        lora_sd = load_esm_lora_submodule_state(args.esm_lora_ckpt, map_location=args.device)
        m2, u2 = model.load_state_dict(lora_sd, strict=False)
        logger.info(
            "已合并 --esm_lora_ckpt: 仍缺 %d 键，多余 %d 键（多为非 esmadapter 前缀）",
            len(m2),
            len(u2),
        )


    run_validate(model, val_loader, args.device, logger, writer, step_tag=0)
    writer.close()
    logger.info("Done.")



