"""
LoRA fine-tune esm2_t33_650M_UR50D on pocket residues (masked positions in `seq`),
using the same PL dataset / train split as the main trainer.
"""
import argparse
import copy
import os
import shutil
from functools import partial

import esm
import torch
import torch.nn.functional as F

import conda_ld_path  # noqa: F401  # after torch: library path for PyG CUDA extensions

import wandb
from torch.utils.data import DataLoader
from torch_geometric.transforms import Compose
from tqdm.auto import tqdm

from models.esm2adapter import ESM2PocketSequenceLoRA
from utils.data import collate_mols_block
from utils.datasets import get_dataset
from utils.misc import get_logger, get_new_log_dir, load_config, seed_all
from utils.transforms import FeaturizeLigandAtom, FeaturizeProteinAtom

from torch.cuda.amp import autocast, GradScaler

def pocket_aa_loss(logits_bt_c: torch.Tensor, seq_labels: torch.Tensor, full_seq_mask: torch.Tensor):
    """Cross-entropy on ESM vocab classes 4..23 at pocket positions only."""
    tgt = seq_labels[full_seq_mask].long()
    logp = logits_bt_c[full_seq_mask]
    valid = (tgt >= 4) & (tgt < 24)
    if valid.sum() == 0:
        return logits_bt_c.new_tensor(0.0)
    return F.cross_entropy(logp[valid, 4:24], tgt[valid] - 4)


# @torch.no_grad()
# def validate(model, loader, device):
#     model.eval()
#     total, n = 0.0, 0
#     correct = 0
#     count = 0
#     for batch in loader:
#         b = copy.deepcopy(batch)
#         for key in b:
#             if torch.is_tensor(b[key]):
#                 b[key] = b[key].to(device)
#         out = model(b["seq"], encoder_out=None)
#         loss = pocket_aa_loss(out["logits"], b["seq_labels"], b["full_seq_mask"])
#         total += loss.item()
#         n += 1
#         pred = out["logits"][b["full_seq_mask"]][:, 4:24].argmax(-1)
#         tgt = b["seq_labels"][b["full_seq_mask"]]
#         m = (tgt >= 4) & (tgt < 24)
#         if m.any():
#             correct += (pred[m] == (tgt[m] - 4)).sum().item()
#             count += m.sum().item()
#     acc = correct / count if count else 0.0
#     return total / max(n, 1), acc
@torch.inference_mode()
def validate(model, loader, device):
    model.eval()

    total, n = 0.0, 0
    correct = 0
    count = 0
    for batch in loader:
        if batch["seq"].shape[1] > 1000:
            continue
        for key in batch:
            if torch.is_tensor(batch[key]):
                batch[key] = batch[key].to(device, non_blocking=True)
        with autocast(dtype=torch.bfloat16):
            out = model(batch["seq"], encoder_out=None)
            loss = pocket_aa_loss(
                out["logits"],
                batch["seq_labels"],
                batch["full_seq_mask"],
            )
        total += loss.item()
        n += 1
        pred = out["logits"][batch["full_seq_mask"]][:, 4:24].argmax(-1)
        tgt = batch["seq_labels"][batch["full_seq_mask"]]
        m = (tgt >= 4) & (tgt < 24)
        if m.any():
            correct += (pred[m] == (tgt[m] - 4)).sum().item()
            count += m.sum().item()
        # print("val saq len: ", batch["seq"].shape)
        # print("val loss: ", loss.item())
        # print("n: ", n)
        del out
        del loss
    acc = correct / count if count else 0.0
    return total / max(n, 1), acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/train_esm2_lora.yml")
    parser.add_argument("--disable_wandb", action="store_true")
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="pocket generation",
        help="Weights & Biases project name",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_all(cfg.train.seed)

    log_dir = get_new_log_dir(cfg.train.logdir, prefix="esm2_lora")
    os.makedirs(os.path.join(log_dir, "checkpoints"), exist_ok=True)
    logger = get_logger("esm2_lora", log_dir)
    logger.info(cfg)
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))

    use_wandb = not args.disable_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=os.path.basename(log_dir),
            config=cfg,
        )

    try:
        _train_loop(cfg, logger, log_dir, use_wandb)
    finally:
        if use_wandb:
            wandb.finish()


def _train_loop(cfg, logger, log_dir, use_wandb):
    device = torch.device(cfg.train.device)

    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    transform = Compose([protein_featurizer, ligand_featurizer])

    hub = cfg.esm.hub_name
    _, alphabet = esm.pretrained.load_model_and_alphabet_hub(hub)
    batch_converter = alphabet.get_batch_converter()

    dataset, subsets = get_dataset(config=cfg.dataset, transform=transform)
    train_set, val_set = subsets["train"], subsets["test"]
    collate = partial(collate_mols_block, batch_converter=batch_converter)
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=collate,
    )

    lora_layers = cfg.esm.lora_layer_indices
    if lora_layers is not None:
        lora_layers = [int(x) for x in list(lora_layers)]

    model = ESM2PocketSequenceLoRA.from_pretrained(
        name=hub,
        lora_rank=int(cfg.esm.lora_rank),
        lora_alpha=float(cfg.esm.lora_alpha),
        lora_targets=tuple(cfg.esm.lora_targets),
        lora_layer_indices=lora_layers,
        train_lm_head=bool(cfg.esm.train_lm_head),
        lora_ckpt=cfg.esm.ckpt_path,
    ).to(device)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )
    scaler = GradScaler(enabled=False)

    step = 0
    best_val = float("inf")
    pbar = tqdm(total=cfg.train.max_steps, desc="train")
    train_iter = iter(train_loader)
    log_interval = int(cfg.train.log_interval)
    interval_loss_sum = 0.0
    interval_loss_n = 0

    while step < cfg.train.max_steps:
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        if batch["seq"].shape[1] > 1000:
            continue
        for key in batch:
            if torch.is_tensor(batch[key]):
                batch[key] = batch[key].to(device)

    # #########################################################
    #     print("batch[seq].shape: ", batch["seq"].shape)
    #     print(
    #         torch.cuda.memory_allocated() / 1024**3,
    #         torch.cuda.max_memory_allocated() / 1024**3,
    #     )
    # #########################################################
        opt.zero_grad(set_to_none=True)
        with autocast(dtype=torch.bfloat16):
            out = model(batch["seq"], encoder_out=None)
            loss = pocket_aa_loss(
                out["logits"],
                batch["seq_labels"],
                batch["full_seq_mask"],
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            float(cfg.train.max_grad_norm),
        )
        opt.step()
        step += 1
        interval_loss_sum += loss.item()
        interval_loss_n += 1
        pbar.update(1)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if step % log_interval == 0:
            mean_loss = interval_loss_sum / max(interval_loss_n, 1)
            logger.info("step %d loss %.4f", step, mean_loss)
            if use_wandb:
                wandb.log({"train/loss": mean_loss}, step=step)
            interval_loss_sum = 0.0
            interval_loss_n = 0

        if step % int(cfg.train.val_interval) == 0:
            vloss, vacc = validate(model, val_loader, device)
            logger.info("val step %d loss %.4f acc %.4f", step, vloss, vacc)
            if use_wandb:
                wandb.log({"val/loss": vloss, "val/acc": vacc}, step=step)
            if vloss < best_val:
                best_val = vloss
                ckpt_path = os.path.join(log_dir, "checkpoints", "esm2_lora_best.pt")
                torch.save({"model": model.state_dict(), "step": step}, ckpt_path)
                logger.info("saved %s", ckpt_path)
                if use_wandb:
                    wandb.log({"val/best_loss": best_val}, step=step)

    if interval_loss_n > 0:
        mean_loss = interval_loss_sum / interval_loss_n
        logger.info("step %d loss %.4f (partial interval)", step, mean_loss)
        if use_wandb:
            wandb.log({"train/loss": mean_loss}, step=step)

    final_path = os.path.join(log_dir, "checkpoints", "esm2_lora_last.pt")
    torch.save({"model": model.state_dict(), "step": step}, final_path)
    logger.info("saved %s", final_path)
    pbar.close()


if __name__ == "__main__":
    main()
