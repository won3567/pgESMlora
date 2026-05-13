import torch
import torch.nn as nn
import torch.nn.functional as F


class SidechainVAE(nn.Module):
    """
    Residue-level VAE for side-chain reconstruction in local residue frames.

    Inputs are expected to be:
      - sidechain_local: [N, 10, 3]
      - aa_type: [N] in [1, 20]
      - backbone_geom: [N, G] (optional geometry descriptor)
    """

    def __init__(
        self,
        latent_dim=48,
        hidden_dim=256,
        aa_embed_dim=32,
        geom_dim=6,
        max_sidechain_atoms=10,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.geom_dim = geom_dim
        self.max_sidechain_atoms = max_sidechain_atoms
        self.sidechain_dim = max_sidechain_atoms * 3

        self.aa_embedding = nn.Embedding(21, aa_embed_dim)  # 0 is reserved

        enc_in = self.sidechain_dim + aa_embed_dim + geom_dim
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

        dec_in = latent_dim + aa_embed_dim + geom_dim
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.sc_out = nn.Linear(hidden_dim, self.sidechain_dim)
        self.aa_out = nn.Linear(hidden_dim, 20)

    def encode(self, sidechain_local, aa_type, backbone_geom=None):
        x = sidechain_local.reshape(sidechain_local.shape[0], -1)
        aa_emb = self.aa_embedding(aa_type)
        if backbone_geom is None:
            backbone_geom = torch.zeros(
                sidechain_local.shape[0], self.geom_dim, device=sidechain_local.device
            )
        h = torch.cat([x, aa_emb, backbone_geom], dim=-1)
        h = self.encoder(h)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z_sc, aa_type, backbone_geom=None):
        aa_emb = self.aa_embedding(aa_type)
        if backbone_geom is None:
            backbone_geom = torch.zeros(z_sc.shape[0], self.geom_dim, device=z_sc.device)
        h = torch.cat([z_sc, aa_emb, backbone_geom], dim=-1)
        h = self.decoder(h)
        pred_sc_local = self.sc_out(h).reshape(-1, self.max_sidechain_atoms, 3)
        pred_aa_logits = self.aa_out(h)
        return pred_sc_local, pred_aa_logits

    def forward(self, sidechain_local, aa_type, backbone_geom=None):
        mu, logvar = self.encode(sidechain_local, aa_type, backbone_geom)
        z_sc = self.reparameterize(mu, logvar)
        pred_sc_local, pred_aa_logits = self.decode(z_sc, aa_type, backbone_geom)
        return {
            "mu": mu,
            "logvar": logvar,
            "z_sc": z_sc,
            "pred_sc_local": pred_sc_local,
            "pred_aa_logits": pred_aa_logits,
        }

    @staticmethod
    def masked_smooth_l1(pred, target, mask, beta=1.0):
        # pred/target: [N, 10, 3], mask: [N, 10]
        loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
        loss = loss * mask.unsqueeze(-1)
        denom = mask.sum() * pred.shape[-1] + 1e-8
        return loss.sum() / denom

    @staticmethod
    def kl_divergence(mu, logvar):
        # averaged over residues
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        return kl.sum(dim=-1).mean()
