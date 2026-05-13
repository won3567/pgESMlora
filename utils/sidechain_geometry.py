import torch


# Keep this table aligned with models/PD.py
NUM_ATOMS = [4, 5, 11, 8, 8, 6, 9, 9, 4, 10, 8, 8, 9, 8, 11, 7, 6, 7, 14, 12, 7]


def _safe_normalize(x, eps=1e-8):
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def get_sidechain_mask_from_aa(aa_type, max_sidechain_atoms=10):
    """
    aa_type: [N] with values in [1, 20]
    return: [N, max_sidechain_atoms] float mask
    """
    device = aa_type.device
    aa_num_atoms = torch.tensor(NUM_ATOMS, device=device, dtype=torch.long)[aa_type]
    sidechain_count = torch.clamp(aa_num_atoms - 4, min=0, max=max_sidechain_atoms)
    atom_ids = torch.arange(max_sidechain_atoms, device=device).unsqueeze(0)
    return (atom_ids < sidechain_count.unsqueeze(1)).float()


def build_residue_local_frame(backbone_xyz):
    """
    backbone_xyz: [N, 4, 3], atom order [N, CA, C, O]
    returns:
      origin: [N, 3] (CA)
      R: [N, 3, 3] with orthonormal basis as columns
    """
    n_xyz = backbone_xyz[:, 0]
    ca_xyz = backbone_xyz[:, 1]
    c_xyz = backbone_xyz[:, 2]

    e1 = _safe_normalize(c_xyz - ca_xyz)  # x-axis
    n_vec = _safe_normalize(n_xyz - ca_xyz)
    # remove e1 component from n_vec to build an orthogonal y-axis
    e2 = n_vec - (n_vec * e1).sum(dim=-1, keepdim=True) * e1
    e2 = _safe_normalize(e2)
    e3 = _safe_normalize(torch.cross(e1, e2, dim=-1))
    # re-orthogonalize e2 for numerical stability
    e2 = _safe_normalize(torch.cross(e3, e1, dim=-1))

    R = torch.stack([e1, e2, e3], dim=-1)  # [N, 3, 3], basis as columns
    origin = ca_xyz
    return origin, R


def to_local(points_global, origin, R):
    """
    points_global: [N, K, 3], origin: [N, 3], R: [N, 3, 3]
    """
    centered = points_global - origin.unsqueeze(1)
    return torch.matmul(centered, R)


def to_global(points_local, origin, R):
    """
    points_local: [N, K, 3], origin: [N, 3], R: [N, 3, 3]
    """
    return torch.matmul(points_local, R.transpose(-1, -2)) + origin.unsqueeze(1)


def backbone_geom_features(backbone_xyz):
    """
    Lightweight geometry descriptor from [N, CA, C, O].
    returns [N, 6]: three bond lengths + three pairwise cosines.
    """
    n_xyz = backbone_xyz[:, 0]
    ca_xyz = backbone_xyz[:, 1]
    c_xyz = backbone_xyz[:, 2]
    o_xyz = backbone_xyz[:, 3]

    v1 = n_xyz - ca_xyz
    v2 = c_xyz - ca_xyz
    v3 = o_xyz - c_xyz

    l1 = v1.norm(dim=-1, keepdim=True)
    l2 = v2.norm(dim=-1, keepdim=True)
    l3 = v3.norm(dim=-1, keepdim=True)

    u1 = _safe_normalize(v1)
    u2 = _safe_normalize(v2)
    u3 = _safe_normalize(v3)

    c12 = (u1 * u2).sum(dim=-1, keepdim=True)
    c13 = (u1 * u3).sum(dim=-1, keepdim=True)
    c23 = (u2 * u3).sum(dim=-1, keepdim=True)
    return torch.cat([l1, l2, l3, c12, c13, c23], dim=-1)


def extract_sidechain_local_targets(residue_pos, aa_type):
    """
    residue_pos: [N, 14, 3], aa_type: [N]
    returns:
      sc_local: [N, 10, 3]
      sc_mask: [N, 10]
      bb_geom: [N, 6]
      origin, R: frame definition for inverse mapping
    """
    backbone_xyz = residue_pos[:, :4, :]
    sidechain_xyz = residue_pos[:, 4:, :]

    origin, R = build_residue_local_frame(backbone_xyz)
    sc_local = to_local(sidechain_xyz, origin, R)
    sc_mask = get_sidechain_mask_from_aa(aa_type, max_sidechain_atoms=10)
    sc_local = sc_local * sc_mask.unsqueeze(-1)
    bb_geom = backbone_geom_features(backbone_xyz)
    return sc_local, sc_mask, bb_geom, origin, R
