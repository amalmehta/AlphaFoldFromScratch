"""Model / data / loss configuration. `model_config("full")` matches the AlphaFold 2 paper."""
import copy


class Config(dict):
    """dict with attribute access."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v

    @staticmethod
    def wrap(d):
        return Config({k: Config.wrap(v) if isinstance(v, dict) else v for k, v in d.items()})


_FULL = {
    "data": {
        "crop_size": 256,
        "max_msa_clusters": 128,       # N_clust (training)
        "max_extra_msa": 1024,          # N_extra (5120 in the paper's training)
        "masked_msa_prob": 0.15,
        "max_recycling_iters": 3,
        "max_templates": 4,
    },
    "model": {
        "c_m": 256, "c_z": 128, "c_s": 384, "c_e": 64, "c_t": 64,
        "msa_feat_dim": 49, "target_feat_dim": 22, "extra_msa_feat_dim": 25,
        "relpos_k": 32,
        "recycle_min_bin": 3.25, "recycle_max_bin": 20.75, "recycle_bins": 15,
        "evoformer": {"num_blocks": 48, "msa_heads": 8, "c_hidden_msa": 32, "pair_heads": 4,
                      "c_hidden_pair": 32, "c_hidden_mul": 128, "c_hidden_opm": 32,
                      "transition_n": 4, "msa_dropout": 0.15, "pair_dropout": 0.25},
        "extra_msa": {"num_blocks": 4, "msa_heads": 8, "c_hidden_msa": 8, "pair_heads": 4,
                      "c_hidden_pair": 32, "c_hidden_mul": 128, "c_hidden_opm": 32,
                      "transition_n": 4, "msa_dropout": 0.15, "pair_dropout": 0.25},
        "template": {"enabled": False, "num_blocks": 2, "pair_heads": 4, "c_hidden_pair": 16,
                     "c_hidden_mul": 64, "transition_n": 2, "pair_dropout": 0.25,
                     "pointwise_heads": 4, "c_hidden_pointwise": 16,
                     "pair_feat_dim": 88, "angle_feat_dim": 57},
        "structure": {"num_layers": 8, "ipa_heads": 12, "c_ipa": 16, "qk_points": 4, "v_points": 8,
                      "c_resnet": 128, "num_resnet_blocks": 2, "dropout": 0.1, "position_scale": 10.0},
        "heads": {"plddt_bins": 50, "c_plddt": 128, "distogram_bins": 64,
                  "distogram_min": 2.3125, "distogram_max": 21.6875, "pae_bins": 64, "pae_max": 31.75},
    },
    "loss": {
        "fape_weight": 0.5, "aux_weight": 0.5, "distogram_weight": 0.3, "masked_msa_weight": 2.0,
        "plddt_weight": 0.01, "experimentally_resolved_weight": 0.0, "violation_weight": 0.0,
        "pae_weight": 0.0, "fape_clamp": 10.0, "fape_length_scale": 10.0, "fape_unclamped_frac": 0.1,
        "angle_norm_weight": 0.02, "min_resolution": 0.1, "max_resolution": 3.0,
    },
    "train": {
        "lr": 1e-3, "warmup_steps": 1000, "decay_every": 50000, "decay_factor": 0.95,
        "grad_clip": 0.1, "ema_decay": 0.999,
    },
}

_FINETUNE = {"data": {"crop_size": 384, "max_extra_msa": 5120},
             "loss": {"experimentally_resolved_weight": 0.01, "violation_weight": 1.0, "pae_weight": 0.01}}

# Small enough to train on a laptop CPU.
_TINY = {
    "data": {"crop_size": 64, "max_msa_clusters": 32, "max_extra_msa": 64, "max_recycling_iters": 2},
    "model": {
        "c_m": 64, "c_z": 32, "c_s": 128, "c_e": 16, "c_t": 16,
        "evoformer": {"num_blocks": 4, "msa_heads": 4, "c_hidden_msa": 16, "pair_heads": 4,
                      "c_hidden_pair": 8, "c_hidden_mul": 32, "c_hidden_opm": 16},
        "extra_msa": {"num_blocks": 1, "msa_heads": 4, "c_hidden_msa": 8, "pair_heads": 4,
                      "c_hidden_pair": 8, "c_hidden_mul": 32, "c_hidden_opm": 8},
        "template": {"num_blocks": 1, "c_hidden_pair": 8, "c_hidden_mul": 16, "c_hidden_pointwise": 8},
        "structure": {"ipa_heads": 4, "c_ipa": 16, "c_resnet": 64},
        "heads": {"c_plddt": 64},
    },
    "train": {"lr": 5e-4, "warmup_steps": 200, "grad_clip": 1.0},
}


# Sized for a single 24-80 GB GPU (e.g. A100/H100/L40S on RunPod).
_MEDIUM = {
    "data": {"crop_size": 192, "max_msa_clusters": 64, "max_extra_msa": 512, "max_recycling_iters": 3},
    "model": {
        "c_m": 128, "c_z": 64, "c_s": 256, "c_e": 32, "c_t": 32,
        "evoformer": {"num_blocks": 12, "msa_heads": 8, "c_hidden_msa": 16, "pair_heads": 4,
                      "c_hidden_pair": 16, "c_hidden_mul": 64, "c_hidden_opm": 16},
        "extra_msa": {"num_blocks": 2, "msa_heads": 8, "c_hidden_msa": 8, "pair_heads": 4,
                      "c_hidden_pair": 16, "c_hidden_mul": 64, "c_hidden_opm": 16},
        "template": {"num_blocks": 2, "c_hidden_pair": 16, "c_hidden_mul": 32, "c_hidden_pointwise": 16},
        "structure": {"ipa_heads": 8, "c_ipa": 16, "c_resnet": 128},
    },
    "train": {"lr": 5e-4, "warmup_steps": 1000, "grad_clip": 1.0},
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def model_config(name="tiny", **overrides):
    cfg = copy.deepcopy(_FULL)
    if name == "tiny":
        _merge(cfg, copy.deepcopy(_TINY))
    elif name == "medium":
        _merge(cfg, copy.deepcopy(_MEDIUM))
    elif name == "finetune":
        _merge(cfg, copy.deepcopy(_FINETUNE))
    elif name != "full":
        raise ValueError(name)
    _merge(cfg, overrides)
    return Config.wrap(cfg)
