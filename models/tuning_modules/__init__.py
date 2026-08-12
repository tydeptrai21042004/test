# models/tuning_modules/__init__.py

from .prompter import PadPrompter
from .conv_adapter import ConvAdapter, LinearAdapter
from .program_module import ProgramModule

# Baselines
from .ssf import SSF
from .lora_conv import LoRAConv2d, apply_lora_conv2d
from .bam_adapter import BAMAdapter


def set_tuning_config(tuning_method, args):
    """
    Return a small config dict describing the chosen tuning method.
    Normalize the public method names used by the clean release.
    """
    alias = {
        "conv": "conv_adapt",
        "conv-adapter": "conv_adapt",
        "conv_adapter": "conv_adapt",
        "dt": "dt",
        "dt1d": "dt",
        "dt1d_adapter": "dt",
        "dt1d-adapter": "dt",
        "compact_dt": "compact_dt",
        "compact-dt": "compact_dt",
        "compact_dt1d": "compact_dt",
        "compact-dt1d": "compact_dt",
        "whc_dt": "whc_dt",
        "whc-dt": "whc_dt",
        "whc_compact_dt": "whc_dt",
        "whc-compact-dt": "whc_dt",
        "whc_compact_dt1d": "whc_dt",
        "whc-compact-dt1d": "whc_dt",
        "bam_adapter": "bam",
        "bam-tuning": "bam",
        "bam_tuning": "bam",
        "residual_adapter": "residual",
        "residual_adapters": "residual",
        "ra": "residual",
        "side-tuning": "sidetune",
        "sidetuning": "sidetune",
        "side_tune": "sidetune",
        "plain-axial": "plain_axial",
        "axial-dw": "plain_axial",
        "reviewer-routing": "reviewer_routing",
        "routing_ablation": "reviewer_routing",
        "lora": "lora_conv",
        "lora-conv": "lora_conv",
    }
    tm = alias.get(str(tuning_method), str(tuning_method))

    if tm in ("conv_adapt", "conv_adapt_norm", "conv_adapt_bias"):
        return {
            "method": tm,
            "kernel_size": getattr(args, "kernel_size", 3),
            "adapt_size": getattr(args, "adapt_size", 8),
            "adapt_scale": getattr(args, "adapt_scale", 1.0),
        }

    if tm == "prompt":
        return {"method": tm, "prompt_size": getattr(args, "prompt_size", 10)}

    if tm in ("full", "linear", "norm", "repnet", "repnet_bias", "bias", "bitfit"):
        return {"method": tm}

    if tm == "dt":
        return {
            "method": "dt",
            "axis": getattr(args, "dt_axis", "hw"),
            "alpha_group": getattr(args, "dt_alpha_group", 16),
            "residual_scale": getattr(args, "adapt_scale", 1.0),
            "gate_init": getattr(args, "dt_gate_init", 0.01),
            "gate_mode": getattr(args, "dt_gate_mode", "learned"),
            "padding_mode": getattr(args, "dt_padding", "replicate"),
            "detail_basis": getattr(args, "dt_detail_basis", "orth"),
            "detail_components": getattr(args, "dt_detail_components", "offset4"),
            "contrast_split": getattr(args, "dt_contrast_split", 8),
            "active_offsets": getattr(args, "dt_active_offsets", "1,2,4,8"),
            "use_pointwise": getattr(args, "dt_use_pointwise", False),
            "cache_kernel": getattr(args, "dt_cache_kernel", False),
            "project_l1": getattr(args, "dt_project_l1", True),
        }

    if tm == "compact_dt":
        return {
            "method": "compact_dt",
            "axis": getattr(args, "dt_axis", "hw"),
            "alpha_group": getattr(args, "dt_alpha_group", 16),
            "residual_scale": getattr(args, "adapt_scale", 1.0),
            "gate_init": getattr(args, "dt_gate_init", 0.01),
            "gate_mode": getattr(args, "dt_gate_mode", "learned"),
            "padding_mode": getattr(args, "dt_padding", "replicate"),
            "detail_basis": "orth",
            "detail_components": "offset4",
            "contrast_split": getattr(args, "dt_contrast_split", 8),
            "active_offsets": "1,2,4",
            "use_pointwise": False,
            "cache_kernel": getattr(args, "dt_cache_kernel", False),
            "project_l1": False,
            "effective_kernel_size": 9,
        }

    if tm == "whc_dt":
        return {
            "method": "whc_dt",
            "axis": getattr(args, "dt_axis", "hw"),
            "alpha_group": getattr(args, "dt_alpha_group", 16),
            "residual_scale": getattr(args, "adapt_scale", 1.0),
            "gate_init": getattr(args, "dt_gate_init", 0.01),
            "gate_mode": getattr(args, "dt_gate_mode", "learned"),
            "padding_mode": getattr(args, "dt_padding", "replicate"),
            "detail_basis": "orth",
            "detail_components": getattr(args, "whc_detail_components", "offset4"),
            "contrast_split": getattr(args, "dt_contrast_split", 8),
            "active_offsets": getattr(args, "whc_active_offsets", "1,2,4"),
            "use_pointwise": bool(getattr(args, "dt_use_pointwise", False)),
            "pointwise_ratio": getattr(args, "dt_pw_ratio", 32),
            "pointwise_groups": getattr(args, "dt_pw_groups", 4),
            "use_bn": bool(getattr(args, "dt_use_bn", False)),
            "cache_kernel": getattr(args, "dt_cache_kernel", False),
            "project_l1": getattr(args, "whc_project_l1", True),
            "whc_p": getattr(args, "whc_p", 2),
            "whc_lambda_mode": getattr(args, "whc_lambda_mode", "learned"),
            "whc_lambda_scope": getattr(args, "whc_lambda_scope", "block"),
            "whc_lambda_init": getattr(args, "whc_lambda_init", 0.0),
            "whc_lambda_max": getattr(args, "whc_lambda_max", 0.5),
            "whc_shift_normalization": getattr(args, "whc_shift_normalization", "mean"),
        }

    if tm == "plain_axial":
        return {
            "method": "plain_axial",
            "axis": getattr(args, "dt_axis", "hw"),
            "kernel_mode": getattr(args, "axial_kernel_mode", "unrestricted"),
            "padding_mode": getattr(args, "dt_padding", "replicate"),
        }

    if tm == "reviewer_routing":
        return {
            "method": "reviewer_routing",
            "axis": getattr(args, "dt_axis", "hw"),
            "order": getattr(args, "reviewer_order", 2),
            "dilations": getattr(args, "reviewer_dilations", "1,2,4"),
            "group_size": getattr(args, "reviewer_group_size", 16),
            "shifted": getattr(args, "reviewer_shifted", True),
            "routing": getattr(args, "reviewer_routing", "learned_softmax"),
            "temperature": getattr(args, "reviewer_temperature", 1.0),
        }

    if tm == "bam":
        return {
            "method": "bam",
            "reduction": getattr(args, "bam_reduction", 16),
            "dilation": getattr(args, "bam_dilation", 4),
            "gate_init": getattr(args, "bam_gate_init", 0.0),
            "use_bn": getattr(args, "bam_use_bn", True),
            "insert": getattr(args, "bam_insert", "stage"),
            "stages": getattr(args, "bam_stages", "1,2,3,4"),
        }

    if tm == "residual":
        return {
            "method": "residual",
            "mode": getattr(args, "ra_mode", "parallel"),
            "reduction": getattr(args, "ra_reduction", 16),
            "norm": getattr(args, "ra_norm", "bn"),
            "act": getattr(args, "ra_act", "relu"),
            "gate_init": getattr(args, "ra_gate_init", 0.0),
            "stages": getattr(args, "ra_stages", "1,2,3,4"),
        }

    if tm == "sidetune":
        return {
            "method": "sidetune",
            "alpha": getattr(args, "sidetune_alpha", 0.5),
            "learn_alpha": getattr(args, "sidetune_learn_alpha", True),
            "side_width": getattr(args, "sidetune_width", 64),
            "side_depth": getattr(args, "sidetune_depth", 3),
        }

    if tm == "ssf":
        return {
            "method": "ssf",
            "init_scale": getattr(args, "ssf_init_scale", 1.0),
            "init_shift": getattr(args, "ssf_init_shift", 0.0),
        }

    if tm == "lora_conv":
        return {
            "method": "lora_conv",
            "r": getattr(args, "lora_r", 4),
            "alpha": getattr(args, "lora_alpha", 1.0),
            "target": getattr(args, "lora_target", "all"),
        }

    raise NotImplementedError(f"Unknown tuning_method: {tuning_method}")
