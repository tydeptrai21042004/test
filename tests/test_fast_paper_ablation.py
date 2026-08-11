from pathlib import Path
import torch
import yaml

import main as training
from models.dt1d_adapter import DT1DAdapter

ROOT = Path(__file__).resolve().parents[1]


def test_fixed_gate_is_nonlearnable_and_uses_gate_init():
    model = DT1DAdapter(C=16, gate_mode='fixed', gate_init=0.01)
    assert not isinstance(model.gate, torch.nn.Parameter)
    assert torch.allclose(model.gate, torch.tensor(0.01))


def test_mobilenet_peft_trains_only_final_task_linear_not_hidden_classifier():
    from torchvision.models import mobilenet_v3_small
    model = mobilenet_v3_small(weights=None)
    training._replace_classifier_head(model, 47)
    args = training.get_args_parser().parse_args([])
    args.tuning_method = 'linear'
    model = training.set_trainability_policy(model, args)
    trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert all(n.startswith('classifier.3.') for n,_ in trainable)
    assert sum(p.numel() for _,p in trainable) == 1024 * 47 + 47


def test_fast_paper_manifest_has_24_unique_configurations_two_backbones_three_seeds():
    path = ROOT / 'configs/ablations/fast_paper_ablation.yaml'
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    assert data['default_seeds'] == [0,1,2]
    assert data['target_order'] == ['paper_dtd_resnet18','paper_flowers102_efficientnetb0']
    assert data['targets']['paper_dtd_resnet18']['backbone'] == 'resnet18'
    assert data['targets']['paper_flowers102_efficientnetb0']['backbone'] == 'efficientnet_b0'
    variants = data['targets']['paper_dtd_resnet18']['variants']
    assert len(variants) == 24
    assert 'final_o4_orth' in variants
    assert 'final_o4_orth_reference' not in variants
    assert variants['without_learned_gate_fixed_001']['args'] == {'dt_gate_mode':'fixed','dt_gate_init':0.01}
    preset = data['method_presets']['dt1d']['args']
    assert preset['dt_detail_basis'] == 'orth'
    assert preset['dt_detail_components'] == 'offset4'
    assert preset['dt_alpha_group'] == 16
    assert preset['dt_axis'] == 'hw'
    assert preset['dt_project_l1'] is True
