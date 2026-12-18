import json
import os
from pathlib import Path
import sys

import pytest

import convert_official_to_diffusers as bridge


def put(root, name, value=None):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value or {}))


def test_deploy_separates_model_width_from_wire_action_dim():
    yaml = pytest.importorskip('yaml')
    path = Path(__file__).resolve().parents[1] / 'cosmos3_policy_libero.yaml'
    stage = yaml.safe_load(path.read_text())['stages'][0]
    assert stage['model_config']['action_dim'] == 64
    assert stage['model_config']['policy_server_config']['action_dim'] == 10
    assert stage['default_sampling_params']['extra_args']['raw_action_dim'] == 10


def test_cpu_export_wrapper(tmp_path, monkeypatch):
    source = tmp_path / 'iter2000'
    put(source, 'export_manifest.json', {'export_args': {'config_only': False}})
    put(source, 'checkpoint.json', {'checkpoint_path': 'iter_000002000/model'})
    put(source, 'config.json', {'model': {'config': {
        'action_gen': True, 'sound_gen': False, 'causal_training_strategy': 'none'}}})
    shards = [f'model-{i:05d}-of-00007.safetensors' for i in range(1, 8)]
    put(source, 'model.safetensors.index.json', {'weight_map': dict(zip(shards, shards))})
    for name in shards[:-1]:
        put(source, name)
    with pytest.raises(FileNotFoundError, match='seven'):
        bridge.validate_checkpoint(source)
    put(source, shards[-1])
    framework = tmp_path / 'framework'
    put(framework, 'cosmos_framework/scripts/convert_model_to_diffusers.py')
    put(framework, bridge.STATS_RELATIVE, {'global_raw': {'q01': [0] * 10, 'q99': [1] * 10}})
    output = tmp_path / 'converted'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setenv('WORLD_SIZE', '8')

    def export(args, *, env, cwd, check):
        assert args[:3] == [sys.executable, '-m', bridge.EXPORTER]
        assert args[args.index('--checkpoint-path') + 1] == str(source)
        assert cwd == framework and check is True
        assert env['CUDA_VISIBLE_DEVICES'] == '' and 'WORLD_SIZE' not in env
        assert env['PYTHONPATH'].split(os.pathsep)[0] == str(framework)
        stage = Path(args[args.index('-o') + 1])
        for name in ('model_index.json', 'vae/config.json', 'text_tokenizer/tokenizer_config.json',
                     'vae/diffusion_pytorch_model.safetensors', 'transformer/diffusion_pytorch_model.safetensors'):
            put(stage, name)
        put(stage, 'transformer/config.json', {'action_gen': True, 'action_dim': 64})
        put(stage, 'scheduler/scheduler_config.json', {'_class_name': 'UniPCMultistepScheduler'})

    monkeypatch.setattr(bridge.subprocess, 'run', export)
    bridge.main([str(source), str(output), '--framework', str(framework)])
    assert (output / bridge.STATS_NAME).is_file()
    assert json.loads((output / 'policy_server_config.json').read_text())['policy_variant'] == 'official'
