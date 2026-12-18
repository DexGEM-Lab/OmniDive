#!/usr/bin/env python3
"""Convert NVIDIA Cosmos3-Nano LIBERO-10 iter2000 with NVIDIA's CPU exporter."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from convert_lerobot_to_diffusers import POLICY_CONFIG, STATS_NAME, dump

STATS_RELATIVE = Path('cosmos_framework/data/generator/action/normalizer_stats') / STATS_NAME
EXPORTER = 'cosmos_framework.scripts.convert_model_to_diffusers'


def validate_checkpoint(source: Path) -> None:
    manifest = json.loads((source / 'export_manifest.json').read_text())
    checkpoint = json.loads((source / 'checkpoint.json').read_text())
    config = json.loads((source / 'config.json').read_text())['model']['config']
    if (manifest['export_args']['config_only'] or 'iter_000002000' not in str(checkpoint)
            or config['action_gen'] is not True or config['sound_gen'] is not False
            or config['causal_training_strategy'] != 'none' or config.get('fixed_step_sampler_config')):
        raise ValueError('Expected the NVIDIA non-distilled action-only LIBERO-10 iter2000 export')
    index = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    expected = {f'model-{i:05d}-of-00007.safetensors' for i in range(1, 8)}
    if set(index.values()) != expected or not all((source / name).is_file() for name in expected):
        raise FileNotFoundError('Expected all seven iter2000 shards referenced by the weight index')


def validate_output(output: Path) -> None:
    for rel in ('model_index.json', 'transformer/config.json', 'vae/config.json',
                'text_tokenizer/tokenizer_config.json', 'scheduler/scheduler_config.json'):
        if not (output / rel).is_file():
            raise FileNotFoundError(output / rel)
    for component in ('transformer', 'vae'):
        if not any((output / component).glob('diffusion_pytorch_model*.safetensors')):
            raise FileNotFoundError(f'Missing Diffusers weights in {output / component}')
    transformer = json.loads((output / 'transformer/config.json').read_text())
    scheduler = json.loads((output / 'scheduler/scheduler_config.json').read_text())
    if transformer.get('action_gen') is not True or transformer.get('action_dim') != 64:
        raise ValueError('Expected action projections with the trained width of 64')
    if scheduler.get('fixed_step_sampler_config') or 'UniPC' not in scheduler.get('_class_name', ''):
        raise ValueError('Expected non-distilled UniPC scheduling')


def main(argv=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='local iter2000/ directory (not its parent)')
    cli.add_argument('output', type=Path, help='new Diffusers directory')
    cli.add_argument('--framework', type=Path, required=True, help='NVIDIA cosmos-framework checkout')
    cli.add_argument('--max-load-size-gib', type=float, default=8.0, help='upstream staging budget (not RSS cap)')
    args = cli.parse_args(argv)
    source, output, framework = (p.expanduser().resolve() for p in (args.source, args.output, args.framework))
    if output.exists() or args.max_load_size_gib <= 0:
        cli.error('output must not exist, and --max-load-size-gib must be positive')
    if not (framework / 'cosmos_framework/scripts/convert_model_to_diffusers.py').is_file():
        cli.error('invalid --framework source checkout')
    stats = framework / STATS_RELATIVE
    if not stats.is_file():
        cli.error(f'missing official action stats: {stats}')
    validate_checkpoint(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(name, None)
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(framework), env.get('PYTHONPATH'))))
    with tempfile.TemporaryDirectory(prefix='.cosmos3-nano-', dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        subprocess.run([sys.executable, '-m', EXPORTER, '--checkpoint-path', str(source), '-o', str(stage),
                        '--distilled-scheduler', 'off', '--max-load-size-gib', str(args.max_load_size_gib)],
                       env=env, cwd=framework, check=True)
        validate_output(stage)
        shutil.copyfile(stats, stage / STATS_NAME)
        dump(stage / 'policy_server_config.json', dict(POLICY_CONFIG, policy_variant='official'))
        stage.rename(output)


if __name__ == '__main__':
    main()
