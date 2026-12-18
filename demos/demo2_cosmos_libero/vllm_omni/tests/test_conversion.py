import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

import convert_lerobot_to_diffusers as conv
from convert_lerobot_to_diffusers import (
    ASSETS,
    NETWORK,
    STATS_NAME,
    detect_backbone,
    load_schema,
    plan_conversion,
    read_header,
    remap_key,
    resolve_source,
    validate_lerobot_postprocessor,
    validate_lerobot_preprocessor,
    validate_source_config,
    write_component,
)


@pytest.mark.parametrize('src,component,dst', [
    ('action2llm.fc.weight', 'transformer', 'action_proj_in.fc.weight'),
    ('llm2action.bias.weight', 'transformer', 'action_proj_out.bias.weight'),
    ('action_modality_embed.weight', 'transformer', 'action_modality_embed'),
    ('vae2llm.bias', 'transformer', 'proj_in.bias'),
    ('time_embedder.linear_1.weight', 'transformer', 'time_embedder.linear_1.weight'),
    ('mot_backbone.model.language_model.layers.27.self_attn.o_proj.weight',
     'transformer', 'layers.27.self_attn.to_out.weight'),
    ('mot_backbone.model.language_model.layers.0.self_attn.k_norm_und_for_gen.weight',
     'transformer', 'layers.0.self_attn.k_norm_und_for_gen.weight'),
    ('mot_backbone.model.language_model.layers.3.self_attn.q_proj_gen.weight',
     'transformer', 'layers.3.self_attn.add_q_proj.weight'),
    ('mot_backbone.model.language_model.layers.3.self_attn.q_norm_gen.weight',
     'transformer', 'layers.3.self_attn.norm_added_q.weight'),
    ('mot_backbone.model.language_model.layers.3.mlp_gen.up_proj.weight',
     'transformer', 'layers.3.mlp_moe_gen.up_proj.weight'),
    ('mot_backbone.model.language_model.norm_gen.weight', 'transformer', 'norm_moe_gen.weight'),
    ('vae.decoder.conv_in.bias', 'vae', 'decoder.conv_in.bias'),
    ('mot_backbone.model.visual.embeddings.patch_embedding.weight', 'vision_encoder',
     'model.visual.embeddings.patch_embedding.weight'),
    ('mot_backbone.model.projector.linear.weight', 'vision_encoder',
     'model.projector.linear.weight'),
])
def test_verified_edge_names(src, component, dst):
    assert remap_key(NETWORK + src, backbone='edge') == (component, dst)


@pytest.mark.parametrize('src,component,dst', [
    ('action2llm.fc.weight', 'transformer', 'action_proj_in.fc.weight'),
    ('llm2action.bias.weight', 'transformer', 'action_proj_out.bias.weight'),
    ('action_modality_embed.weight', 'transformer', 'action_modality_embed'),
    ('time_embedder.linear_2.bias', 'transformer', 'time_embedder.linear_2.bias'),
    ('mot_backbone.model.language_model.layers.35.self_attn.q_norm.weight',
     'transformer', 'layers.35.self_attn.norm_q.weight'),
    ('mot_backbone.model.language_model.layers.35.self_attn.k_norm.weight',
     'transformer', 'layers.35.self_attn.norm_k.weight'),
    ('mot_backbone.model.language_model.layers.35.mlp.gate_proj.weight',
     'transformer', 'layers.35.mlp.gate_proj.weight'),
    ('mot_backbone.model.language_model.layers.35.mlp_gen.gate_proj.weight',
     'transformer', 'layers.35.mlp_moe_gen.gate_proj.weight'),
    ('mot_backbone.model.language_model.layers.0.self_attn.q_norm_gen.weight',
     'transformer', 'layers.0.self_attn.norm_added_q.weight'),
    ('vae.decoder.conv_in.bias', 'vae', 'decoder.conv_in.bias'),
    ('mot_backbone.model.visual.blocks.0.attn.qkv.weight', 'vision_encoder',
     'blocks.0.attn.qkv.weight'),
])
def test_verified_nano_names(src, component, dst):
    assert remap_key(NETWORK + src, backbone='nano') == (component, dst)


def test_backbone_specific_rejections_and_verified_schemas():
    assert remap_key(NETWORK + 'mot_backbone.model.language_model.layers.28.input_layernorm.weight',
                     backbone='edge') is None
    assert remap_key(NETWORK + 'mot_backbone.model.language_model.layers.36.input_layernorm.weight',
                     backbone='nano') is None
    assert remap_key(NETWORK + 'mot_backbone.model.language_model.layers.0.mlp.gate_proj.weight',
                     backbone='edge') is None
    assert remap_key(NETWORK + 'mot_backbone.model.language_model.layers.0.self_attn.k_norm_und_for_gen.weight',
                     backbone='nano') is None

    edge_schema = load_schema('edge')
    nano_schema = load_schema('nano')
    assert {k: len(v) for k, v in edge_schema.items()} == {'transformer': 549, 'vae': 196, 'vision_encoder': 443}
    assert {k: len(v) for k, v in nano_schema.items()} == {'transformer': 809, 'vae': 196, 'vision_encoder': 351}
    assert edge_schema['vae'] == nano_schema['vae']
    for n in (1, 2):
        for p in ('weight', 'bias'):
            assert nano_schema['transformer'][f'time_embedder.linear_{n}.{p}'][0] == 'F32'

    edge_tf = json.loads((ASSETS / 'transformer_config.json').read_text())
    nano_tf = json.loads((ASSETS / 'nano_transformer_config.json').read_text())
    assert edge_tf['backbone_type'] == 'cosmos3_edge_nemotron_dense'
    assert edge_tf['action_dim'] == 64 and edge_tf['num_embodiment_domains'] == 32 and edge_tf['action_gen'] is True
    assert 'backbone_type' not in nano_tf  # vLLM-Omni dispatches None -> Cosmos3VFMTransformer
    assert nano_tf['action_dim'] == 64 and nano_tf['num_embodiment_domains'] == 32 and nano_tf['action_gen'] is True
    assert nano_tf['num_hidden_layers'] == 36 and nano_tf['hidden_size'] == 4096


def test_byte_identity_and_output_index(tmp_path):
    rng = np.random.default_rng(8)
    source = {
        NETWORK + 'time_embedder.linear_1.bias': rng.standard_normal(4).astype('float32'),
        NETWORK + 'action2llm.fc.weight': rng.standard_normal((2, 6)).astype('float16'),
    }
    path = tmp_path / 'model.safetensors'
    save_file(source, path)
    spans, _ = read_header(path)
    schema = {'transformer': {'time_embedder.linear_1.bias': ['F32', 4],
                              'action_proj_in.fc.weight': ['F16', 2, 6]}}
    plan, audit = plan_conversion(spans, schema)
    assert len(audit) == 2
    output = tmp_path / 'transformer'
    write_component(output, 'transformer', plan['transformer'], max_bytes=24)
    assert len(list(output.glob('*.index.json'))) == 1
    restored = {}
    for shard in output.glob('*.safetensors'):
        restored.update(load_file(shard))
    for k, v in source.items():
        assert restored[remap_key(k)[1]].tobytes() == v.tobytes()
    with path.open('r+b') as f:
        f.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match='file size'):
        read_header(path)


def test_strict_coverage_and_exact_exceptions(tmp_path):
    path = tmp_path / 'tiny.safetensors'
    save_file({'extra': np.zeros(2, dtype=np.float32)}, path)
    spans, _ = read_header(path)
    schema = {'vae': {'known.weight': ['F32', 2]}}
    with pytest.raises(ValueError, match=r'(?s)unmapped/extra.*missing target'):
        plan_conversion(spans, schema)
    _, rows = plan_conversion(spans, schema, ['extra', 'vae/known.weight'])
    assert [r['status'] for r in rows] == ['skipped-allowed', 'missing-allowed']
    with pytest.raises(ValueError, match='unused --allow-missing'):
        plan_conversion(spans, schema, ['extra', 'vae/*'])
    save_file({NETWORK + 'vae.known.weight': np.zeros(3, dtype=np.float16)}, path)
    spans, _ = read_header(path)
    with pytest.raises(ValueError, match=r'got .*F16.*expected .*F32'):
        plan_conversion(spans, schema)


@pytest.mark.parametrize('backbone,repo_slug', [
    ('edge', 'models--lerobot--Cosmos3-Edge-Policy-LIBERO'),
    ('nano', 'models--lerobot--Cosmos3-Nano-Policy-LIBERO'),
])
def test_resolve_cache(tmp_path, backbone, repo_slug):
    repo = tmp_path / 'hub' / repo_slug
    (repo / 'refs').mkdir(parents=True)
    (repo / 'refs/main').write_text('revision\n')
    checkpoint = repo / 'snapshots/revision/model.safetensors'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    for candidate in (tmp_path, tmp_path / 'hub', repo, checkpoint.parent, checkpoint):
        assert resolve_source(Path(candidate), backbone='auto') == checkpoint
        assert resolve_source(Path(candidate), backbone=backbone) == checkpoint


def test_detect_backbone_and_config_validation():
    assert detect_backbone({NETWORK + 'mot_backbone.model.language_model.layers.0.self_attn.k_norm_und_for_gen.weight': None}) == 'edge'
    assert detect_backbone({NETWORK + 'mot_backbone.model.language_model.layers.0.mlp.gate_proj.weight': None}) == 'nano'
    assert detect_backbone({}, {'type': 'cosmos3_nano'}) == 'nano'
    with pytest.raises(ValueError, match='Cannot unambiguously infer'):
        detect_backbone({NETWORK + 'vae.a': None})

    base_cfg = {'type': 'cosmos3_edge', 'chunk_size': 16, 'max_action_dim': 64, 'use_state': False,
                'domain_id': 5, 'fps': 20.0, 'sampling_shift': 5.0, 'sampler': 'unipc', 'guidance_scale': 1.0}
    validate_source_config(base_cfg, backbone='edge')
    validate_source_config({**base_cfg, 'type': 'cosmos3_nano'}, backbone='nano')
    with pytest.raises(ValueError, match='released edge'):
        validate_source_config({**base_cfg, 'guidance_scale': 2.0}, backbone='edge')
    with pytest.raises(ValueError, match='released nano'):
        validate_source_config(base_cfg, backbone='nano')


@pytest.mark.parametrize('backbone', ['edge', 'nano'])
def test_end_to_end_preserves_lerobot_processors_not_official_json(tmp_path, monkeypatch, backbone):
    src_dir = tmp_path / f'src-{backbone}'
    src_dir.mkdir()
    if backbone == 'edge':
        tensors = {
            NETWORK + 'mot_backbone.model.language_model.layers.0.self_attn.k_norm_und_for_gen.weight':
                np.zeros(4, dtype=np.float32),
            NETWORK + 'vae.conv.weight': np.zeros(2, dtype=np.float32),
            NETWORK + 'mot_backbone.model.visual.patch.weight': np.zeros(2, dtype=np.float32),
        }
        tiny_schema = {
            'transformer': {'layers.0.self_attn.k_norm_und_for_gen.weight': ['F32', 4]},
            'vae': {'conv.weight': ['F32', 2]},
            'vision_encoder': {'model.visual.patch.weight': ['F32', 2]},
        }
    else:
        tensors = {
            NETWORK + 'mot_backbone.model.language_model.layers.0.mlp.gate_proj.weight':
                np.zeros(4, dtype=np.float32),
            NETWORK + 'vae.conv.weight': np.zeros(2, dtype=np.float32),
            NETWORK + 'mot_backbone.model.visual.blocks.0.weight': np.zeros(2, dtype=np.float32),
        }
        tiny_schema = {
            'transformer': {'layers.0.mlp.gate_proj.weight': ['F32', 4]},
            'vae': {'conv.weight': ['F32', 2]},
            'vision_encoder': {'blocks.0.weight': ['F32', 2]},
        }
    save_file(tensors, src_dir / 'model.safetensors')
    (src_dir / 'config.json').write_text(json.dumps({
        'type': f'cosmos3_{backbone}', 'chunk_size': 16, 'max_action_dim': 64, 'use_state': False,
        'domain_id': 5, 'fps': 20.0, 'sampling_shift': 5.0, 'sampler': 'unipc', 'guidance_scale': 1.0,
    }))
    state_name = 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'
    save_file({
        'action.q01': np.zeros(10, dtype=np.float32),
        'action.q99': np.ones(10, dtype=np.float32),
    }, src_dir / state_name)
    (src_dir / 'policy_postprocessor.json').write_text(json.dumps({
        'name': 'policy_postprocessor',
        'steps': [{'registry_name': 'unnormalizer_processor',
                   'config': {'eps': 1e-8, 'norm_map': {'ACTION': 'QUANTILES'}},
                   'state_file': state_name}],
    }))
    (src_dir / 'policy_preprocessor.json').write_text(json.dumps({
        'name': 'policy_preprocessor',
        'steps': [{'registry_name': 'cosmos3_prompt_processor',
                   'config': {'view_description': 'The left half shows the third-person view; the right half shows the wrist-mounted camera.',
                              'fps': 20.0, 'chunk_size': 16, 'use_state': False}}],
    }))
    tok_dir = src_dir / 'tokenizer'
    tok_dir.mkdir()
    for name in conv.TOKENIZER_FILES:
        (tok_dir / name).write_text('{}')

    monkeypatch.setattr(conv, 'load_schema', lambda b='edge': tiny_schema)
    out_dir = tmp_path / f'out-{backbone}'
    conv.main([str(src_dir), str(out_dir)])

    assert not (out_dir / STATS_NAME).exists()  # must NOT emit official JSON stats filename
    assert (out_dir / 'policy_postprocessor.json').is_file()
    assert (out_dir / state_name).is_file()
    assert (out_dir / 'policy_preprocessor.json').is_file()
    assert json.loads((out_dir / 'policy_server_config.json').read_text())['policy_variant'] == 'lerobot'
    top_cfg = json.loads((out_dir / 'config.json').read_text())
    if backbone == 'edge':
        assert top_cfg['backbone_type'] == 'cosmos3_edge_nemotron_dense'
        assert not (out_dir / 'vision_encoder/config.json').exists()
    else:
        assert 'backbone_type' not in top_cfg
        assert (out_dir / 'vision_encoder/config.json').is_file()
    audit = json.loads(out_dir.with_name(out_dir.name + '.audit.json').read_text())
    assert audit['backbone'] == backbone
    assert audit['total_params'] == 8
    assert audit['lerobot_postprocessor']['state_file'] == state_name


def test_processor_validation_rejects_bad_postprocessor_and_preprocessor(tmp_path):
    (tmp_path / 'policy_postprocessor.json').write_text(json.dumps({
        'steps': [{'registry_name': 'unnormalizer_processor',
                   'config': {'eps': 1e-8, 'norm_map': {'ACTION': 'MIN_MAX'}},
                   'state_file': 'x.safetensors'}],
    }))
    with pytest.raises(ValueError, match='QUANTILES'):
        validate_lerobot_postprocessor(tmp_path)

    (tmp_path / 'policy_postprocessor.json').write_text(json.dumps({
        'steps': [{'registry_name': 'unnormalizer_processor',
                   'config': {'eps': 1e-8, 'norm_map': {'ACTION': 'QUANTILES'}},
                   'state_file': '../escape.safetensors'}],
    }))
    with pytest.raises(ValueError, match='Invalid stats filename'):
        validate_lerobot_postprocessor(tmp_path)

    (tmp_path / 'policy_preprocessor.json').write_text(json.dumps({'steps': []}))
    with pytest.raises(ValueError, match='cosmos3_prompt_processor'):
        validate_lerobot_preprocessor(tmp_path)
