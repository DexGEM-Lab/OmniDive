import json
from threading import Thread

import msgpack
import numpy as np
import pytest
from safetensors.numpy import save_file

from cosmos3_libero_client import (
    Cosmos3LiberoClient,
    build_prompt,
    load_lerobot_prompt_config,
    load_lerobot_quantile_stats,
    load_official_quantile_stats,
    load_quantile_stats,
    normalize_actions,
    postprocess_actions,
    preprocess_images,
    rot6d_to_axis_angle,
    unnormalize_actions,
)
from install_libero_openpi_adapter import EDITS, patch_source
from libero_openpi_adapter import validate_observation


def rodrigues(axis, angle):
    """Independent axis/angle -> matrix reference, no SciPy dependency."""
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)


def as_6d(matrix):
    return np.r_[matrix[:, 0], matrix[:, 1]]


def _write_lerobot_postprocessor(root, q01, q99, *, eps=1e-8, norm_mode='QUANTILES',
                                 state_name='policy_postprocessor_step_0_unnormalizer_processor.safetensors'):
    save_file({
        'action.q01': np.asarray(q01, dtype=np.float32),
        'action.q99': np.asarray(q99, dtype=np.float32),
        'action.mean': np.zeros(10, dtype=np.float32),
        'observation.state.mean': np.zeros(8, dtype=np.float32),
    }, root / state_name)
    (root / 'policy_postprocessor.json').write_text(json.dumps({
        'name': 'policy_postprocessor',
        'steps': [
            {
                'registry_name': 'unnormalizer_processor',
                'config': {
                    'eps': eps,
                    'features': {'action': {'type': 'ACTION', 'shape': [10]}},
                    'norm_map': {'VISUAL': 'IDENTITY', 'STATE': 'IDENTITY', 'ACTION': norm_mode},
                },
                'state_file': state_name,
            },
            {'registry_name': 'device_processor', 'config': {'device': 'cuda', 'float_dtype': None}},
        ],
    }))
    return root / state_name


def test_rot6d_against_rodrigues():
    rng = np.random.default_rng(19)
    matrices = []
    for angle in [0, 1e-9, 0.6, 2.8, np.pi-1e-8, np.pi] + rng.uniform(-np.pi, np.pi, 40).tolist():
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        matrices.append(rodrigues(axis, angle))
    vectors = rot6d_to_axis_angle(np.stack([as_6d(m) for m in matrices]))
    for vector, expected in zip(vectors, matrices):
        angle = np.linalg.norm(vector.astype(np.float64))
        actual = rodrigues(vector / angle, angle) if angle else np.eye(3)
        np.testing.assert_allclose(actual, expected, atol=5e-7)

    # Non-orthogonal input distinguishes learned output projection (SVD) from Gram-Schmidt.
    rotation = rodrigues(np.array([0, 0, 1]), 0.37)
    stretch = np.array([[2.0, 0.4, 0], [0.4, 1.2, 0], [0, 0, 1]])
    np.testing.assert_allclose(rot6d_to_axis_angle(as_6d(rotation @ stretch)), [0, 0, .37], atol=2e-7)


@pytest.mark.parametrize('source', ['official', 'lerobot'])
def test_quantile_roundtrip_and_gripper(tmp_path, source):
    low = np.array([-2, -3, -1, -1, -1, -1, -1, -1, -1, 0], dtype=np.float32)
    high = np.array([2, 7, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    if source == 'official':
        stats_path = tmp_path / 'libero_native_frame_wise_relative_rot6d.json'
        stats_path.write_text(json.dumps({'global': {}, 'global_raw': {'q01': low.tolist(), 'q99': high.tolist()}}))
        stats = load_quantile_stats(stats_path, source='official')
    else:
        state_path = _write_lerobot_postprocessor(tmp_path, low, high)
        stats_st = load_quantile_stats(state_path, source='lerobot')
        stats_json = load_quantile_stats(tmp_path / 'policy_postprocessor.json', source='lerobot')
        stats_dir = load_quantile_stats(tmp_path, source='lerobot')
        np.testing.assert_array_equal(stats_st.low, stats_json.low)
        np.testing.assert_array_equal(stats_st.span, stats_dir.span)
        stats = stats_st

    raw = np.zeros((5, 10), dtype=np.float32)
    raw[:, :3] = [1.2, -1.1, .25]
    raw[:, 3:9] = as_6d(rodrigues(np.array([1, 0, 0]), 0.3))
    raw[:, -1] = [-0.1, 0, .5, 1, 1.1]
    normalized = normalize_actions(raw, stats)
    np.testing.assert_allclose(unnormalize_actions(normalized, stats), raw, atol=2e-7)
    commands = postprocess_actions(normalized, stats)
    np.testing.assert_allclose(commands[:, :3], raw[:, :3], atol=2e-7)
    np.testing.assert_allclose(commands[:, 3:6], np.tile([.3, 0, 0], (5, 1)), atol=2e-7)
    np.testing.assert_allclose(commands[:, -1], [1, 1, 0, -1, -1])
    assert commands.shape == (5, 7)


def test_lerobot_quantiles_zero_span_eps_and_source_isolation(tmp_path):
    # Zero-span dim gets replaced by eps=1e-8 (LeRobot) vs clamped to 1e-6 (official);
    # sub-1e-6 positive span (2e-7) is preserved by LeRobot's where(denom == 0, eps, denom).
    low = np.array([0.5, 0.0, -1, -1, -1, -1, -1, -1, -1, 0], dtype=np.float32)
    high = np.array([0.5, 2e-7, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    state_path = _write_lerobot_postprocessor(tmp_path, low, high, eps=1e-8)
    lr_stats = load_lerobot_quantile_stats(state_path)
    np.testing.assert_allclose(lr_stats.span[0], 1e-8, rtol=1e-6)
    np.testing.assert_allclose(lr_stats.span[1], 2e-7, rtol=1e-5)

    official_json = tmp_path / 'libero_native_frame_wise_relative_rot6d.json'
    official_json.write_text(json.dumps({'global_raw': {'q01': low.tolist(), 'q99': high.tolist()}}))
    off_stats = load_official_quantile_stats(official_json)
    np.testing.assert_allclose(off_stats.span[0], 1e-6, rtol=1e-6)
    np.testing.assert_allclose(off_stats.span[1], 1e-6, rtol=1e-6)

    # Cross-source mixing must be rejected.
    with pytest.raises(ValueError, match='policy_postprocessor'):
        load_quantile_stats(official_json, source='lerobot')
    with pytest.raises(ValueError, match='Official source requires'):
        load_quantile_stats(state_path, source='official')
    with pytest.raises(ValueError, match='Refusing LeRobot'):
        load_quantile_stats(tmp_path / 'policy_postprocessor.json', source='official')

    # Missing action keys or non-QUANTILES mode rejected.
    bad_st = tmp_path / 'bad.safetensors'
    save_file({'action.mean': np.zeros(10, dtype=np.float32)}, bad_st)
    with pytest.raises(ValueError, match=r'action\.q01'):
        load_lerobot_quantile_stats(bad_st)

    bad_dir = tmp_path / 'bad_mode'
    bad_dir.mkdir()
    _write_lerobot_postprocessor(bad_dir, low, high, norm_mode='MIN_MAX')
    with pytest.raises(ValueError, match='QUANTILES'):
        load_lerobot_quantile_stats(bad_dir)


def test_image_orientation_layout_and_validation():
    a = np.zeros((256, 256, 3), dtype=np.uint8)
    b = np.zeros_like(a)
    a[0, 1] = [1, 2, 3]
    b[10, 255] = [4, 5, 6]
    combined = preprocess_images(a, b)
    assert combined.shape == (256, 512, 3) and combined.flags.c_contiguous
    np.testing.assert_array_equal(combined[255, 254], [1, 2, 3])
    np.testing.assert_array_equal(combined[245, 256], [4, 5, 6])
    np.testing.assert_array_equal(preprocess_images(a, b, rotate_180=False)[:, :256], a)
    with pytest.raises(ValueError, match='HWC uint8'):
        preprocess_images(a[:-1], b)
    with pytest.raises(ValueError, match='HWC uint8'):
        preprocess_images(a.astype(float), b)


def test_caption_preserves_json_nvidia_and_lerobot_preprocessor(tmp_path):
    task = 'put the bowl on the plate'
    official = build_prompt(task, source='official')
    caption, end = json.JSONDecoder().raw_decode(official)
    assert official[end:] == ' The video is 0.8 seconds long and is of 20 FPS.'
    assert build_prompt(task, source='official', native_json_only=True) == official[:end]
    assert caption['actions'] == [{
        'time': '0:00-0:01', 'idle_frame': '0 out of 16.',
        'description': ('put the bowl on the plate. This video contains concatenated views from multiple camera '
                        'perspectives. The left half shows the third-person view; the right half shows the '
                        'wrist-mounted camera.'),
    }]
    assert caption['resolution'] == {'H': 192, 'W': 320} and caption['aspect_ratio'] == '16,9'

    # LeRobot policy_preprocessor.json cosmos3_prompt_processor
    pre_path = tmp_path / 'policy_preprocessor.json'
    pre_path.write_text(json.dumps({
        'name': 'policy_preprocessor',
        'steps': [
            {'registry_name': 'to_batch_processor', 'config': {}},
            {'registry_name': 'cosmos3_prompt_processor', 'config': {
                'view_description': 'The left half shows the third-person view; the right half shows the wrist-mounted camera.',
                'fps': 20.0, 'chunk_size': 16, 'use_state': False,
            }},
        ],
    }))
    pcfg = load_lerobot_prompt_config(tmp_path)
    lerobot_raw = build_prompt(task, source='lerobot', prompt_config=pcfg)
    assert lerobot_raw == build_prompt(task, source='lerobot')
    lerobot_caption = json.loads(lerobot_raw)
    assert lerobot_caption['actions'][0]['description'] == task + '.'
    assert 'left half' in lerobot_caption['cinematography']['framing']
    assert lerobot_caption['actions'][0]['idle_frame'] == '0 out of 16.'

    # Custom prompt config (e.g. use_state=True) follows processor_cosmos3.py formula
    custom_caption = json.loads(build_prompt(
        'close drawer?', source='lerobot',
        prompt_config={'view_description': 'Custom layout.', 'fps': 10.0, 'chunk_size': 16, 'use_state': True},
    ))
    assert custom_caption['actions'][0] == {
        'time': '0:00-0:02', 'description': 'close drawer?', 'idle_frame': '0 out of 17.',
    }
    assert custom_caption['duration'] == '1s' and custom_caption['fps'] == 10.0
    assert custom_caption['cinematography']['framing'].endswith('Custom layout.')

    # Cross-source prompt option mixing rejected
    with pytest.raises(ValueError, match='source="lerobot"'):
        build_prompt(task, source='official', prompt_config=pcfg)
    with pytest.raises(ValueError, match='source="official"'):
        build_prompt(task, source='lerobot', native_json_only=True)

    image = np.zeros((256, 512, 3), dtype=np.uint8)
    assert validate_observation({'prompt': official, 'observation/image': image}, structured=True)[1] is image
    assert validate_observation({'prompt': lerobot_raw, 'observation/image': image}, structured=True)[1] is image
    with pytest.raises(ValueError):
        validate_observation({'prompt': task, 'observation/image': image}, structured=True)


def test_install_rejects_incompatible_or_partial_source():
    with pytest.raises(ValueError, match='exactly one v0.34.0 anchor'):
        patch_source('def forward(req): pass\n')
    with pytest.raises(ValueError, match='partial'):
        patch_source(EDITS[0][1])


@pytest.mark.parametrize('source', ['official', 'lerobot'])
def test_openpi_wire_loopback(source):
    from websockets.sync.server import serve

    metadata = {'image_resolution': [256, 512], 'action_space': 'frame_wise_relative_rot6d',
                'action_horizon': 16, 'action_dim': 10, 'domain_id': 5,
                'normalized_actions': True, 'policy_variant': source}
    actions = np.arange(160, dtype=np.float32).reshape(1, 16, 10) / 160
    captured = []

    def server(ws):
        ws.send(msgpack.packb(metadata, use_bin_type=True))
        captured.append(msgpack.unpackb(ws.recv(), raw=False))
        ws.send(msgpack.packb({b'nd': True, b'data': actions.tobytes(), b'type': '<f4', b'kind': '',
                               b'shape': actions.shape}, use_bin_type=True))
        captured.append(msgpack.unpackb(ws.recv(), raw=False))
        ws.send(msgpack.packb({'status': 'reset successful'}))

    with serve(server, '127.0.0.1', 0) as service:
        port = service.socket.getsockname()[1]
        thread = Thread(target=service.serve_forever, daemon=True)
        thread.start()
        scene = np.zeros((256, 256, 3), dtype=np.uint8)
        uri = f'ws://127.0.0.1:{port}/v1/realtime/robot/openpi'
        with Cosmos3LiberoClient(uri, source=source, steps=10, timeout=5, seed=9) as client:
            actual = client.act(scene, scene + 20, 'close the drawer')
            client.reset()
    thread.join(5)
    np.testing.assert_array_equal(actual, actions[0])
    assert captured[0]['endpoint'] == 'infer' and captured[1] == {'endpoint': 'reset'}
    assert captured[0]['sampling_params'] == {'num_inference_steps': 10} and captured[0]['seed'] == 9
    assert captured[0]['prompt'] == build_prompt('close the drawer', source=source)
    message = captured[0]['observation/image']
    assert message[b'__ndarray__'] and message[b'shape'] == [256, 512, 3]
    pixels = np.frombuffer(message[b'data'], dtype=np.uint8).reshape(message[b'shape'])
    np.testing.assert_array_equal(pixels[:, 256:], scene + 20)
