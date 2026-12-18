#!/usr/bin/env python3
"""Single-chunk OpenPI client and LIBERO policy transforms (no Torch).

Supports two strictly separated checkpoint sources:
- ``official``: NVIDIA cosmos-framework LIBERO checkpoints (JSON ``global_raw``
  quantiles with 1e-6 clamp + structured JSON prompt with duration/FPS suffix).
- ``lerobot``: LeRobot Cosmos3 Edge/Nano LIBERO checkpoints (QUANTILES
  ``policy_postprocessor_step_0_unnormalizer_processor.safetensors`` with 1e-8
  zero-span replacement + ``policy_preprocessor.json`` ``cosmos3_prompt_processor``
  caption without text suffix).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import Lock

import msgpack
import numpy as np

OPENPI_PATH = '/v1/realtime/robot/openpi'
ACTION_SPACE = 'frame_wise_relative_rot6d'
VALID_SOURCES = ('official', 'lerobot')
FPS, ACTION_HORIZON, FRAME_COUNT, RAW_ACTION_DIM = 20, 16, 17, 10
OFFICIAL_QUANTILES_EPS = 1e-6  # cosmos-framework action_policy_server_libero clamp
LEROBOT_QUANTILES_EPS = 1e-8   # lerobot normalize_processor.py default eps
VIEW_DESCRIPTION = 'The left half shows the third-person view; the right half shows the wrist-mounted camera.'
CONCAT_TEMPLATE = 'This video contains concatenated views from multiple camera perspectives.'
WIRE_RESOLUTION = (256, 512)
CANVAS = (192, 320)
CONTENT = (160, 320)
LEROBOT_DEFAULT_PROMPT_CONFIG = {
    'view_description': VIEW_DESCRIPTION,
    'fps': float(FPS),
    'chunk_size': ACTION_HORIZON,
    'use_state': False,
}


def _validate_source(source: str) -> str:
    if source not in VALID_SOURCES:
        raise ValueError(f'Unknown checkpoint source: {source!r}; expected one of {VALID_SOURCES}')
    return source


def preprocess_images(agentview_rgb, wrist_rgb, *, rotate_180=True) -> np.ndarray:
    """Take raw simulator HWC RGB frames; output the uint8 256×512 wire image.

    Already-flipped LeRobot environment frames must use rotate_180=False.
    The server snaps the concatenated image using NVIDIA's Torch resize/pad.
    """
    views = [np.asarray(frame) for frame in (agentview_rgb, wrist_rgb)]
    for frame in views:
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
            raise ValueError(f'Expected 256×256 HWC uint8 RGB frames, got {frame.shape}, {frame.dtype}')
    if rotate_180:
        views = [frame[::-1, ::-1] for frame in views]
    return np.ascontiguousarray(np.concatenate(views, axis=1))


def load_lerobot_prompt_config(path: str | Path) -> dict:
    """Read the cosmos3_prompt_processor step from LeRobot's policy_preprocessor.json."""
    target = Path(path)
    if target.is_dir():
        target = target / 'policy_preprocessor.json'
    if target.suffix != '.json':
        raise ValueError(f'Expected policy_preprocessor.json or model directory, got {target}')
    data = json.loads(target.read_text())
    steps = data.get('steps') if isinstance(data, dict) else None
    step = next((s for s in (steps or ()) if isinstance(s, dict)
                 and s.get('registry_name') == 'cosmos3_prompt_processor'), None)
    if step is None:
        raise ValueError(f'Missing cosmos3_prompt_processor step in {target}')
    cfg = step.get('config', {})
    view_description = cfg.get('view_description')
    fps = cfg.get('fps')
    chunk_size = cfg.get('chunk_size')
    use_state = cfg.get('use_state', False)
    if (not isinstance(view_description, str) or not isinstance(fps, (int, float)) or fps <= 0
            or type(chunk_size) is not int or chunk_size <= 0 or not isinstance(use_state, bool)):
        raise ValueError(f'Invalid cosmos3_prompt_processor config in {target}: {cfg!r}')
    return {
        'view_description': view_description,
        'fps': float(fps),
        'chunk_size': chunk_size,
        'use_state': use_state,
    }


def build_prompt(task: str, *, source: str = 'official', native_json_only: bool = False,
                 prompt_config: dict | None = None) -> str:
    """Build the source-specific concat-view caption (never mixes official/LeRobot)."""
    _validate_source(source)
    if source == 'official' and prompt_config is not None:
        raise ValueError('prompt_config is only supported for source="lerobot"')
    if source == 'lerobot' and native_json_only:
        raise ValueError('native_json_only is only supported for source="official"')
    task = task.strip()
    if not task:
        return ''
    if source == 'official':
        duration = FRAME_COUNT / FPS
        # closed_loop_eval._augment_task_prompt_with_viewpoint: description is
        # appended to the task, then the server adds a separate framing field.
        for sentence in (CONCAT_TEMPLATE, VIEW_DESCRIPTION):
            if sentence not in task:
                task += (' ' if task.endswith('.') else '. ') + sentence
        if not task.endswith(('.', '!', '?')):
            task += '.'
        caption = json.dumps({
            'cinematography': {'framing': CONCAT_TEMPLATE},
            'actions': [{'time': f'0:00-0:{round(duration):02d}', 'description': task,
                         'idle_frame': f'0 out of {ACTION_HORIZON}.'}],
            'duration': f'{int(duration)}s',
            'fps': float(FPS),
            'resolution': {'H': CANVAS[0], 'W': CANVAS[1]},
            'aspect_ratio': '16,9',
        })
        if not native_json_only:
            # Bridge recipe option, not appended by the audited native JSON path.
            caption += f' The video is {duration:.1f} seconds long and is of {FPS} FPS.'
        return caption

    # LeRobot Cosmos3PromptProcessorStep.caption (processor_cosmos3.py:461-490).
    cfg = LEROBOT_DEFAULT_PROMPT_CONFIG if prompt_config is None else prompt_config
    view_description = cfg['view_description']
    fps = float(cfg['fps'])
    chunk_size = int(cfg['chunk_size'])
    use_state = bool(cfg.get('use_state', False))
    if not task.endswith(('.', '!', '?')):
        task = f'{task}.'
    duration = (chunk_size + 1) / fps
    rounded = round(duration)
    framing = ' '.join(text for text in (CONCAT_TEMPLATE, view_description.strip()) if text)
    return json.dumps({
        'cinematography': {'framing': framing},
        'actions': [{
            'time': f'0:00-{rounded // 60}:{rounded % 60:02d}',
            'description': task,
            'idle_frame': f'0 out of {chunk_size + int(use_state)}.',
        }],
        'duration': f'{int(duration)}s',
        'fps': float(int(fps)),
        'resolution': {'H': CANVAS[0], 'W': CANVAS[1]},
        'aspect_ratio': '16,9',
    })


@dataclass(frozen=True)
class QuantileStats:
    low: np.ndarray
    span: np.ndarray


def _build_quantile_stats(q01, q99, *, eps: float, replace_only_zero: bool) -> QuantileStats:
    lo = np.asarray(q01, dtype=np.float32)
    hi = np.asarray(q99, dtype=np.float32)
    if (lo.shape != (RAW_ACTION_DIM,) or hi.shape != lo.shape or not np.isfinite([lo, hi]).all()
            or np.any(hi < lo) or not np.isfinite(eps) or eps <= 0):
        raise ValueError('Expected finite and ordered 10-D q01/q99 action statistics')
    span = hi - lo
    denom = np.where(span == 0, eps, span) if replace_only_zero else np.maximum(span, eps)
    return QuantileStats(lo, denom.astype(np.float32, copy=False))


def load_official_quantile_stats(path: str | Path) -> QuantileStats:
    """Load official NVIDIA cosmos-framework LIBERO JSON stats (global_raw, eps=1e-6 clamp)."""
    target = Path(path)
    if target.is_dir() or target.suffix == '.safetensors':
        raise ValueError(f'Official source requires a cosmos-framework JSON stats file, got {target}')
    data = json.loads(target.read_text())
    if not isinstance(data, dict) or 'steps' in data or 'action' in data:
        raise ValueError(f'Refusing LeRobot processor JSON under source="official": {target}')
    stats = data.get('global_raw', data)
    if not isinstance(stats, dict) or 'q01' not in stats or 'q99' not in stats:
        raise ValueError(f'Expected global_raw.q01/q99 in official stats JSON: {target}')
    return _build_quantile_stats(stats['q01'], stats['q99'], eps=OFFICIAL_QUANTILES_EPS, replace_only_zero=False)


def _parse_lerobot_postprocessor_json(path: Path) -> tuple[Path, float]:
    data = json.loads(path.read_text())
    steps = data.get('steps') if isinstance(data, dict) else None
    step = next((s for s in (steps or ()) if isinstance(s, dict)
                 and s.get('registry_name') == 'unnormalizer_processor'), None)
    if step is None:
        raise ValueError(f'Not a LeRobot policy_postprocessor.json (missing unnormalizer_processor): {path}')
    cfg = step.get('config', {})
    if cfg.get('norm_map', {}).get('ACTION') != 'QUANTILES':
        raise ValueError(f'Expected LeRobot QUANTILES ACTION unnormalizer in {path}')
    filename = step.get('state_file', '')
    if not filename or Path(filename).name != filename:
        raise ValueError(f'Invalid LeRobot postprocessor state_file: {filename!r}')
    eps = float(cfg.get('eps', LEROBOT_QUANTILES_EPS))
    return path.parent / filename, eps


def load_lerobot_quantile_stats(path: str | Path, *, eps: float | None = None) -> QuantileStats:
    """Load LeRobot QUANTILES unnormalizer safetensors (normalize_processor.py state_dict format).

    Accepts a ``policy_postprocessor_step_0_unnormalizer_processor.safetensors`` file,
    a ``policy_postprocessor.json`` file, or a model directory containing both.
    Flat tensor keys follow LeRobot ``_NormalizationMixin.state_dict()``: ``action.q01``
    and ``action.q99``, with zero-span dimensions replaced by ``eps`` (default ``1e-8``).
    """
    from safetensors import safe_open

    target = Path(path)
    resolved_eps = eps
    if target.is_dir():
        json_path = target / 'policy_postprocessor.json'
        if not json_path.is_file():
            raise FileNotFoundError(f'Missing policy_postprocessor.json in {target}')
        state_path, cfg_eps = _parse_lerobot_postprocessor_json(json_path)
        if resolved_eps is None:
            resolved_eps = cfg_eps
    elif target.suffix == '.json':
        state_path, cfg_eps = _parse_lerobot_postprocessor_json(target)
        if resolved_eps is None:
            resolved_eps = cfg_eps
    elif target.suffix == '.safetensors':
        state_path = target
        sibling_json = target.with_name('policy_postprocessor.json')
        if sibling_json.is_file():
            ref_path, cfg_eps = _parse_lerobot_postprocessor_json(sibling_json)
            if ref_path.name == target.name and resolved_eps is None:
                resolved_eps = cfg_eps
        if resolved_eps is None:
            resolved_eps = LEROBOT_QUANTILES_EPS
    else:
        raise ValueError(f'LeRobot source requires .safetensors, policy_postprocessor.json, or model dir; got {target}')

    if not state_path.is_file():
        raise FileNotFoundError(f'Missing LeRobot unnormalizer safetensors: {state_path}')
    with safe_open(state_path, framework='numpy') as f:
        keys = set(f.keys())
        if not {'action.q01', 'action.q99'} <= keys:
            raise ValueError(f'Missing action.q01/action.q99 in LeRobot safetensors: {state_path}')
        q01 = f.get_tensor('action.q01')
        q99 = f.get_tensor('action.q99')
    return _build_quantile_stats(q01, q99, eps=float(resolved_eps), replace_only_zero=True)


def load_quantile_stats(path: str | Path, *, source: str = 'official', eps: float | None = None) -> QuantileStats:
    """Load action quantile stats strictly matching the selected checkpoint source."""
    _validate_source(source)
    if source == 'official':
        if eps is not None:
            raise ValueError('eps override is only supported for source="lerobot"')
        return load_official_quantile_stats(path)
    return load_lerobot_quantile_stats(path, eps=eps)


def _validate_vector(value, size):
    array = np.asarray(value)
    if array.shape[-1:] != (size,) or not np.isfinite(array).all():
        raise ValueError(f'Expected finite vectors with last dimension {size}, got {array.shape}')
    return array


def normalize_actions(actions, stats: QuantileStats) -> np.ndarray:
    actions = _validate_vector(actions, RAW_ACTION_DIM).astype(np.float32)
    return 2.0 * (actions - stats.low) / stats.span - 1.0


def unnormalize_actions(actions, stats: QuantileStats) -> np.ndarray:
    actions = _validate_vector(actions, RAW_ACTION_DIM).astype(np.float32)
    return (actions + 1.0) * 0.5 * stats.span + stats.low


def rot6d_to_axis_angle(rot6d) -> np.ndarray:
    """Column vectors + cross product -> SVD projection to SO(3) -> rotvec.

    Uses rotation-matrix diagonal branches for a stable quaternion near π
    (the skew/trace formula alone is undefined at exact half-turns).
    """
    rotation = _validate_vector(rot6d, 6).astype(np.float64)
    a, b = rotation[..., :3], rotation[..., 3:]
    matrix = np.stack((a, b, np.cross(a, b)), axis=-1)
    u, _, vh = np.linalg.svd(matrix)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vh) < 0, -1, 1)[..., None]
    matrices = (u @ vh).reshape(-1, 3, 3)
    output = np.empty((len(matrices), 3), dtype=np.float32)
    for n, m in enumerate(matrices):
        diag = np.diag(m)
        trace = diag.sum()
        pivot = int(np.argmax([*diag, trace]))
        q = np.empty(4)
        if pivot == 3:  # dominant w
            q[:3] = [m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1]]
            q[3] = 1.0 + trace
        else:  # dominant x, y or z
            i, j, k = pivot, (pivot + 1) % 3, (pivot + 2) % 3
            q[i], q[j], q[k] = 1.0 + 2.0 * m[i, i] - trace, m[j, i]+m[i, j], m[k, i]+m[i, k]
            q[3] = m[k, j] - m[j, k]
        q /= np.linalg.norm(q)
        if q[3] < 0:
            q = -q
        sin_half = np.linalg.norm(q[:3])
        output[n] = q[:3] * (2.0 if sin_half < 1e-12 else 2.0 * np.arctan2(sin_half, q[3]) / sin_half)
    return output.reshape(*rotation.shape[:-1], 3)


def postprocess_actions(normalized_actions, stats: QuantileStats) -> np.ndarray:
    """Normalized (…,10) -> LIBERO simulator (…,7), exactly one unnormalization."""
    actions = unnormalize_actions(normalized_actions, stats)
    rotation = rot6d_to_axis_angle(actions[..., 3:9])
    gripper = np.clip(1.0 - 2.0 * actions[..., 9:], -1.0, 1.0)
    return np.concatenate((actions[..., :3], rotation, gripper), axis=-1)


def _encode_numpy(obj):
    if isinstance(obj, np.ndarray) and obj.dtype.kind in 'biuf':
        return {b'__ndarray__': True, b'dtype': obj.dtype.str, b'shape': obj.shape, b'data': obj.tobytes()}
    raise TypeError(f'Unsupported OpenPI value: {type(obj)!r}')


def _decode_numpy(obj):
    def get(key, default=None):
        return obj.get(key, obj.get(key.encode(), default))

    if get('__ndarray__'):
        dtype_key, is_array = 'dtype', True
    elif all(get(k) is not None for k in ('nd', 'type', 'kind', 'data')):
        dtype_key, is_array = 'type', bool(get('nd'))
    else:
        return obj
    dtype = np.dtype(get(dtype_key))
    if dtype.kind not in 'biuf':
        raise ValueError(f'Unsupported NumPy action dtype: {dtype}')
    data = np.frombuffer(get('data'), dtype=dtype).copy()
    if not is_array:
        return data.item()
    return data.reshape(tuple(get('shape')))


def _unpack(frame):
    if not isinstance(frame, bytes):
        raise RuntimeError(f'OpenPI expected a binary frame; got {frame!r}')
    value = msgpack.unpackb(frame, raw=False, object_hook=_decode_numpy)
    if isinstance(value, dict) and (value.get('type') == 'error' or 'error' in value):
        raise RuntimeError(value.get('message', value.get('error', 'OpenPI error')))
    return value


class Cosmos3LiberoClient:
    """Synchronous OpenPI request/reply; act() returns normalized [16,10]."""

    def __init__(self, url='ws://127.0.0.1:8000' + OPENPI_PATH, *, source='official',
                 steps=None, timeout=120.0, rotate_180=True, native_json_only=False,
                 prompt_config: dict | None = None, seed=None):
        from websockets.sync.client import connect

        _validate_source(source)
        if source == 'official' and prompt_config is not None:
            raise ValueError('prompt_config is only supported for source="lerobot"')
        if source == 'lerobot' and native_json_only:
            raise ValueError('native_json_only is only supported for source="official"')
        env_steps = os.environ.get('COSMOS3_LIBERO_STEPS')
        self.steps = int(env_steps) if steps is None and env_steps else steps
        if self.steps is not None and (type(self.steps) is not int or self.steps not in (*range(8, 16), 30)):
            raise ValueError('Choose 30 standard steps or 8–15 experimental fast steps')
        self.source = source
        self.timeout = timeout
        self.rotate_180 = rotate_180
        self.native_json_only = native_json_only
        self.prompt_config = prompt_config
        self.seed = seed
        self._lock = Lock()
        self._stack = ExitStack()
        try:
            self._ws = self._stack.enter_context(connect(url, compression=None, open_timeout=timeout, max_size=2**20))
            self.metadata = _unpack(self._ws.recv(timeout=timeout))
            expected = {'image_resolution': list(WIRE_RESOLUTION), 'action_space': ACTION_SPACE,
                        'action_horizon': ACTION_HORIZON, 'action_dim': RAW_ACTION_DIM,
                        'domain_id': 5, 'normalized_actions': True, 'policy_variant': source}
            if not isinstance(self.metadata, dict) or any(self.metadata.get(k) != v for k, v in expected.items()):
                raise RuntimeError(f'Wrong LIBERO policy handshake: {self.metadata!r}; expected {expected!r}')
        except BaseException:
            self._stack.close()
            raise

    def _request(self, message):
        with self._lock:
            self._ws.send(msgpack.packb(message, default=_encode_numpy, use_bin_type=True))
            try:
                frame = self._ws.recv(timeout=self.timeout)
            except Exception:
                self._ws.close()  # cannot resynchronize after a timed-out request
                raise
        return _unpack(frame)

    def act(self, agentview_rgb, wrist_rgb, prompt: str | None = None) -> np.ndarray:
        message = {'endpoint': 'infer', 'observation/image': preprocess_images(
            agentview_rgb, wrist_rgb, rotate_180=self.rotate_180),
            'prompt': build_prompt(prompt or '', source=self.source,
                                   native_json_only=self.native_json_only,
                                   prompt_config=self.prompt_config)}
        if self.steps is not None:
            message['sampling_params'] = {'num_inference_steps': self.steps}
        if self.seed is not None:
            message['seed'] = self.seed
        result = self._request(message)
        if isinstance(result, dict):
            result = result.get('actions')
        if not isinstance(result, np.ndarray) or result.shape not in ((16, 10), (1, 16, 10)):
            raise RuntimeError(f'Expected normalized [16,10] actions; got {getattr(result, "shape", None)}')
        return _validate_vector(result.reshape(16, 10), 10).astype(np.float32, copy=False)

    def reset(self) -> None:
        if self._request({'endpoint': 'reset'}) != {'status': 'reset successful'}:
            raise RuntimeError('OpenPI reset failed')

    def close(self) -> None:
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    cli = argparse.ArgumentParser(description='Smoke-test one LIBERO OpenPI action chunk')
    cli.add_argument('--url', default='ws://127.0.0.1:8000' + OPENPI_PATH)
    cli.add_argument('--source', choices=VALID_SOURCES, default='official',
                     help='checkpoint source: official (cosmos-framework JSON) or lerobot (QUANTILES safetensors)')
    cli.add_argument('--prompt', default='pick up the black bowl and put it on the plate')
    cli.add_argument('--stats', type=Path,
                     help='optional: decode to 7-D commands (official JSON or LeRobot safetensors/postprocessor.json/dir)')
    cli.add_argument('--preprocessor', type=Path,
                     help='optional (lerobot only): policy_preprocessor.json or model dir for cosmos3_prompt_processor')
    cli.add_argument('--steps', type=int)
    cli.add_argument('--seed', type=int, default=42)
    cli.add_argument('--native-json-only', action='store_true',
                     help='official only: omit the duration/FPS sentence after the structured JSON')
    cli.add_argument('--agentview', type=Path)
    cli.add_argument('--wrist', type=Path)
    args = cli.parse_args()
    if bool(args.agentview) != bool(args.wrist):
        cli.error('specify both images or neither (synthetic smoke inputs)')
    if args.source == 'official' and args.preprocessor is not None:
        cli.error('--preprocessor is only valid with --source lerobot')
    if args.source == 'lerobot' and args.native_json_only:
        cli.error('--native-json-only is only valid with --source official')
    prompt_config = load_lerobot_prompt_config(args.preprocessor) if args.preprocessor else None
    if args.agentview:
        from PIL import Image
        images = []
        for path in (args.agentview, args.wrist):
            with Image.open(path) as im:
                images.append(np.array(im.convert('RGB')))
    else:
        images = [np.full((256, 256, 3), level, dtype=np.uint8) for level in (80, 160)]
    with Cosmos3LiberoClient(args.url, source=args.source, steps=args.steps, seed=args.seed,
                             native_json_only=args.native_json_only, prompt_config=prompt_config) as client:
        normalized = client.act(*images, args.prompt)
        print('Normalized:', normalized.shape, 'range:', float(normalized.min()), float(normalized.max()))
        if args.stats:
            commands = postprocess_actions(normalized, load_quantile_stats(args.stats, source=args.source))
            print('LIBERO commands:', commands.shape, 'first:', commands[0].tolist())


if __name__ == '__main__':
    main()
