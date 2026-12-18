#!/usr/bin/env python3
"""Apply the small LIBERO dispatch adapter to a v0.34.0 install or source copy."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

MODULE = 'diffusion/models/cosmos3/pipeline_cosmos3.py'
MARKER = '# skydive-libero-openpi-v0.34.0'

# Exact anchors from tag v0.34.0 (06a2882); do not silently patch another release.
EDITS = (
    (
        '        robolab_inputs = self._build_robolab_policy_inputs(sp, prompt_data, getattr(req, "request_id", None))\n',
        f'''        {MARKER}
        extra = sp.extra_args or {{}}
        robot_obs = extra.get("robot_obs")
        libero_openpi = extra.get("libero_openpi_bridge") is True and robot_obs is not None
        libero_image_size = None
        if libero_openpi:
            from libero_openpi_adapter import build_libero_scheduler, prepare_openpi_video

            prompt, policy_video, libero_image_size = prepare_openpi_video(
                robot_obs, structured=extra.get("format_prompt_as_json") is True
            )
            prompt_data = {{"prompt": prompt, "additional_information": {{"preprocessed_video": policy_video}}}}
            robolab_inputs = None
        else:
            robolab_inputs = self._build_robolab_policy_inputs(sp, prompt_data, getattr(req, "request_id", None))
''',
    ),
    (
        '''        seed = self._resolve_seed(sp, generator)
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # --- Format prompts & tokenize''',
        '''        seed = self._resolve_seed(sp, generator)
        if libero_openpi and sp.seed is None and generator is None:
            seed = next_robolab_seed(extra, robot_obs, getattr(req, "request_id", None))
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # --- Format prompts & tokenize''',
    ),
    (
        '''        cond_ids, cond_mask, uncond_ids, uncond_mask = self._format_and_tokenize_prompts(
            prompt,
            negative_prompt,
            num_frames,
            frame_rate,
            height,
            width,
            max_sequence_length,
            sp,
            use_system_prompt,
            is_t2i=is_t2i,
        )''',
        '''        if libero_openpi:
            # Caller already applied LIBERO caption rules. Do not rewrite its JSON duration/aspect ratio.
            cond_ids, cond_mask = self._tokenize_prompt(prompt, max_sequence_length)
            uncond_ids, uncond_mask = self._tokenize_prompt("", max_sequence_length)
        else:
            cond_ids, cond_mask, uncond_ids, uncond_mask = self._format_and_tokenize_prompts(
                prompt,
                negative_prompt,
                num_frames,
                frame_rate,
                height,
                width,
                max_sequence_length,
                sp,
                use_system_prompt,
                is_t2i=is_t2i,
            )''',
    ),
    (
        '''                num_frames,
                generator,
            )
            image_latent = condition_latents[:, :, 0:1]
        elif is_v2v:''',
        '''                num_frames,
                generator,
                image_size=libero_image_size,
            )
            image_latent = condition_latents[:, :, 0:1]
        elif is_v2v:''',
    ),
    (
        '''        def _run_diffusion(start_latents):
            self._set_timesteps(
                num_inference_steps,
                device=self.device,
                shift=self._current_flow_shift,
            )
            scheduler = self.scheduler
''',
        '''        def _run_diffusion(start_latents):
            if libero_openpi:
                # Use the same fresh Flow-UniPC scheduler as native RoboLab, not the export's Karras approximation.
                scheduler = build_libero_scheduler(num_inference_steps, flow_shift_target, self.device)
            else:
                self._set_timesteps(
                    num_inference_steps,
                    device=self.device,
                    shift=self._current_flow_shift,
                )
                scheduler = self.scheduler
''',
    ),
    (
        '''        # --- Decode ---
        if _is_rank_zero():
            logger.info("Decoding video...")''',
        '''        if libero_openpi:
            if action_latents is None or raw_action_dim != 10 or domain_id != 5:
                raise ValueError("Invalid LIBERO OpenPI deploy: expected action width 10 and domain 5.")
            action = action_latents[:, :, :raw_action_dim].detach().float().cpu()
            if tuple(action.shape) != (1, 16, 10):
                raise ValueError(f"Expected one LIBERO chunk of shape [1,16,10], got {tuple(action.shape)}")
            return DiffusionOutput(
                output={"payload": {"actions": action}, "metadata": {"common": {"action_only_output": True}}},
                stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
            )

        # --- Decode ---
        if _is_rank_zero():
            logger.info("Decoding video...")''',
    ),
)


def patch_source(source: str) -> str:
    if MARKER in source:
        if not all(after in source for _, after in EDITS):
            raise ValueError('Found a partial or modified LIBERO adapter')
        return source
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError(f'Expected exactly one v0.34.0 anchor: {before.strip()!r}')
        source = source.replace(before, after, 1)
    compile(source, MODULE, 'exec')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir', type=Path, help='vllm_omni package directory; default: installed location')
    parser.add_argument('--check', action='store_true', help='verify all source anchors without writing')
    args = parser.parse_args()
    if args.package_dir is None:
        spec = importlib.util.find_spec('vllm_omni')
        if spec is None or not spec.submodule_search_locations:
            parser.error('vllm_omni is not installed')
        args.package_dir = Path(next(iter(spec.submodule_search_locations)))
    path = args.package_dir / MODULE
    source = path.read_text()
    patched = patch_source(source)
    if not args.check and source != patched:
        path.write_text(patched)
    print(f'{"Checked" if args.check else "Installed"} LIBERO OpenPI adapter: {path}')


if __name__ == '__main__':
    main()
