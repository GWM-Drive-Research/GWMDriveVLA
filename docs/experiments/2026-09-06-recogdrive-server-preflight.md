# ReCogDrive server preflight, 2026-09-06

Status: real NAVSIM input preparation passed; official-weight inference blocked
by incomplete weight downloads. No prediction file, PDMS score, training result
or upstream parity claim was produced.

## Isolation and source

- Host: `vlaH20`, login `pinhan.fu`.
- Dedicated checkout: `$HOME/GWM-Drive-VLA-recogdrive-smoke`.
- Code: `feat/recogdrive-minddrive-integration`,
  `0461527492780738d1d9b233b3201394b91cc3fe`.
- Dedicated environment: `$HOME/miniforge3/envs/recogdrive`, cloned from
  `cwmdrivevla` before making package changes.
- NAVSIM 1.1.0 source: the ReCogDrive repository at
  `6b8d8f5e01346c71094651c81dcaf66405dbc04e`.
- nuPlan 1.2.0 source: official tag `nuplan-devkit-v1.2`, commit
  `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`.

Source archives were transferred from the Mac; large model files were not
stored on the Mac. No other model package, shared Trainer, shared dataset,
coworker checkout or existing model environment was edited. The original
`cwmdrivevla` environment still reports torch 2.1.2, torchvision 0.16.2 and
transformers 4.39.3.

## Runtime evidence

| Item | Observed value |
|---|---|
| Python | 3.10.20 |
| GPU inventory | 8 NVIDIA H20, 97871 MiB each |
| NVIDIA driver | 570.158.01 |
| Torch build / CUDA runtime | 2.4.1+cu121 / 12.1 |
| torchvision | 0.19.1 |
| transformers / tokenizers | 4.45.2 / 0.20.3 |
| diffusers / timm | 0.32.2 / 1.0.12 |
| accelerate / numpy | 1.13.0 / 1.26.4 |
| Pillow / einops / sentencepiece | 12.2.0 / 0.8.2 / 0.1.99 |
| hydra-core / omegaconf | 1.3.2 / 2.3.0 |
| pytest | 8.3.5 |
| CUDA BF16 matrix multiplication | finite result on GPU 0 |
| `nvcc --version` | command not found in this SSH shell |

The initial torch 2.1.2 environment failed one interface test because the
current shared Trainer calls `torch.amp.GradScaler`. Only the new environment
was upgraded. The torch 2.4.1 / torchvision 0.19.1 / CUDA 12.1 combination is
listed in the [official PyTorch version matrix](https://pytorch.org/get-started/previous-versions/).
Packages were installed through the Tsinghua PyPI mirror.

This is a minimal prediction-preflight environment, not a complete upstream
training/scoring installation. `pip check` still exits 1: the upstream NAVSIM
distribution declares uninstalled training/dashboard/scoring dependencies and
older hydra/opencv/setuptools pins; the cloned DeepSpeed package also declares
a missing `pynvml`. These warnings are preserved in `pip-check.txt`, not hidden.
No claim is made that PDMS, Lightning, DeepSpeed or FlashAttention is validated.
The pinned VLM code provides its own eager-attention fallback when FlashAttention
is absent (`modeling_internvl_chat.py:55`, `modeling_intern_vit.py:26`). That
fallback has been inspected, but not exercised with the released VLM weights.

## Executed checks

```bash
python -m pytest -q tests/test_recogdrive_integration.py tests/test_new_vla_checkpoint.py
# 32 passed in 19.46s, after the Torch upgrade
```

These are interface/checkpoint-policy tests, including a reduced-dimension
native planner test. They do not load the official 2B model.

The shared NAVSIM dataset and the real ReCogDrive image/prompt processor also
processed two actual samples successfully, both before and after upgrading
Torch. No model was constructed in this data preflight.

- Log root: `/file_system/goosefsx/public_data/dataset/navsim/dataset/navsim_logs/test`.
- Sensor root: `/file_system/goosefsx/public_data/navsim_test/navsim-main/download/test_sensor_blobs/test`.
- Log: `2021.05.25.14.16.10_veh-35_00083_00485`.
- Sample IDs: `c600bf33d70453c4`, `6ce25b12331255c3`.
- For each sample: image tensor `[9,3,448,448]`, history `[1,4,3]`,
  navigation `[1,4]`, status `[1,8]`; all finite.
- Both commands are `[0,1,0,0]`; current-ego history ends at `[0,0,0]`.
- No trajectory ground truth is placed in the evaluation model input.

These are the first two eligible scenes in a fixed log, not an official
navtest token-list evaluation or a representative driving-quality sample.
Use the official split/token filter before any parity or PDMS experiment.

## Assets and network blocker

VLM repository: [owl10/ReCogDrive-VLM-2B](https://huggingface.co/owl10/ReCogDrive-VLM-2B/tree/16873acca08e3c04ab229b3d973f39aeba9db68d),
revision `16873acca08e3c04ab229b3d973f39aeba9db68d`.

- All 13 required small configuration, tokenizer, custom-code and README files
  were transferred to the dedicated weight directory.
- Offline configuration/tokenizer loading passed: `InternVLChatConfig`,
  hidden size 1536, `Qwen2Tokenizer`, `<IMG_CONTEXT>` token ID 151667.
- `model.safetensors`: 4,178,048,344 bytes, not downloaded.
- Expected SHA256:
  `79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c`.

Planner repository: [owl10/ReCogDrive-2B-IL](https://huggingface.co/owl10/ReCogDrive-2B-IL/tree/0fa96f2159d5bc0f816ecd3818f00541db9db6ff),
revision `0fa96f2159d5bc0f816ecd3818f00541db9db6ff`.

- `ReCogDrive_Diffusion_Planner_2B_IL.ckpt`: 412,357,272 bytes expected.
- Expected SHA256:
  `4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443`.
- A resumable `.partial` file contains 13,631,488 bytes. It is not a valid
  checkpoint and must not be renamed or used before size/hash verification.

Direct server HTTPS requests to Hugging Face and hf-mirror failed. Resolving
the public file locally and contacting `us.aws.cdn.hf.co` from the server also
timed out. SSH reverse-forward requests were rejected. A local HTTP-to-SSH
streaming transfer delivered 13 MiB in 150.4 seconds, about 91 kB/s end to end.
A separate local 4 MiB download-only probe reached about 1.58 MB/s; local
download speed must not be reported as server transfer speed. At the observed
end-to-end rate the two large files would require roughly 14 hours.

The bounded transfer probe was stopped and the partial file retained. At the
end of that preflight there was no unattended weight download or inference job.
The weight download was subsequently resumed; see the timestamped update below.

## Attempted inference and next gate

Machine paths and the two-sample limit are stored in the ignored local override
`cfgs/local/recogdrive-vlah20-smoke.yaml` on both machines. The real entry point
was invoked:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python tools/eval.py --config cfgs/recogdrive/navsim_inference.yaml \
  --config cfgs/local/recogdrive-vlah20-smoke.yaml --predict-only \
  --output-dir output/recogdrive/smoke-20260906
```

It correctly stopped at `ModelConfigError: ReCogDrive planner checkpoint does
not exist`, before constructing the model. Thus this is not a successful
two-sample prediction run. It did not fall back to random weights or fake VLM
features.

Next: obtain and verify both pinned weight files, inspect the remaining custom
model code before loading, then rerun two seeded samples on a freshly checked
idle GPU. Verify two finite `[8,3]` predictions at 0.5 s in forward/left/CCW
coordinates. Only then proceed to 100 official tokens with upstream parity,
followed by PDMS after the scoring environment and metric cache are validated.

Raw preflight artifacts are in `output/recogdrive/preflight-20260906/` on both
machines: `data_preflight.json`, `environment.json`, `pip-freeze.txt` and
`pip-check.txt`. Environment JSON explicitly records `model_inference_run: false`.

## Download resumed, 2026-09-06 23:14 CST

The earlier 150-second probe was not a continuous background download. After
clarifying that stop, a persistent download job was started from the saved
13,631,488-byte planner offset. By 23:15 CST the server file had grown to
28,704,768 bytes. This update does not claim the weight download is complete.

- Local user-session job: `com.gwm.recogdrive.weights.20260906`, managed by
  macOS launchd with `KeepAlive=false` and an idle-sleep inhibitor.
- Live status and logs: `output/recogdrive/download-20260906/{state.json,download.log,download.err}`
  in the local checkout. Treat these as authoritative for current progress;
  the earlier preflight JSON is an immutable snapshot of the prior test.
- The job streams the pinned planner and VLM weight files through SSH in
  bounded byte ranges. Remote partial files survive interruption; completed
  files must match the expected size and SHA256 before being renamed.
- Up to eight consecutive transient failures are retried, with a fresh remote
  offset check each time. A terminal error is recorded as `status: failed`;
  the job does not silently keep reporting success or download completion.
- This is local-to-server relay, not a server-only autonomous download. Keep
  the Mac awake, online and logged in. Closing the lid, rebooting, losing the
  SSH connection or logging out can interrupt it and require reconnection.
  No login password is saved in the scripts or job configuration.
- When both hashes pass, the job records `status: complete` and exits. It does
  not launch model inference automatically.

## Failure identified and transfer resumed, 2026-09-14

The September 6 job did not keep downloading throughout the following week.
Its last failure was recorded on September 7 around 03:00 CST: an SSH channel
returned empty status output after a broken pipe, and JSON decoding escaped
the transient-error retry handler. The planner had already completed with the
expected size and SHA256; the VLM remained partial near 1.35 GB.

The local transfer utility now validates receiver responses and handles empty
or malformed JSON as a transient transport failure. It rechecks the remote
offset before resuming; it does not blindly append or skip final hash checks.
After reconnecting SSH and restarting the existing launchd job, the remote VLM
partial grew past 2.54 GB of 4,178,048,344 bytes. This is a dated progress
observation, not a claim of completed transfer or released-weight inference.
No model algorithm, simulator job or other user's environment was modified.

## Weights verified and prediction smoke passed, 2026-09-14

At 17:01 CST the download worker recorded `status: complete` and
`all_assets_sha256_verified: true`. Both pinned files match the sizes and hashes
listed above. No multi-gigabyte checkpoint was stored on the Mac.

Two real predictions were subsequently produced through the public evaluation
entry point from the separate `~/GWM-Drive-VLA-research-readiness` checkout.
The first restricted planner load correctly rejected OmegaConf metadata; after
verifying the official file and inspecting its pickle globals without executing
them, an explicit local `MODEL.TRUST_CHECKPOINT: true` override was used. The
default remains restricted, and state-dict key/shape matching remains strict.
See the [September 14 record](2026-09-14-research-readiness.md) for artifacts and
limitations. The old preflight JSON and the download worker's
`model_inference_run: false` are historical/job-specific records, not the later
manual prediction run's status.
