# Third-party notices

Initial license review date: **2026-11-30**. Original framework code uses Apache-2.0.
Upstream components retain their own terms and copyright notices; the root
license does not relicense them. This review concerns source redistribution,
not permission to distribute model weights, datasets or simulator assets.

## Model sources

| Component | Source license | Included here | Evidence / disposition |
|---|---|---|---|
| AutoVLA | Academic Software License | Yes, with permission | [Upstream](https://github.com/ucla-mobility/AutoVLA), [retained license](gwmdrivevla/models/autovla/LICENSE) and [attribution](gwmdrivevla/models/autovla/NOTICE). The permission covers inclusion in this source release. The license governs downstream use. |
| DriveMoE | No redistribution grant verified | No | [Upstream](https://github.com/Thinklab-SJTU/DriveMoE); pinned source e39df2f has no retained repository license; LICENSE / LICENSE.md / LICENSE.txt were not found upstream. No explicit redistribution grant was verified. Excluded from the OpenSource edition. |
| OpenDriveVLA | Apache-2.0 | Yes | [License](https://github.com/DriveVLA/OpenDriveVLA/blob/10e8095bc618d508cb70cca37b6956ac4db6e9f3/LICENSE) |
| UniDriveVLA | Apache-2.0 | Yes | [License](https://github.com/xiaomi-research/unidrivevla/blob/a93c175af893b35dc16618e659eca4d18bb1ec86/LICENSE.txt) |
| DriveBase / DriveBase+ | Apache-2.0 | Yes | GWM-Drive-Research implementation; ReCogDrive planner retains its Apache-2.0 license; source provenance is recorded in `gwmdrivevla/models/drivebase/native/SOURCES.json`. |
| ReCogDrive | Apache-2.0 | Yes | [License](https://github.com/xiaomi-research/recogdrive/blob/6b8d8f5e01346c71094651c81dcaf66405dbc04e/LICENSE) |
| MindDrive | Apache-2.0 + embedded NVIDIA noncommercial / MIT / BSD terms | Yes, under component terms | [License](https://github.com/xiaomi-mlab/MindDrive/blob/1a4085dab1c20895a0c8d2b67b4f8e65712fa8de/LICENSE) |
| Qwen-Drive | Apache-2.0 | Yes | [License](https://github.com/QwenLM/Qwen-Drive-1.0/blob/28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0/LICENSE); necessary planning source bundled; weights external. |
| WAM-Flow | Mixed Apache-2.0 / CC BY-NC 4.0 / MIT | Yes, under component terms | Root Apache-2.0; embedded [Meta Flow Matching](gwmdrivevla/models/wamflow/native/flow_matching/LICENSE) is CC BY-NC 4.0 (noncommercial); Janus-derived files are MIT. Original licenses, attribution and modification notices are retained. The complete runtime is not licensed under Apache-2.0 alone. |
| TransFuser / AlpaSim | Apache-2.0 | Yes | [License](https://github.com/NVlabs/alpasim/blob/20235345d7ea9eed5d5156099cf219cd35b2e4dc/e2e_challenge/sample_submission_simscale_navsim_transfuser/navsim_transfuser_challenge/simscale_ltf/LICENSE); [SimScale license](https://github.com/OpenDriveLab/SimScale/blob/main/LICENSE) and retained model-local license also apply. |
| Alpamayo 2 Edge | Apache-2.0 code; OpenMDW-1.1 weights | Framework adapter only; SDK and assets external | [Official SDK](https://github.com/NVlabs/alpamayo2-edge/tree/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e); [model card and weight terms](https://huggingface.co/nvidia/Alpamayo2-Edge). PhysicalAI-AV access and data terms apply separately. |


## Bundled dependencies and modifications

- **OpenMMLab / MMCV / MMDetection3D:** main source Apache-2.0, with
  embedded NVIDIA noncommercial, MIT and BSD components listed below.
  Original file headers and model-local sources are retained. See [MMCV license](licenses/MMCV-Apache-2.0.txt)
  and the [MMDetection3D license](gwmdrivevla/vendor/mmdetection3d_1_0_0rc6/LICENSE).
- **UniAD and LLaVA-derived code:** Apache-2.0; retain OpenDriveLab, LLaVA and
  Hugging Face/Qwen attributions in the source. [LLaVA license](licenses/LLaVA-Apache-2.0.txt).
- **Salesforce Q-Former:** the OpenDriveVLA resampler carries BSD-3-Clause headers;
  the complete [LAVIS license](licenses/LAVIS-BSD-3-Clause.txt) is provided.
- **MapTR-derived map utilities:** [MIT license](licenses/MapTR-MIT.txt), with
  upstream copyright headers retained where present.
- **CARLA Leaderboard / ScenarioRunner:** main source MIT; the vendored
  `py_trees_port.py` backport is BSD-3-Clause. Each runtime directory retains
  its LICENSE; the backport license is included below. CARLA assets are external.
- **AlpaSim / SimScale LTF:** Apache-2.0. The model and simulator directories
  retain their original LICENSE and source/modification notices.

Framework adaptations change package imports, model construction, sample/prediction
conversion and execution entry points. Model-specific NOTICE files describe their
adaptations. Files changed for the GWMDriveVLA namespace carry modification notices;
the original copyright and license headers remain in place.

## NVIDIA operators in MindDrive

Under `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/pytorch/`:

| Source files | Retained terms |
|---|---|
| `fused_bias_leakyrelu.cpp`, `upfirdn2d.cpp` | [NVIDIA 2021 StyleGAN2-ADA](licenses/NVIDIA-StyleGAN2-ADA.txt) |
| `cuda/fused_bias_leakyrelu_cuda.cu`, `cuda/upfirdn2d_kernel.cu` | [NVIDIA 2019 Source Code License-NC](licenses/NVIDIA-StyleGAN2-License-NC.txt) |

Both licenses permit reproduction, modification and redistribution under
their stated conditions, including same-license distribution, full license
text and retained notices. Use is limited to **noncommercial research and
evaluation**. These files and derivatives are not relicensed by the framework
Apache-2.0 license; no operator mathematics were changed for this release.

## Nested source attributions

The following terms apply in addition to the main repository licenses.
Source links and copyright notices are retained. Some vendored dependencies
do not identify their exact imported revision; the corresponding full upstream
texts are included without asserting a missing revision.

| Component / affected source | Full license |
|---|---|
| **OpenAI CLIP** — `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/dev_eva_clip/eva_clip/model.py`; `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/dev_eva_clip/eva_clip/openai.py`; `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/dev_eva_clip/eva_clip/tokenizer.py` | [MIT](licenses/CLIP-MIT.txt) |
| **EVA / EVA-CLIP** — `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/eva_clip/eva_vit.py`; `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/eva_clip/eva_clip_processors.py`; `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/dev_eva_clip/eva_vit.py` | [MIT](licenses/EVA-MIT.txt) |
| **BEiT / UniLM** — `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/eva_clip/eva_vit.py`; `gwmdrivevla/models/minddrive/native/mmcv/models/utils/layer_decay_optimizer_constructor.py` | [MIT](licenses/UniLM-BEiT-MIT.txt) |
| **OpenCLIP** — `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/dev_eva_clip/eva_clip/pretrained.py`; `gwmdrivevla/models/opendrivevla/llava/model/multimodal_encoder/dev_eva_clip/eva_clip/` | [MIT](licenses/OpenCLIP-MIT.txt) |
| **flamingo-pytorch** — `gwmdrivevla/models/opendrivevla/llava/model/multimodal_resampler/perceiver.py` | [MIT](licenses/flamingo-pytorch-MIT.txt) |
| **LlamaGen** — `gwmdrivevla/models/wamflow/native/fudoki/vq_model.py` | [MIT](licenses/LlamaGen-MIT.txt) |
| **taming-transformers** — `gwmdrivevla/models/wamflow/native/fudoki/vq_model.py`; `gwmdrivevla/models/unidrivevla/nuscenes/projects/mmdet3d_plugin/unidrivevla/vae/quantizer.py`; `gwmdrivevla/models/unidrivevla/bench2drive/projects/mmdet3d_plugin/models/vae/quantizer.py` | [MIT](licenses/taming-transformers-MIT.txt) |
| **LightningDiT** — `gwmdrivevla/models/recogdrive/native/recogdrive_dit.py` | [MIT](licenses/LightningDiT-MIT.txt) |
| **Argoverse trajectory metrics** — `gwmdrivevla/models/minddrive/native/mmcv/core/evaluation/metric_motion.py` | [MIT](licenses/Argoverse-MIT-and-Apache-2.0.txt) |
| **Pointnet2.PyTorch** — `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/pytorch/ball_query.cpp`; `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/pytorch/furthest_point_sample.cpp` | [MIT](licenses/Pointnet2-PyTorch-MIT.txt) |
| **CornerNet-Lite** — `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/pytorch/corner_pool.cpp` | [BSD-3-Clause](licenses/CornerNet-Lite-BSD-3-Clause.txt) |
| **Pytorch-Correlation-extension** — `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/common/cuda/correlation_cuda.cuh`; `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/pytorch/cuda/correlation_cuda.cu` | [MIT](licenses/Pytorch-Correlation-extension-MIT.txt) |
| **SemSeg** — `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/pytorch/psamask.cpp` | [MIT](licenses/SemSeg-MIT.txt) |
| **Microsoft Deformable-ConvNets** — `gwmdrivevla/models/minddrive/native/mmcv/layers/csrc/deformable/deform_conv_cuda_kernel.cu`; `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/common/cuda/deform_conv_cuda_kernel.cuh`; `gwmdrivevla/models/minddrive/native/mmcv/ops/csrc/common/cuda/modulated_deform_conv_cuda_kernel.cuh` | [MIT](licenses/Deformable-ConvNets-MIT.txt) |
| **RRPN-revise** — `gwmdrivevla/models/minddrive/native/mmcv/core/evaluation/kitti_utils/rotate_iou.py`; `gwmdrivevla/vendor/mmdetection3d_1_0_0rc6/mmdet3d/core/evaluation/kitti_utils/rotate_iou.py` | [MIT with bundled Caffe BSD notice](licenses/RRPN-revise-MIT-and-BSD.txt) |
| **py_trees backport** — `gwmdrivevla/simulation/bench2drive/runtime/_vendor/scenario_runner/srunner/tools/py_trees_port.py` | [BSD-3-Clause](licenses/py_trees-BSD-3-Clause.txt) |
| **MinkowskiEngine** — `gwmdrivevla/vendor/mmdetection3d_1_0_0rc6/mmdet3d/models/backbones/mink_resnet.py` | [MIT](licenses/MinkowskiEngine-MIT.txt) |
| **Stable-Baselines3-derived replay buffers** — `gwmdrivevla/models/minddrive/native/mmcv/runner/buffers.py`; `gwmdrivevla/models/minddrive/native/mmcv/runner/buffers_all.py` | [MIT](licenses/Stable-Baselines3-MIT.txt) |
| **PAN.pytorch** — MindDrive `native/mmcv/ops/csrc/pytorch/pixel_group.cpp` and `native/mmcv/ops/csrc/pytorch/cpu/pixel_group.cpp` | [Apache-2.0](licenses/PAN-pytorch-Apache-2.0.txt) |
| **Meta Flow Matching** — WAM `native/flow_matching/` and `native/fudoki/eval_loop.py` | [CC BY-NC 4.0](gwmdrivevla/models/wamflow/native/flow_matching/LICENSE) |

Pointnet2-derived query/group/interpolation kernels throughout MindDrive
`native/mmcv/ops/csrc/` retain the same Pointnet2 MIT terms; the table identifies
their entry files. UniDriveVLA VAE source and WAM VQ source retain their
taming-transformers notices. Original embedded Caffe BSD notices are preserved.

## External assets

nuScenes, nuPlan/OpenScene/NAVSIM, Bench2Drive and Waymo data are not bundled.
Pretrained VLMs, planners, tokenizers, simulator binaries and generated features
must be obtained separately. Review the terms of the specific asset revision;
an Apache-2.0 source repository does not establish a checkpoint's license.

OpenStereo is acknowledged for documentation and repository organization.
Its model implementations and artwork are not redistributed in this release.
