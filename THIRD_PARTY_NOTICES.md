# Third-party notices

The code in this repository is under the MIT license (`LICENSE`), except for the files below.

| Files | Origin | License |
|---|---|---|
| `cwm/sims/vendor/pusht_env.py` | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm), adapted from [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) | MIT (`cwm/sims/vendor/LICENSE.dino_wm`) |
| `assets/bluerov2_meshes/*.stl` | BlueROV2 model of [patrickelectric/bluerov_ros_playground](https://github.com/patrickelectric/bluerov_ros_playground) | LGPL-3.0 (`assets/bluerov2_meshes/README.md`) |

No pretrained weights, behavior policies or datasets are included. `experiments/1_checkpoints/download.py` and
`experiments/2_data/corpora.py` fetch them from their hosts, and they keep their own licenses:

| Weights or data | License |
|---|---|
| MAE ViT-B/16 (`timm/vit_base_patch16_224.mae`), the paper's main encoder | CC-BY-NC-4.0 |
| DINOv2 ViT-S/B | Apache-2.0 |
| DINOv3 ViT-B | DINOv3 License |
| SigLIP 2 and CLIP ViT-B | Apache-2.0 |
| EVA-02 ViT-B | MIT |
| V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`) | see its model card |
| Push-T behavior policy `lerobot/diffusion_pusht` | Apache-2.0 |
| Ball-in-Cup behavior policy `qgallouedec/ddpg-BallInCupDMC-v0` | No license stated on the model card |
| OGBench visual stitch datasets | see [seohongpark/ogbench](https://github.com/seohongpark/ogbench) |
| LeWM Push-T dataset (`galilai-group/lewm-pusht`) | see its dataset card |

The simulators are used as installed packages and keep their licenses: gymnasium-robotics, dm_control and MuJoCo
(Apache-2.0), highway-env (MIT), SoftGym (Apache-2.0) with NVIDIA FleX (NVIDIA license), pymunk (MIT), and LeRobot
(Apache-2.0) for the Push-T behavior policy.
