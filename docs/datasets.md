# Real-world datasets

Research for #19. Checked 2026-12-24 against the official file lists, licence files and repos linked below. Nothing here has been used for training yet.

## Recommendation: nuScenes key frames, front camera only

- **Its commands don't leak the label.** The CAN bus expansion includes the route the driver was told to follow, so "turn left" can come from the plan. None of the other candidates' files we looked at include a planned route, so commands there would probably have to be worked out from where the car later went.
- **People wrote instructions for it.** doScenes covers 596 of the 850 trainval scenes.
- **It fits.** About 5 GB of images to archive (estimate), and probably under 1 GB as 400×225 shards.
- **It has telemetry.** 50 Hz pose, speed, acceleration and yaw rate.

Limits to keep in mind:

- **Non-commercial only** (CC BY-NC-SA 4.0 plus Motional's own terms). Weights trained on it should be labelled that way.
- **Small.** 850 scenes of about 20 s is roughly 4.7 hours, at 2 images per second. CARLA is recorded at 5 per second, so don't mix the two for the temporal model (#17) without handling that.
- **Few drives.** The 850 scenes come from 68 drives, and a drive never gets split up, so `val` is only 33 scenes with split file v1. Read real-world validation numbers with that in mind.
- **doScenes has no licence file.** Ask the authors before using it in anything we publish. The converter works without it.

## Comparison

| | nuScenes | NAVSIM / OpenScene | Argoverse 2 Sensor | comma2k19 | CoVLA |
|---|---|---|---|---|---|
| Front camera | yes | yes, one of 8 | yes, one of 9 | yes, the only one | yes, the only one |
| Ego poses | 50 Hz (CAN bus) | 2 Hz | `city_SE3_egovehicle` per log | yes | in `states`, not inspected |
| Telemetry | speed, accel, yaw rate, steering, pedals | velocity, acceleration | none in the files; derive from poses | CAN speed, steering, IMU | not inspected |
| Commands or language | planned route; doScenes human instructions | driving command; origin not checked | none | none | automatic captions |
| Driving | city, 2 countries | city | city | 20 km of one highway | mixed, not inspected |
| Licence | [CC BY-NC-SA 4.0 + terms][nus-lic] | [CC BY-NC-SA 4.0 + nuPlan terms][os-lic] | [CC BY-NC-SA 4.0][av2-lic] | [MIT][comma] | [custom PDF, gated][covla] |
| Access | [public S3 bucket][nus-s3] | [Hugging Face][os-hf], ungated | public S3 | Hugging Face, ungated | must accept terms |
| Total size | 44.9 GB key frames, all sensors | [445 GB navtrain, 300 GB without history][navsim] | [1 TB][av2-paper] | 97.3 GB | 452.3 GB |
| Front camera only? | yes, by filtering the download stream | no, archives mix cameras | yes, one file per image: about 65 GB for 700 train logs at 20 Hz, 16 GB at 5 Hz | already is | already is |

How the sizes were measured: nuScenes, OpenScene, comma2k19 and CoVLA from their file listings. NAVSIM from its docs. Argoverse front camera from listing 59 of the 700 train logs (mean 93.1 MB, 319 images).

Why not the others:

- **NAVSIM**: far over the storage limit, and you cannot fetch the front camera alone.
- **Argoverse 2**: no commands or telemetry. It is the best fallback, because single images can be downloaded.
- **comma2k19**: the only permissive licence, but highway driving has no junctions, so it cannot help with navigation instructions.
- **CoVLA**: far over the storage limit, and its captions describe the scene automatically rather than telling the driver what to do.

[nus-lic]: https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/LICENSE
[nus-s3]: https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/index.html
[os-lic]: https://github.com/OpenDriveLab/OpenScene#license-and-citation
[os-hf]: https://huggingface.co/datasets/OpenDriveLab/OpenScene
[navsim]: https://github.com/autonomousvision/navsim/blob/main/docs/splits.md
[av2-lic]: https://www.argoverse.org/about.html
[av2-paper]: https://arxiv.org/abs/2301.00493
[comma]: https://huggingface.co/datasets/commaai/comma2k19
[covla]: https://huggingface.co/datasets/turing-motors/CoVLA-Dataset

## How the nuScenes adapter works

`drivevla.data.adapters.nuscenes` writes one raw episode per scene. `make_shards.py` and `validate.py` then treat it like any other data.

**Commands.** A turn is a bend of at least 45° in the planned route, announced up to about 30 m ahead. `command` is `LEFT`, `RIGHT` or `FOLLOW_LANE`. It is never `STRAIGHT`, because the route alone doesn't show junctions. It is `null` for scenes without a route (about 3%) or if the car is more than 8 m off its route.

**The leak to avoid.** nuScenes cuts each route file 50 m after the car's last position. Anything that looks at where the route ends therefore learns where the car will be. The adapter never looks more than 45 m ahead, and a test checks that.

**Instructions.** With `--doscenes`, a scene that has human instructions gets one of them (picked by seed) on all its frames, with source `human`. They were [written afterwards while watching the scene](https://arxiv.org/abs/2412.05893), so they can describe what the driver ended up doing. Report them separately. Other scenes get text only if a caller passes `instruct`, which is where the template generator from #7 plugs in. The command-line script does not do that yet.

**Missing on purpose.** `controls` and `last_controls` are `null`: nuScenes pedal values are not on CARLA's scale. The ego origin is the rear axle rather than the vehicle centre.

**What was checked.** Tests use a small fake download. The adapter was also run on the real tables, poses and routes of 34 scenes (1,288 samples) with placeholder images: `validate.py`'s checks found no problems, and no `LEFT` came before a right turn or the reverse. Real images have not been converted yet. That is #35.

## Commands for #35

Budget about 8 GB for the download (5 GB of images, 3 GB of tables and CAN bus including their archives), plus another 5 GB for the converted raw episodes and about 1 GB for shards. By downloading you accept [Motional's terms][nus-lic].

1. Tables and CAN bus, 1.2 GB to download. Only the files we use are unpacked. Everything in `can_bus.zip` would take 4.6 GB instead of 0.4 GB:

   `mkdir -p /ABS/nuscenes && cd /ABS/nuscenes && curl -fL --retry 5 -C - -O https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/v1.0-trainval_meta.tgz -O https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/can_bus.zip && gzip -t v1.0-trainval_meta.tgz && tar xzf v1.0-trainval_meta.tgz v1.0-trainval/scene.json v1.0-trainval/log.json v1.0-trainval/sample.json v1.0-trainval/sample_data.json v1.0-trainval/calibrated_sensor.json && unzip -q can_bus.zip 'can_bus/*_pose.json' 'can_bus/*_route.json'`

   The `md5.checksum` file in the bucket does not match the current `v1.0-trainval_meta.tgz`. `gzip -t` is the check to rely on for that file.

2. Front camera images. This reads 44.9 GB over the network but only writes the front camera. Run it in `tmux`. If one part fails, run just that number again:

   `cd /ABS/nuscenes && for i in 01 02 03 04 05 06 07 08 09 10; do curl -fsSL https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/v1.0-trainval${i}_keyframes.tgz | tar xzf - samples/CAM_FRONT || echo "part $i FAILED"; done`

   There should be 34,149 files: `ls samples/CAM_FRONT | wc -l`. `CAM_FRONT` was not measured directly; 5 GB assumes it matches the 152 KB average of 594 `CAM_FRONT_RIGHT` images.

3. Convert, shard and check:

   `python scripts/data/convert_nuscenes.py --meta /ABS/nuscenes/v1.0-trainval --can-bus /ABS/nuscenes/can_bus --images /ABS/nuscenes --out /ABS/nuscenes_raw --hardware-config configs/hardware/local.local.yaml --storage-root /ABS && python scripts/data/make_shards.py --raw /ABS/nuscenes_raw --out /ABS/nuscenes_shards --image-size 400 225 --hardware-config configs/hardware/local.local.yaml --storage-root /ABS && python scripts/data/validate.py --shards /ABS/nuscenes_shards`

These use `tar` and shell loops, so on Windows run them in WSL or Git Bash.
