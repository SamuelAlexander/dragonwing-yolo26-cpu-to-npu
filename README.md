# YOLO26 on the Dragonwing IQ-9075: 31x faster object detection on the NPU

Run YOLO26 on the Dragonwing IQ-9075: from 4.9 FPS on the CPU to 153.6 FPS on the NPU, a 31x speedup, with every step verified on real hardware.

**Author:** Samuel Alexander  
**Target:** Qualcomm Dragonwing IQ-9075 EVK  
**Model:** YOLO26n (Ultralytics, AGPL-3.0), compiled through Qualcomm AI Hub  
**Difficulty:** Beginner (Steps 1-7); Step 8 is optional and more advanced  
**Time:** About 2 hours, most of it downloads and waiting for cloud jobs  
**Repository:** https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu

By the end, you'll have a working object detector on your board, running on the CPU and on the NPU (a chip built just for AI), both on a video file and on a live webcam. Every command below is copy-paste ready and was tested on real hardware.

![YOLO26 detecting a woman playing tennis on the IQ-9075](images/hero.gif)

## See it in action

The same model, the same board, two different scenes, straight off the board's NPU. A concert clip under stage lighting that trips up plenty of detectors:

![Band on a dark stage under blue and white lighting: the singer boxed at 0.84, the bassist at 0.76, and a third performer at the right edge of the frame at 0.66](images/band-detection.jpg)

A basketball game, mid-dunk, with the whole floor picked up:

![Basketball arena with seven people boxed: the dunker hanging from the rim at 0.69, the courtside camera operator at 0.70, and five players spread across the court between 0.45 and 0.78](images/basketball-detection.jpg)

Both are stock video clips run through the exact pipeline this guide builds. Nothing is hand-tuned per scene. The full annotated videos these frames came from are in [`results/`](results/).

## How this works

Two ideas explain everything in this guide.

**1. You don't build or convert the model by hand.** Qualcomm AI Hub is a cloud service: you send it a model, it compiles a version optimized for your exact chip, and hands back a file you download.

```mermaid
flowchart TB
    A[Ultralytics YOLO26n weights] --> B[qai-hub-models export<br/>on your computer]
    B --> C[AI Hub cloud:<br/>compile for QCS9075]
    C --> D[optimized .tflite file<br/>9.4 MB]
    D -->|copy to board| E[IQ-9075 board:<br/>runs the model]
```

**2. One model file can run on different chips.** The board has a general-purpose CPU and an NPU built just for AI. Which one actually runs your model is picked when you load it in Python, not when it's compiled:

```mermaid
flowchart TB
    A[yolo26n .tflite<br/>the model file] --> B[Python: load the model]
    B -->|default| C[CPU]
    B -->|"backend=#quot;htp#quot;"| D[NPU, faster]
```

## Terms used in this guide

Quick definitions so nothing below is a surprise. Each links to further reading if you want more depth.

| Term | Meaning |
|---|---|
| **NPU** | Neural Processing Unit. A chip built only to run AI models, faster than a CPU at that job. This board's NPU is called "Hexagon." |
| **CPU** | The board's general-purpose processor (8 cores here). Runs any code, including AI models, just slower than the NPU. |
| **Delegate** | A plugin that tells the AI runtime which chip should run the model. Changing a setting swaps CPU for NPU. |
| **Backend** | Which chip a delegate targets: `cpu`, `gpu`, or `htp` (the NPU). |
| **Quantization** | Shrinking a model's numbers (e.g. 32-bit to 8-bit) so it runs faster, at a small accuracy cost. Optional, covered in Step 8. |
| **`.tflite`** | A file format for a compiled AI model, ready to run on a device. |
| **SSH** | Opens a terminal on another computer (your board) over the network, from your computer. [Beginner guide](https://www.digitalocean.com/community/tutorials/how-to-use-ssh-to-connect-to-a-remote-server). |
| **venv** | A virtual environment: an isolated folder of Python packages, so this project's dependencies don't clash with anything else on your machine. |

## What you'll build

- A model compiled for this exact board, via Qualcomm AI Hub
- Object detection on a single image, running on the CPU
- Object detection on a video file and a live webcam, running on the CPU
- The same detection running on the NPU instead, with one line of code changed
- (Optional) The model quantized to run even faster on the NPU

## Before you start

You'll need:

- A Dragonwing IQ-9075 EVK, already flashed with Ubuntu 24.04 and reachable over SSH. If you haven't done this yet, follow Qualcomm's own guides first: [flash Ubuntu using QDL](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/update-software/flash-using-qdl), then [set up the device](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device).
- A USB webcam (any UVC webcam works; we used a Logitech C922 Pro Stream)
- A computer to work from (Mac or Linux; the steps below are the same on Windows via WSL)
- A free account at [aihub.qualcomm.com](https://app.aihub.qualcomm.com)

Check the board is reachable before doing anything else. `<user>` is `ubuntu` unless you changed it during setup:

```bash
ssh <user>@<board-ip> 'echo board is up'
```

Don't know your board's IP? Try `ssh <user>@ubuntu.local` first (the board announces itself on the local network under its hostname, `ubuntu` by default). Otherwise check your Wi-Fi router's list of connected devices.

**Get this repo on your computer.** It holds the scripts, the test files and both compiled models. It's about 320 MB to download and 650 MB on disk, mostly the result videos. Run the commands for your computer from this folder:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu.git
cd dragonwing-yolo26-cpu-to-npu
```

**Install Python on your computer.** AI Hub's tools need 3.10, 3.11, 3.12, or 3.13. Check what you have:

```bash
python3.12 --version
```

If that command isn't found, install it:
- **Mac:** `brew install python@3.12`
- **Linux (Ubuntu 24.04):** `sudo apt install python3.12 python3.12-venv`
- **Windows:** use [WSL](https://learn.microsoft.com/en-us/windows/wsl/install), then follow the Linux instructions inside it

Then create a virtual environment and install the AI Hub tools:

```bash
python3.12 -m venv ~/qai-hub-env
source ~/qai-hub-env/bin/activate
pip install "qai-hub-models[yolo26-det]==0.59.0"
```

> **Gotcha: keep the version.** Newer releases ignore the name in the square brackets, so `ultralytics` is not installed and the export in Step 1 can't load the model (0.70.0, checked 2026-12-26). On a Mac, this Python must also be an arm64 build: with an Intel build, such as Homebrew's under `/usr/local`, pip finds no matching `ai-edge-litert`.

Get your API token from [aihub.qualcomm.com](https://app.aihub.qualcomm.com) → Settings, then connect your computer to your account:

```bash
qai-hub configure --api_token YOUR_TOKEN
qai-hub list-devices | grep -i 9075
```

If `Dragonwing IQ-9075 EVK` shows up in the output, you're ready.

## Step 1: get the model from AI Hub

Run this in the same terminal as "Before you start," so the `qai-hub-env` virtual environment is still active. Opened a new terminal since then? Reactivate it first: `source ~/qai-hub-env/bin/activate`.

This one command uploads YOLO26n and compiles it specifically for your board's chip:

```bash
qai-hub-models export yolo26_det --device "Dragonwing IQ-9075 EVK" \
    --runtime tflite --precision float --ckpt-name yolo26n.pt \
    --skip-profiling --skip-inferencing --output-dir models/
```

`--ckpt-name` picks the model size: `yolo26n` is the small fast one this guide uses, `yolo26s` and `yolo26m` are bigger and slower but more accurate. `--skip-profiling` skips a benchmark run on Qualcomm's own hardware, which is interesting but makes you wait in a queue for a physical device to free up.

![The finished compile job in the AI Hub workbench: Results Ready, target device Dragonwing IQ-9075 EVK, with the compiled model available under Target Model](images/aihub-job.png)

Rename the downloaded file so the rest of the guide's commands match:

```bash
mv models/yolo26_det-tflite-float/yolo26_det.tflite models/yolo26n_det_qcs9075.tflite
```

**Stuck, or want to skip ahead?** Both compiled models (this one and the Step 8 one) are already included in this repo's `models/` folder. You can copy those straight to the board and skip to Step 2.

## Step 2: set up the board

Create a project folder and a Python virtual environment on the board itself:

```bash
ssh <user>@<board-ip>
mkdir -p ~/projects/dragonwing-yolo26-cpu-to-npu/{scripts,models,results,test-data}
cd ~/projects/dragonwing-yolo26-cpu-to-npu
sudo apt update
sudo apt install -y python3-venv
python3 -m venv venv
./venv/bin/pip install "ai-edge-litert==2.1.6" "opencv-python==5.0.0.93" numpy pillow   # newer versions shift the Step 8 results
exit
```

Then, from your computer, copy the model, the scripts, and a test image to the board:

```bash
scp models/yolo26n_det_qcs9075.tflite <user>@<board-ip>:projects/dragonwing-yolo26-cpu-to-npu/models/
scp scripts/*.py <user>@<board-ip>:projects/dragonwing-yolo26-cpu-to-npu/scripts/
scp test-data/*.jpg test-data/*.mp4 <user>@<board-ip>:projects/dragonwing-yolo26-cpu-to-npu/test-data/
```

One thing to know: we install plain `opencv-python`, not `opencv-python-headless`. Step 5 opens a live window on the board's monitor, and the headless version can't do that at all. Everything before Step 5 works the same either way.

## Which script do I run?

Every command from here on is run on the board (`ssh` in, then `cd ~/projects/dragonwing-yolo26-cpu-to-npu/scripts`). Here's what each script does:

| Script | What it does | Which chip |
|---|---|---|
| `run_yolo26_litert.py` | Detect objects in an image (Step 3) | CPU |
| `video_demo.py` | Detect objects in a video file or live webcam (Steps 4-5) | CPU |
| `video_demo_npu.py` | Same as above, running on the NPU instead (Step 7) | NPU |
| `bench.py` | Measure and log inference speed on CPU and NPU (optional, for the curious) | any |
| `make_chart.py` | Draw the speed comparison chart from `bench.py`'s log (optional) | - |
| `delegate_probe.py` | Quick check: does a chip accept this model at all? (optional/debug) | any |

## Step 3: detect objects in an image

```bash
../venv/bin/python run_yolo26_litert.py --model ../models/yolo26n_det_qcs9075.tflite \
    --image ../test-data/bus.jpg --out ../results/bus_annotated.jpg
```

```
inference: 208.5 ms/run (avg of 20, CPU via LiteRT)
detections (conf>=0.4):
  person         0.90  [529,233,640,521]
  bus            0.90  [4,135,636,441]
  person         0.87  [177,238,273,510]
  person         0.87  [39,235,186,536]
  person         0.68  [-0,330,58,518]
```

![bus.jpg with one bus and four people boxed](images/bus-annotated.jpg)

One bus, four people, about 209 ms per image. If your output matches, everything from the cloud compile to the board is working. Remember that number, by Step 8 the same model answers in 6.5 ms.

## Step 4: detect objects in a video file

`video_demo.py` runs the same detector on every frame of a video, in order. This repo includes a 450-frame highway traffic clip in `test-data/` so you have something to run right away:

```bash
../venv/bin/python video_demo.py --model ../models/yolo26n_det_qcs9075.tflite \
    --source ../test-data/car-highway.mp4 --out ../results/car-highway-annotated.mp4
```

```
saved 450 frames to car-highway-annotated.mp4
average 4.7 FPS inference-only
```

If your numbers come out close to this, everything is working.

That 4.7 FPS is LiteRT's default setting of one CPU thread. Add `--threads 8` and the same clip finishes in 32 seconds instead of 106, at 22.7 FPS, with no NPU involved. Unless it says 8 threads, every CPU number in this guide leaves the flag off so the comparisons stay on one basis, and because the NPU is about to beat both figures by a wide margin.

Once you're comfortable, point `--source` at your own clip instead, any short `.mp4` works, record one on your phone and `scp` it to the board, or download a free sample from [pexels.com/videos](https://www.pexels.com/videos/).

![Two white vans side by side on a highway: a GMC van carrying ladders on its roof rack labelled truck 0.80, a Penske rental van labelled bus 0.66, and a dark Subaru further up the road labelled car 0.83](images/car-highway-detection.jpg)

The output video plays at the clip's normal speed; 4.7 FPS is how fast the board classifies each frame, not a playback speed. Watch the full annotated video and you'll catch the model flickering on the Penske van, sometimes `truck`, sometimes `bus`; high-roof vans do that to detectors trained on COCO's 80 categories. More on that in the results section, and remember these two vans when you reach Step 8.

## Step 5: detect objects from a live webcam

Plug a USB webcam into the board and check it's detected:

```bash
grep . /sys/class/video4linux/video*/name
```

Look for your webcam's name. It usually appears twice; take the lower number. The scripts open camera 0, so if yours is `video2`, add `--source 2` to every webcam command here and in Step 7. On newer kernels the board's own camera driver can take `video0` and `video1` (`cam-req-mgr` and `cam_sync`). If your webcam isn't listed, unplug and firmly reconnect the webcam (try a different USB port), then check again.

**Option A: save to a video file (works over plain SSH).**

```bash
../venv/bin/python video_demo.py --model ../models/yolo26n_det_qcs9075.tflite \
    --seconds 20 --out webcam_demo.mp4
```

```
saved 85 frames to webcam_demo.mp4
average 4.7 FPS inference-only
average 4.2 FPS end-to-end (capture + inference + draw)
```

The second number also counts capturing and drawing. On the CPU the two sit close together because the model is the slow part; watch this gap in Step 7.

Copy the result to your computer to watch it:

```bash
scp <user>@<board-ip>:projects/dragonwing-yolo26-cpu-to-npu/scripts/webcam_demo.mp4 .
```

**Option B: a live window on the board's own monitor.** Only works if you're on a terminal open directly on the board's desktop (not a plain SSH session):

```bash
../venv/bin/python video_demo.py --model ../models/yolo26n_det_qcs9075.tflite --display
```

The overlay in the corner shows the live FPS and which model file is running. Press `f` to toggle fullscreen, `q` to quit.

You now have working object detection on the CPU. Next: the same thing, much faster.

## Step 6: switch to the NPU

This is the part of the guide that's specific to Qualcomm's chip. Changing one setting moves the exact same model, unchanged file, from the CPU to the NPU.

| | CPU (what you just did) | NPU (this step) |
|---|---|---|
| Code change | none, this is the default | add `backend="htp"` |
| Script to use | `video_demo.py` | `video_demo_npu.py` |
| Speed, this model | ~206 ms/frame at the default 1 thread, ~35 ms/frame with `--threads 8` | ~12 ms/frame |
| Best for | getting started, simple cases | real-time video, anything speed-sensitive |

The board reaches the NPU through Qualcomm's QNN delegate, which comes along when you install `libqnn1` from Qualcomm's package archive. On the board:

```bash
ls -l /usr/lib/libQnnTFLiteDelegate.so      # already there? skip the next two lines
sudo apt-add-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
sudo apt install -y libqnn1
```

I ran version 2.46. The archive now offers 2.49, which I haven't tested with this guide.

Now let's prove it works with a small check. This code needs to run on the board, so create the file on your own computer first (any text editor), save it as `check_npu.py`, then copy it over the same way you copied everything else in Step 2:

```bash
scp check_npu.py <user>@<board-ip>:projects/dragonwing-yolo26-cpu-to-npu/scripts/
```

The file itself:

```python
from yolo_common import YoloDetector
import cv2, time

det = YoloDetector("../models/yolo26n_det_qcs9075.tflite", backend="htp")
img = cv2.cvtColor(cv2.imread("../test-data/bus.jpg"), cv2.COLOR_BGR2RGB)
for label, score, box in det.detect(img):
    print(f"{label:10s} {score:.2f}  {[int(v) for v in box]}")

t0 = time.perf_counter()
for _ in range(50):
    det.detect(img)
print(f"{(time.perf_counter() - t0) / 50 * 1000:.1f} ms per frame")
```

Then, back in your SSH session on the board:

```bash
cd ~/projects/dragonwing-yolo26-cpu-to-npu/scripts
../venv/bin/python check_npu.py
```

```
person     0.89  [670, 394, 810, 879]
bus        0.89  [2, 228, 804, 744]
person     0.87  [223, 402, 345, 860]
person     0.87  [50, 398, 233, 905]
person     0.66  [0, 556, 70, 873]
16.6 ms per frame
```

Same five detections as Step 3, at about 13x the speed. The box numbers look different only because Step 3 prints them on the model's 640x640 input and this script prints them in the photo's own pixels. Two things to expect on the first run, both normal, not errors:

- **A pause and a wall of log text.** Loading the NPU delegate does one-time setup (about 1.4 seconds for this model). It only happens once per program run, never per frame.
- **A harmless line** that says `rpcmem_android.c: dummy call to rpcmem_init`. Ignore it.

## Step 7: run video and webcam on the NPU

`video_demo_npu.py` is `video_demo.py` with `backend="htp"` already added. Same commands as Steps 4 and 5, just point at this script instead:

Same clip as Step 4:

```bash
../venv/bin/python video_demo_npu.py --model ../models/yolo26n_det_qcs9075.tflite \
    --source ../test-data/car-highway.mp4 --out ../results/car-highway-npu.mp4
```

```
QNN delegate loaded: inference runs on the Hexagon NPU (htp)
saved 450 frames to ../results/car-highway-npu.mp4
average 69.8 FPS inference-only
```

Step 4 took 106 seconds on the CPU. The NPU finishes in 19 seconds (about 1.4 of those are the one-time setup from Step 6).

Live webcam, same script:

```bash
../venv/bin/python video_demo_npu.py --model ../models/yolo26n_det_qcs9075.tflite \
    --seconds 20 --out webcam-npu.mp4
```

```
saved 578 frames to webcam-npu.mp4
average 68.4 FPS inference-only
average 28.9 FPS end-to-end (capture + inference + draw)
```

Step 5's two numbers have now split apart: the NPU can process almost 70 frames a second, but the webcam only delivers about 29. Once the model is fast, the camera is the limit. That's the NPU doing its job: every frame now has spare compute budget for the rest of your application.

And here's what it looks like running live with `--display`, fullscreen on a monitor:

![The IQ-9075 EVK with a webcam and monitor on a desk, running the live NPU detection preview fullscreen](images/live-webcam.gif)

## Step 8 (optional, more advanced): make it even faster

This step is not required to finish the guide. It shrinks the model further so the NPU runs it in about 6.5 ms instead of 12.4 ms. If Step 7's speed is already enough for your project, skip to [Results](#results).

**What quantization is:** the model's numbers are normally 32-bit floats. Shrinking them to 8-bit integers makes the model smaller and lets the NPU's fastest circuits handle it, at an accuracy cost we'll show you honestly below. To do this, AI Hub needs a handful of real sample images ("calibration data") to learn the right number ranges.

This runs on your computer, in the same `qai-hub-env` from Step 1. The code below is the full picture, but note that `my_list_of_26_tensors` is a placeholder: you'll need to load and preprocess your own set of about 20-30 images into that format first (each one a float `(1, 3, 640, 640)` tensor: RGB, resized to 640x640, values from 0 to 1). We used `bus.jpg` plus frames sampled from a car-highway clip.

```python
import qai_hub as hub
import torch
from qai_hub_models.models.yolo26_det.model import Yolo26Detector
from qai_hub_models.models.common import Precision
from qai_hub_models.utils.input_spec import make_torch_inputs

model = Yolo26Detector.from_pretrained()
input_spec = model.get_input_spec()
device = hub.Device("Dragonwing IQ-9075 EVK")

# trace, then compile to ONNX first (quantize_job needs an ONNX target, not a raw trace)
traced = torch.jit.trace(model.to("cpu"), make_torch_inputs(input_spec), check_trace=False)
onnx_job = hub.submit_compile_job(
    model=traced, input_specs=input_spec, device=device,
    options=f"--target_runtime onnx --output_names {','.join(model.get_output_names())}",
)
onnx_job.wait()

# calibration_data wants a LIST of individual (1,C,H,W) tensors, one per sample
calibration_data = {"image": my_list_of_26_tensors}

quantize_job = hub.submit_quantize_job(
    model=onnx_job.get_target_model(),
    calibration_data=calibration_data,
    activations_dtype=Precision.w8a8.activations_type,
    weights_dtype=Precision.w8a8.weights_type,
    options=model.get_hub_quantize_options(Precision.w8a8),
)
quantize_job.wait()

compile_job = hub.submit_compile_job(
    model=quantize_job.get_target_model(), device=device,
    options="--target_runtime tflite",
)
compile_job.wait()
compile_job.get_target_model().download("yolo26n_det_w8a8_qcs9075.tflite")
```

**Gotcha: the obvious shortcut doesn't work here.** If you try the convenience path instead (`qai-hub-models export yolo26_det --precision w8a8`), it fails: the model zoo's own quantize path for YOLO26 detection is w8a16-only and doesn't produce a `.tflite` at all, only a QNN context binary. The raw API above sidesteps that by quantizing the ONNX export directly rather than going through the zoo's packaged job, and it does produce a working `.tflite`.

**Don't want to build the calibration set yourself?** The finished file is already in this repo at `models/yolo26n_det_w8a8_qcs9075.tflite`. Copy it to the board and skip straight to running it.

Copy the result to the board's `models/` folder and rerun Step 6's `check_npu.py` against it: edit the `YoloDetector(...)` line so it points at `"../models/yolo26n_det_w8a8_qcs9075.tflite"` instead, then run it again:

```
person     0.50  [683, 396, 817, 882]
bus        0.50  [0, 229, 808, 748]
person     0.50  [33, 407, 217, 916]
person     0.50  [16, 553, 79, 860]
person     0.50  [217, 402, 335, 877]
12.5 ms per frame
```

The script also times resizing and box filtering, so it prints more than the 6.5 ms the model takes on its own (see Results).

Same five objects, and no box edge moved by more than 17 pixels. But look at the scores: every one landed at exactly 0.50. That's not a fluke of this one image, it's the honest cost of quantization on this model. Under float, this model's confidence output uses its full range; under w8a8, ours came back with only 16 distinct values across the whole scale, capped at 0.50. `bus.jpg` happens to be an image where every real object is confident enough to land in that top bin, which is why every score reads identically here.

Here is the frame right before the one from Step 4, now through the quantized model on the NPU:

![The same two vans as Step 4, detected by the quantized model on the NPU with a 93.0 FPS overlay: both vans now labelled truck 0.50 and the car ahead car 0.50, the left van's label clipped by the frame edge](images/npu-w8a8-highway-still.jpg)

The corner overlay has gone from 4.7 FPS to 93.0, and the boxes sit almost exactly where they did before. Two things changed. Every score collapsed to 0.50, as expected. And the Penske van switched class: the float model calls it `bus` on this frame too, the quantized model `truck 0.50`.

That second change is the practical consequence of the first. The van was always a borderline call between two categories, which is why it flickers between them even in Step 4's float video. Under the float model that call is settled by a real margin between two different numbers. Once quantization flattens the confidence scale, the same call comes down to a tie between two values that both read 0.50. If you think `truck` is the better answer for a Penske rental van, you're right, but the model didn't get more correct here; it got less certain, and the tie broke your way.

So the boxes hold up and the model still finds every vehicle. What you lose is resolution in the confidence number, and with it the tie-breaking between classes that were already close. If your application reads the score as a meaningful quantity (filtering on a tight threshold, ranking detections, logging it for later analysis) rather than as a yes/no gate, budget for that before you rely on it. This is quantization at work, not the NPU; the same quantized file gives the same answers on the CPU too.

One technical note if you write your own loading code: the quantized model's input shape came back as `(1, 3, 640, 640)` instead of the original `(1, 640, 640, 3)`. `yolo_common.py` already detects and handles both automatically.

## Optional: how we measured everything (CPU vs NPU)

Everything below is background reading, not required to reproduce this guide. [`scripts/bench.py`](scripts/bench.py) is the tool behind every timing number above: it loads one chip configuration, runs 50 timed passes, and logs mean/p50/p90 timing plus a correctness check to [`results/bench_log.csv`](results/bench_log.csv).

```bash
../venv/bin/python bench.py --model ../models/yolo26n_det_qcs9075.tflite --backend htp --label htp_default
```

The other two optional scripts need a little more. `make_chart.py` wants matplotlib and an `images` folder, and `delegate_probe.py` wants the name of the setup to try:

```bash
../venv/bin/pip install matplotlib
mkdir -p ../images
../venv/bin/python make_chart.py
../venv/bin/python delegate_probe.py htp_default
```

**CPU: the default is misleading.** LiteRT uses a single CPU thread unless told otherwise. The same float model on all 8 cores runs at 35.45 ms (28.2 FPS) instead of 205.55 ms (4.9 FPS), nearly 6x faster, with no NPU involved at all. The two CPU scripts, `video_demo.py` and `run_yolo26_litert.py`, take `--threads 8` if you want to see it yourself. The NPU script has no such flag, since thread count is a CPU setting.

That 28.2 FPS is the model in isolation, though. Run the whole video pipeline with `--threads 8` and it settles at 22.7 FPS, because eight inference threads now compete with capture, box drawing, and video encoding for the same eight cores. The NPU sidesteps that entirely: it runs the model off-core and hands the CPU back to your application.

**NPU: the actual headline.** 12.43 ms float, 6.51 ms quantized. 2.9x faster than 8-thread CPU at the same precision, with the CPU cores left free for your application.

**Farm profiles differ from board numbers.** AI Hub can also profile your compiled model on its own device farm (`hub.submit_profile_job`), without you owning a board at all. We ran this for the float model: the farm reports 8.74 ms on the NPU, against 12.43 ms measured here. Farm numbers are a useful sanity check before your hardware even arrives, and they are the right tool for confirming every layer landed on the NPU, but they run optimistic. Trust your own board's numbers for anything you are shipping.

## Results

| Path | Precision | Mean | FPS |
|---|---|---|---|
| CPU, 1 thread | float | 205.55 ms | 4.9 |
| CPU, 8 threads | float | 35.45 ms | 28.2 |
| NPU (HTP) | float | 12.43 ms | 80.5 |
| CPU, 8 threads | w8a8 | 15.12 ms | 66.1 |
| NPU (HTP) | w8a8 | 6.51 ms | 153.6 |

Every configuration was also checked for correctness on `bus.jpg`, not just speed; all five produce matching detections (the w8a8 rows at compressed confidence values, see Step 8).

![CPU vs NPU throughput on YOLO26n](images/latency.png)

Full pipeline speed, same 450-frame clip, start to finish:

| Pipeline | Wall clock | Inference-only FPS |
|---|---|---|
| CPU, video file (Step 4) | 106 s | 4.7 |
| CPU with `--threads 8`, video file | 32 s | 22.7 |
| NPU float, video file (Step 7) | 19 s (about 1.4 s is setup) | 69.8 |
| NPU w8a8, video file (Step 8) | 17 s (setup included) | 93.9 |

One more thing worth knowing: this model only recognizes 80 object categories (COCO's classes). Anything outside those gets mapped to the closest match it knows, hence the Penske van landing on `bus`. Normal behavior, not a bug. Raise `--conf 0.7` for quieter output, or fine-tune on your own classes (a later guide in this series).

## Project structure

```
.
├── scripts/
│   ├── yolo_common.py          detector class: preprocessing, NMS, COCO labels,
│   │                           CPU/NPU backend selection
│   ├── run_yolo26_litert.py    single-image inference with timing (Step 3)
│   ├── video_demo.py           video file / webcam / display demo, CPU (Steps 4-5)
│   ├── video_demo_npu.py       the same demo, NPU-backed (Step 7)
│   ├── delegate_probe.py       minimal "does this backend load at all" check
│   ├── bench.py                timed benchmark harness: warmup, 50 runs, mean/p50/p90,
│   │                           accuracy check, appends to results/bench_log.csv
│   └── make_chart.py           renders images/latency.png from bench_log.csv
├── models/                     the AI Hub-compiled .tflite files (float + w8a8)
├── results/
│   ├── bench_log.csv           every benchmark run this project has done, not just the latest
│   └── *.mp4                   full annotated runs of the stock clips (CPU and NPU)
├── test-data/                  bus.jpg, car-highway.mp4, plus any of your own clips
└── images/                     figures used in this guide
```

## Troubleshooting

Everything here actually happened during this build.

**`qai-hub-models` won't install, or installs an ancient version.** Check your Python version: recent releases require `>=3.10,<3.14`. If your default `python3` resolves to 3.14, pip may silently install an old, incompatible release instead of failing loudly. Use `python3.12` explicitly, as shown in Before you start.

**`qai-hub-models export yolo26_det --precision w8a8` fails or produces a QNN context binary instead of a `.tflite`.** Expected: the zoo's convenience path for YOLO26 detection is w8a16-only with no TFLite target. Step 8 uses the raw API instead, which does produce a working `.tflite`.

**`--display` fails immediately with a Qt/xcb error** (`could not connect to display`, `Could not load the Qt platform plugin "xcb"`). Your session has no display to open a window on. This is expected over a plain SSH connection; run the command from a terminal on the board's own desktop instead, or reconnect with `ssh -X` for X11 forwarding.

**First NPU inference takes a couple of seconds and prints a wall of `Starting stage:` logs.** Normal: one-time setup when the delegate loads the model (about 1.4 s for the float model here, the quantized one is comparable). Happens once per program run, never per frame.

**Live webcam mode runs near 10 FPS no matter which chip you pick.** The camera is sending uncompressed video, which saturates USB bandwidth at 720p around 10 FPS. Both demo scripts already request the compressed MJPG format to avoid this; if you write your own capture code, set that option before setting the resolution. Indoor lighting can also hold a camera below its rated 30 FPS through auto-exposure.

**`ValueError: Cannot set tensor: Dimension mismatch` on the quantized model.** The w8a8 model uses a different input layout than the float one. `yolo_common.py` already handles both; if you're writing your own code, check `interpreter.get_input_details()` rather than assuming.

## Going further

- Point `video_demo_npu.py` at an RTSP URL instead of a webcam index, and it becomes a network-camera analytics node with 8 idle CPU cores to spare.
- Fine-tune YOLO on your own classes and bring it through AI Hub as a custom model instead of a zoo entry (a later guide in this series).
- Our Step 8 calibration set was 26 images picked for convenience, not curated for coverage; a larger, more representative set may narrow the confidence compression we measured.
- When you move any model onto an accelerator, verify the outputs, not just the speed; a backend can load a model, report fast timings, and still be wrong.
