# nantrobot_vision

`nantrobot_vision` finds the robot on the table and the boxes around it from ArUco tags, with one Raspberry Pi Camera Module 3 Wide fixed on the robot and tilted down. It uses no other object recognition.

```mermaid
flowchart LR
    camera[camera_ros] -- /vision/camera/image_raw --> detect[find tags]
    detect -- fixed tags --> robot[robot pose]
    detect -- box tags --> boxes[box poses]
    robot --> map[box memory in the map]
    boxes --> map
    robot -- /vision/pose --> localization
    boxes -- /vision/detections --> strategy
    map -- /vision/boxes --> strategy
    boxes -- /objects/points --> control[collision_monitor]
```

## Before the first match

The code is tested on rendered images only, with OpenCV 4.6, 4.10 and 5.1. These values are placeholders, and positions are wrong until they are replaced:

| Value | Where | How to get it |
| --- | --- | --- |
| Lens calibration | `config/camera.yaml` | [Calibrate the camera](#1-calibrate-the-camera) |
| Camera position and angles | `camera_mount` in `config/vision.yaml` | [Calibrate the mount](#2-calibrate-the-mount) |
| Size of the box tags (80 mm assumed) | `boxes.tag_size` | Measure the black square on a real box |
| How the tag is turned on the box | `boxes.tag_x_along_length` | `true` when the tag's top edge runs along the long side |
| Robot footprint | `robot` in `config/vision.yaml` | Keep it equal to `nantrobot_description/config/robot.yaml` |

A distance scales with the tag size: a tag that is 5 % larger than configured looks 5 % closer.

The fixed tags (`DICT_4X4`, ids 20 to 23, 100 mm, at x 0.6 or 2.4 m and y 0.6 or 1.4 m) were measured on a copy of the 2027 playmat image. Check them against the printed table.

## Build and launch

Run these commands from the workspace:

```sh
source /opt/ros/jazzy/setup.bash
colcon build --packages-select nantrobot_vision
source install/setup.bash
ros2 launch nantrobot_vision vision.launch.xml
```

Install the [camera driver](#camera-driver) first. `robot.launch.xml` does not start the vision yet, so launch it next to it.

Pass `use_camera:=false image_topic:=...` to use images from a bag, a simulator or another driver, and `vision_config:=...` or `camera_config:=...` to use other files.

To see what the vision sees, open `/vision/debug/compressed` in Foxglove. It is only drawn while something subscribes.

### Camera driver

`camera_ros` reads the camera through libcamera. The Camera Module 3 needs the Raspberry Pi version of libcamera, which Raspberry Pi OS ships. With ROS 2 installed on Raspberry Pi OS, build `camera_ros` in the workspace against it:

```sh
sudo apt install libcamera-dev
git clone https://github.com/christianrauch/camera_ros.git src/camera_ros
rosdep install --from-paths src/camera_ros src/nantrobot_vision --ignore-src --skip-keys=libcamera -y
colcon build --packages-up-to nantrobot_vision camera_ros
```

If `rosdep` finds no package for `vision_msgs` there, clone [`vision_msgs`](https://github.com/ros-perception/vision_msgs) into `src` too. On Ubuntu, build the [Raspberry Pi fork of libcamera](https://github.com/raspberrypi/libcamera) as the `camera_ros` [README](https://github.com/christianrauch/camera_ros#build-instructions) shows. None of this has been tried on the robot yet.

The driver sends 1536x864 at 10 images per second, chosen for a Raspberry Pi 4B. The collision monitor needs more than 2 per second. `/diagnostics` shows the real rate and the longest processing time. If the rate is too low, use 1280x720, and if the Pi has time to spare, 2304x1296 finds tags from farther away. The calibration holds for all three.

Autofocus is off (`AfMode: 0`), because the lens moves when it focuses and that changes the calibration. If you change `LensPosition` in `config/camera_driver.yaml`, calibrate again.

## Calibration

### 1. Calibrate the camera

```sh
ros2 run nantrobot_vision calibrate_camera.py board board.svg          # print at 100 %, glue it flat
ros2 launch nantrobot_vision vision.launch.xml                         # in another terminal
ros2 run nantrobot_vision calibrate_camera.py capture images           # move the board around
ros2 run nantrobot_vision calibrate_camera.py solve images src/nantrobot_vision/config/camera.yaml --square 25.0
```

Measure a printed square and pass its size as `--square`. Reach every corner of the image, since the lens bends most there. The result is saved only when the error is under 0.8 px and the images cover enough of the view. Build again afterwards.

### 2. Calibrate the mount

Put the robot at two or more measured places on the table, each with a fixed tag about 0.3 to 0.6 m ahead, and save an image at each, for example from Foxglove. Then pass the images with the place of `base_link` (x and y in metres, yaw in degrees):

```sh
ros2 run nantrobot_vision calibrate_mount.py --image a.png 0.20 0.60 0 --image b.png 0.60 0.20 90
```

Copy the printed `camera_mount` into `config/vision.yaml`. The images should agree within a few millimetres.

## Recording a run

Recording is off by default. Enable it at launch with `record:=true`. It records what the vision publishes, the transforms and `/strategy/carrying_box`, but not the raw images. Bags are MCAP files in `~/bags`, named `nantrobot_vision_<date-time>`. Pass `bag_dir:=...` or `bag_topics:=...` to change where and what.

## Tests

`test/arena_sim.py` renders what the camera would see of a table with known boxes, with lens distortion, noise, blur and changing light. `test_vision.py` compares what the vision finds with the truth, `test_calibration.py` recovers a known lens and mount, and `test_node.py` launches the node and checks its topics.

```sh
colcon build --packages-select nantrobot_vision --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
colcon test --packages-select nantrobot_vision --return-code-on-test-failure
colcon test-result --test-result-base build/nantrobot_vision --verbose
```

## Package layout

| Files | Responsibility |
| --- | --- |
| [`scripts/vision_node.py`](scripts/vision_node.py)<br>[`launch/vision.launch.xml`](launch/vision.launch.xml) | ROS node and its launch, with the camera driver. |
| [`nantrobot_vision/pipeline.py`](nantrobot_vision/pipeline.py) | One image in, robot pose and boxes out. No ROS, so it can be used and tested alone. |
| [`nantrobot_vision/detector.py`](nantrobot_vision/detector.py) | Tags and their corners. |
| [`nantrobot_vision/localizer.py`](nantrobot_vision/localizer.py) | Robot pose from the fixed tags. |
| [`nantrobot_vision/boxes.py`](nantrobot_vision/boxes.py) | Box poses from their tags. |
| [`nantrobot_vision/tracker.py`](nantrobot_vision/tracker.py) | Box memory in the map, and which sides are free. |
| [`nantrobot_vision/camera.py`](nantrobot_vision/camera.py)<br>[`nantrobot_vision/geometry.py`](nantrobot_vision/geometry.py)<br>[`nantrobot_vision/images.py`](nantrobot_vision/images.py) | Lens and mount, transforms, image formats. |
| [`nantrobot_vision/calibration.py`](nantrobot_vision/calibration.py)<br>[`scripts/calibrate_camera.py`](scripts/calibrate_camera.py)<br>[`scripts/calibrate_mount.py`](scripts/calibrate_mount.py) | Calibration. |
| [`config/vision.yaml`](config/vision.yaml)<br>[`config/camera.yaml`](config/camera.yaml)<br>[`config/camera_driver.yaml`](config/camera_driver.yaml) | Mount, arena, boxes and tracker; lens calibration; `camera_ros` parameters. |

## Algorithms

### Frames

`T_a_b` takes points from frame `b` to frame `a`. `map` has its origin at the front left corner of the table, x along the 3 m side and y away from the audience. `base_link` is on the floor, x forward, y left, z up. `camera_optical_frame` has x right, y down, z forward. The camera is fixed on the chassis, so `base_link → camera_optical_frame` is constant, and the node broadcasts it from `camera_mount`.

### Robot pose

The robot drives on a flat floor, so only x, y and yaw are unknown. All corners of all visible fixed tags are fitted at once by minimizing the distance in pixels. A single flat tag gives two possible 6-DOF poses, and this fit does not have that problem. The covariance includes the error of the mount angles, which matters most for tags far away. A fit that is too poor, or that puts the robot off the table, gives no pose. Without a fixed tag in view there is no pose either, and boxes are still found relative to the robot.

### Box pose

Each box tag gives two candidate orientations (`SOLVEPNP_IPPE_SQUARE`). Boxes lie or stand, so each candidate is snapped to the upright orientations near it, and x, y, z and yaw are fitted. Candidates are compared by their error in pixels, by whether a box can rest at that height, and by whether a second tag supports the same box. Tags on two faces of one box are then fitted together. The pose is that of the box centre and not of the tag. A box that fits no upright orientation is reported as `tilted`.

### Tag ids

The rules (2027 rules 1.0, D.4) put tag 13 on every box. Boxes with this shared id are told apart by their position alone. A box with any other id is taken to be the only one with it, and is followed by its id wherever it goes. Both work without a setting. Ids 1 to 10 are the robots' and are ignored.

### Box memory

With a robot pose, boxes are kept in the map, so a box that is hidden or out of view is not forgotten. The pose comes from the `map → base_link` transform at the time of the image, or from the fixed tags in the same image when localization is not running. A box is confirmed after 3 sightings, and removed after 15 images in which it should have been visible and was not. While `/strategy/carrying_box` is true, the box in front of the gripper is left out.

## Contracts

These are the contracts with the other packages. Every message carries the time of its image.

### `nantrobot_localization`

| Direction | Contract |
| --- | --- |
| Vision → localization | Publish the robot's pose as `geometry_msgs/msg/PoseWithCovarianceStamped` on `/vision/pose` in `map`, only while a fixed tag is in view. Vision does not broadcast `map → odom`. |
| Localization → vision | Broadcast the `map → odom → base_link` transforms. Optional: without them, boxes reach the map only while a fixed tag is in view. |

### `nantrobot_control`

| Direction | Contract |
| --- | --- |
| Vision → control | Publish points on the box outlines as `sensor_msgs/msg/PointCloud2` on `/objects/points` in `base_link`, for every image. With no box in sight it holds one NaN point, which consumers drop. When the camera or the vision fails nothing is published, so the collision monitor stops the robot. |

### Strategy, planning and `nantrobot_mapping`

| Direction | Contract |
| --- | --- |
| Vision → others | Publish the remembered boxes as `vision_msgs/msg/Detection3DArray` on `/vision/boxes` in `map`. |
| Vision → others | Publish the boxes in the latest image as `vision_msgs/msg/Detection3DArray` on `/vision/detections` in `base_link`, for the final alignment. |
| Strategy → vision | Publish `std_msgs/msg/Bool` on `/strategy/carrying_box` with transient-local durability. |

In each `Detection3D`:

* `bbox.center` is the box centre, with x along the length, and `bbox.size` its size in that frame.
* `id` is `tag_<n>` for a box with its own tag id. For boxes that share one it is `box_<n>` on `/vision/boxes` and empty on `/vision/detections`.
* `results[0].hypothesis.class_id` is `lying`, `standing` or `tilted`, with the confidence in `score` and the covariance in `pose`.
* The other `results` list what is free: `free:top` with no box on it, and `free:+x`, `free:-x`, `free:+y`, `free:-y` where the robot has room to stand in front of that side. For a lying box these are the box's own axes. For a standing box x is the horizontal axis nearest to the frame's x.

`/objects/map`, which the local costmap reads, is `nantrobot_mapping`'s to publish.

Diagnostics are on `/diagnostics` as `vision`: an error without images, a warning while the camera is not calibrated.
