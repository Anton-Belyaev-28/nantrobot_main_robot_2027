"""The whole vision, without ROS, against rendered images of an arena whose layout is known."""

import copy
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'test')]
from arena_sim import Arena, lying, standing  # noqa: E402
from nantrobot_vision import geometry as g  # noqa: E402
from nantrobot_vision.boxes import Box  # noqa: E402
from nantrobot_vision.camera import Camera  # noqa: E402
from nantrobot_vision.pipeline import Vision  # noqa: E402

SETTINGS = yaml.safe_load((ROOT / 'config/vision.yaml').read_text())
NOMINAL = Camera.load(ROOT / 'config/camera.yaml')
# A lens with some distortion, so a mistake in handling it shows.
CAMERA = Camera(NOMINAL.width, NOMINAL.height, NOMINAL.fx, NOMINAL.fy, NOMINAL.cx + 9, NOMINAL.cy - 6,
                [-0.08, 0.02, 0.0005, -0.0003, 0.0]).scaled(1536, 864)


@pytest.fixture(scope='module')
def arena():
    vision = Vision(copy.deepcopy(SETTINGS), CAMERA)
    return Arena(SETTINGS, CAMERA, vision.mount)


@pytest.fixture
def vision():
    return Vision(copy.deepcopy(SETTINGS), CAMERA)


def match(box, truth):
    """Distance (m) and yaw error (degrees) to a true box."""
    kind, pose, _ = truth
    yaw = Box(kind, pose, None, 1, 0).yaw
    return np.linalg.norm(box.centre - pose[:3, 3]), abs(math.degrees(g.wrap(box.yaw - yaw, box.yaw_period)))


def check(boxes, truths, distance=0.015, angle=2.0):
    """Every box must be a true one, seen once, with the right kind."""
    left = list(truths)
    for box in boxes:
        truth = min(left, key=lambda t: match(box, t)[0])
        d, a = match(box, truth)
        assert d < distance and a < angle and box.kind == truth[0], (box.kind, truth[0], d, a)
        left = [t for t in left if t is not truth]
    return left


@pytest.mark.parametrize('x, y, yaw', [
    (0.2, 0.3, 5), (0.25, 0.55, 0), (0.9, 1.4, 180), (2.8, 1.2, 160), (0.6, 0.15, 90)])
def test_robot_pose_from_fixed_tags(arena, vision, x, y, yaw):
    arena.boxes = []
    robot = vision.process(arena.render(x, y, math.radians(yaw))).robot
    error = np.array([robot.x - x, robot.y - y, g.wrap(robot.yaw - math.radians(yaw))])
    assert np.hypot(*error[:2]) < 0.006 and abs(math.degrees(error[2])) < 0.6
    assert error @ np.linalg.solve(robot.covariance, error) < 16


def test_no_pose_without_a_fixed_tag(arena, vision):
    arena.boxes = [lying(1.0, 0.6, 0)]
    result = vision.process(arena.render(0.3, 0.6, 0, hide=(20, 21, 22, 23)))
    assert result.robot is None and result.known is None
    assert len(result.seen) == 1 and len(result.obstacles) > 4


SCENE = [lying(1.2, 0.6, 20), lying(1.0, 0.2, 0), lying(1.0, 0.2, 0, 1), lying(1.0, 0.2, 0, 2),
         standing(1.3, 1.0, 10), lying(0.95, 0.95, 75)]


@pytest.mark.parametrize('conditions', [
    {}, {'brightness': 0.25}, {'brightness': 1.2}, {'noise': 10.0}, {'blur': 4}], ids=str)
def test_boxes_sharing_one_id_are_told_apart(arena, vision, conditions):
    arena.boxes = SCENE
    x, y, yaw = 0.35, 0.6, 0.0
    seen = vision.process(arena.render(x, y, yaw, **conditions)).seen
    missed = check([b.moved(g.planar(x, y, yaw)) for b in seen], SCENE, 0.02, 3.0)
    # The top box of the stack is cut off by the edge of the image. Bad images may cost one more.
    assert len(missed) <= (1 if not conditions else 2)


def test_boxes_side_by_side_stay_separate(arena, vision):
    arena.boxes = [lying(0.8, 0.6, 90), lying(0.91, 0.6, 90), lying(0.8, 0.27, 90)]
    seen = vision.process(arena.render(0.4, 0.6, 0)).seen
    assert len(check([b.moved(g.planar(0.4, 0.6, 0)) for b in seen], arena.boxes)) == 0


def test_one_box_is_reported_once_with_two_faces_in_view(arena, vision):
    arena.boxes = [lying(0.9, 0.6, 60)]
    seen = vision.process(arena.render(0.4, 0.6, 0)).seen
    assert len(seen) == 1 and seen[0].tags == 2


def test_leaning_box_is_reported_as_tilted(arena, vision):
    pose = g.transform(g.rot_z(1.4) @ g.rot_x(math.radians(28)), (0.95, 0.6, 0.075))
    arena.boxes = [('tilted', pose, 13)]
    seen = vision.process(arena.render(0.4, 0.6, 0)).seen
    assert len(seen) == 1 and seen[0].kind == 'tilted'
    assert np.linalg.norm(seen[0].moved(g.planar(0.4, 0.6, 0)).centre - pose[:3, 3]) < 0.03


def test_tag_turned_a_quarter_turn_on_the_box():
    settings = copy.deepcopy(SETTINGS)
    settings['boxes']['tag_x_along_length'] = False
    vision = Vision(settings, CAMERA)
    scene = Arena(settings, CAMERA, vision.mount)
    scene.boxes = [lying(0.95, 0.75, 20), standing(1.0, 0.35, 10)]
    seen = vision.process(scene.render(0.4, 0.6, 0)).seen
    assert not check([b.moved(g.planar(0.4, 0.6, 0)) for b in seen], scene.boxes)


POSE = g.planar(0.35, 0.6, 0)


def run(vision, image, frames, **arguments):
    for _ in range(frames):
        result = vision.process(image, POSE, **arguments)
    return result


def test_box_with_its_own_id_is_followed_by_it(arena, vision):
    arena.boxes = [lying(0.9, 0.4, 10, tag=17), lying(1.0, 0.9, 10, tag=31)]
    known = run(vision, arena.render(0.35, 0.6, 0), 3).known
    assert {b.id for b in known} == {'tag_17', 'tag_31'}
    # 17 is now standing somewhere else. It is still one box, at its new place at once.
    arena.boxes = [standing(1.1, 0.55, 0, tag=17), arena.boxes[1]]
    known = run(vision, arena.render(0.35, 0.6, 0), 1).known
    assert not check(known, arena.boxes) and len(known) == 2


def test_only_listed_ids_are_boxes(arena):
    settings = copy.deepcopy(SETTINGS)
    settings['boxes']['unique_tag_ids'] = [17]
    arena.boxes = [lying(0.9, 0.4, 10, tag=17), lying(1.0, 0.9, 10, tag=31), lying(0.7, 0.65, 90, tag=3)]
    assert [b.id for b in Vision(settings, CAMERA).process(arena.render(0.35, 0.6, 0)).seen] == ['tag_17']


def test_map_remembers_boxes_out_of_view_and_forgets_removed_ones(arena, vision):
    arena.boxes = [lying(0.9, 0.5, 0), lying(1.0, 0.9, 10)]
    image = arena.render(0.35, 0.6, 0)
    known = run(vision, image, 3).known
    assert not check(known, arena.boxes) and len({b.id for b in known}) == 2
    away = arena.render(0.35, 0.6, math.pi)
    for _ in range(40):
        result = vision.process(away, g.planar(0.35, 0.6, math.pi))
    assert len(result.known) == 2, 'boxes behind the robot must be kept'
    arena.boxes = arena.boxes[:1]
    assert len(run(vision, arena.render(0.35, 0.6, 0), 30).known) == 1


def test_hidden_box_is_kept(arena, vision):
    behind = lying(1.35, 0.6, 90)
    arena.boxes = [behind]
    assert len(run(vision, arena.render(0.35, 0.6, 0), 3).known) == 1
    arena.boxes = [behind, lying(0.9, 0.6, 90), lying(0.9, 0.6, 90, 1)]
    known = run(vision, arena.render(0.35, 0.6, 0), 30).known
    assert not check(known, arena.boxes, 0.03)


def test_held_box_is_not_an_obstacle(arena, vision):
    arena.boxes = [lying(0.35 + 0.21 + 0.17, 0.6, 0), lying(1.2, 0.35, 60)]
    image = arena.render(0.35, 0.6, 0)
    assert len(run(vision, image, 4).known) == 2
    result = run(vision, image, 1, carrying=True)
    assert len(result.known) == 1 and result.obstacles[:, 0].min() > 0.6


def test_access(arena, vision):
    arena.boxes = [lying(1.0, 0.7, 90), lying(1.0, 0.7, 90, 1), lying(1.0, 1.05, 90)]
    known = run(vision, arena.render(0.35, 0.6, 0), 3).known
    low, high, side = (min(known, key=lambda b: match(b, t)[0]) for t in arena.boxes)
    assert not low.access['top'] and high.access['top'] and side.access['top']
    # The two lower boxes lie end to end, so nothing can stand between them.
    assert low.access['+x'] != low.access['-x'] and side.access['+x'] != side.access['-x']
    assert all(b.access[n] for b in (low, side) for n in ('+y', '-y'))


def test_a_wrong_mount_gives_no_pose_instead_of_a_wrong_one(arena):
    settings = copy.deepcopy(SETTINGS)
    settings['camera_mount']['pitch'] += 15
    arena.boxes = []
    assert Vision(settings, CAMERA).process(arena.render(0.2, 0.3, 0.1)).robot is None


def test_image_of_another_shape_is_refused(vision):
    with pytest.raises(ValueError, match='field of view'):
        vision.process(np.zeros((480, 640), np.uint8))


def test_an_empty_image_gives_nothing(vision):
    result = vision.process(np.full((864, 1536), 128, np.uint8))
    assert result.robot is None and not result.seen and result.obstacles.shape == (0, 3)
