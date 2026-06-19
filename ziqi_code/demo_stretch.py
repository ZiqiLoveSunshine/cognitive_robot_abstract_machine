"""
Stretch version of ``demo1.py``: the Stretch robot performs the *same* task the PR2 does --
transport milk, then a bowl, then a spoon (which sits inside a drawer that must be opened) onto
the target surface, in the same apartment.

Differences from the PR2 demo (``demo1.py``), all driven by Stretch being a single-arm mobile
manipulator instead of a two-armed PR2:

* ``import coraplex.alternative_motion_mappings.stretch_motion_mapping`` is REQUIRED -- it registers
  the Stretch-specific motion mappings, otherwise the coraplex actions can't be executed on Stretch.
* The world is built with Stretch (+ ``DifferentialDrive`` base) instead of PR2. ``coraplex.testing``'s
  ``setup_world()`` hardcodes a PR2, so we replicate its apartment/milk setup here with Stretch.
* Stretch has one arm, so every action uses ``Arms.LEFT`` (``ViewManager`` maps any ``Arms`` value to
  the single arm) and the grasp end-effector is resolved via ``ViewManager.get_end_effector_view``
  instead of PR2-specific ``pr2.left_arm.end_effector``. Each ``TransportAction`` picks *and* places,
  freeing the arm, so one arm handles all three objects sequentially.

The visualization / second simulation engine is selectable with ``--sim``:

* ``--sim rviz``   -- publish the world as RViz2 markers + TF (needs RViz2 open to see it).
* ``--sim mujoco`` -- run a MuJoCo physics simulation of the world in its own viewer.

Run it (needs ROS 2 because coraplex.motion_executor imports rclpy)::

    source /opt/ros/jazzy/setup.bash
    source /home/philippe/ros2_ws/install/setup.bash
    workon cram-env
    python ziqi_code/demo_stretch.py --sim rviz
    python ziqi_code/demo_stretch.py --sim mujoco

an rviz2 need to be laundched to see the rviz2 visualization
"""

import argparse
import os
import tempfile
import time

# IMPORTANT: registers the Stretch motion mappings so coraplex can execute actions on Stretch.
import coraplex.alternative_motion_mappings.stretch_motion_mapping  # noqa: F401

from coraplex.datastructures.dataclasses import Context
from coraplex.datastructures.enums import Arms, ApproachDirection, VerticalAlignment
from coraplex.datastructures.grasp import GraspDescription
from coraplex.motion_executor import simulated_robot
from coraplex.plans.factories import sequential
from coraplex.robot_plans.actions.composite.transporting import TransportAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction, MoveTorsoAction
from coraplex.view_manager import ViewManager

from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Drawer,
    Handle,
    Milk,
    Spoon,
)
from semantic_digital_twin.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.spatial_types.spatial_types import Pose
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    DifferentialDrive,
    FixedConnection,
)


def _coraplex_resource(*parts) -> str:
    """Locate ``<repo>/coraplex/resources/<*parts>`` by walking up from this file.

    Robust to where this script lives (it was moved into ``ziqi_code/``).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    while here != os.path.dirname(here):  # stop at the filesystem root
        resources = os.path.join(here, "coraplex", "resources")
        if os.path.isdir(resources):
            return os.path.join(resources, *parts)
        here = os.path.dirname(here)
    raise FileNotFoundError(
        "Could not find coraplex/resources above " + os.path.abspath(__file__)
    )


def _sdt_resource(*parts) -> str:
    """Locate ``<repo>/semantic_digital_twin/resources/<*parts>`` by walking up from this file.

    Mirrors ``_coraplex_resource`` but for the ``semantic_digital_twin`` package's resources,
    where the apartment descriptions live (``resources/urdf/apartment.urdf`` for RViz and
    ``resources/mjcf/apartment.xml`` for MuJoCo).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    while here != os.path.dirname(here):  # stop at the filesystem root
        resources = os.path.join(here, "semantic_digital_twin", "resources")
        if os.path.isdir(resources):
            return os.path.join(resources, *parts)
        here = os.path.dirname(here)
    raise FileNotFoundError(
        "Could not find semantic_digital_twin/resources above "
        + os.path.abspath(__file__)
    )


def _prepare_meshes_for_mujoco(world: "World") -> None:
    """Make the world's meshes exportable to MuJoCo.

    The MuJoCo builder crashes on (a) textured DAE meshes (``'Image' object has no attribute
    'filename'``) and (b) meshes above MuJoCo's 200000-face limit (e.g. Stretch's ``base_link`` and
    the realsense ``d435``). Since the builder references meshes by *file path*, we strip textured
    visuals (so the texture branch is skipped) and decimate oversized meshes to a fresh binary STL,
    repointing ``Mesh.filename`` at it. Meshes then show as solid colours, slightly simplified.
    """
    from semantic_digital_twin.world_description.geometry import Mesh

    try:
        from trimesh.visual import TextureVisuals
    except ImportError:
        TextureVisuals = ()

    max_faces = 200000
    out_dir = os.path.join(tempfile.gettempdir(), "demo_stretch_mujoco_meshes")
    os.makedirs(out_dir, exist_ok=True)

    counter = 0
    for body in world.bodies:
        for shape in list(body.visual.shapes) + list(body.collision.shapes):
            if not isinstance(shape, Mesh):
                continue
            trimesh_obj = getattr(shape, "mesh", None)
            if trimesh_obj is None:
                continue
            # (a) strip textures so the builder's texture-file lookup is skipped
            if TextureVisuals and isinstance(
                getattr(trimesh_obj, "visual", None), TextureVisuals
            ):
                try:
                    trimesh_obj.visual = trimesh_obj.visual.to_color()
                except Exception:
                    pass
            # (b) decimate meshes over MuJoCo's face limit and repoint the file reference
            try:
                if len(trimesh_obj.faces) > max_faces:
                    try:
                        # Proper quadric decimation (needs the `fast_simplification` package).
                        simplified = trimesh_obj.simplify_quadric_decimation(
                            face_count=max_faces - 10000
                        )
                    except Exception:
                        # Backend-free fallback: convex hull (few faces, MuJoCo-friendly).
                        simplified = trimesh_obj.convex_hull
                    out_path = os.path.join(out_dir, f"mesh_{counter}.stl")
                    counter += 1
                    simplified.export(out_path)
                    shape.filename = out_path
            except Exception:
                pass


def setup_world_stretch(sim: str = "rviz") -> World:
    """Same apartment + milk/cereal scene as ``coraplex.testing.setup_world`` but with a Stretch
    (on a ``DifferentialDrive`` base) instead of the hardcoded PR2.

    The apartment is loaded from the ``semantic_digital_twin`` resources in the description format
    that matches the selected engine: the URDF (``resources/urdf/apartment.urdf``) for
    ``--sim rviz`` and the MJCF (``resources/mjcf/apartment.xml``) for ``--sim mujoco``.
    """
    if sim == "mujoco":
        apartment_world = MJCFParser(
            _sdt_resource("mjcf", "apartment.xml")
        ).parse()
    else:  # rviz (default)
        apartment_world = URDFParser.from_file(
            _sdt_resource("urdf", "apartment.urdf")
        ).parse()
    milk_world = STLParser(_coraplex_resource("objects", "milk.stl")).parse()
    cereal_world = STLParser(
        _coraplex_resource("objects", "breakfast_cereal.stl")
    ).parse()
    apartment_world.merge_world(milk_world)
    apartment_world.merge_world(cereal_world)

    stretch_sem_world = URDFParser.from_file(Stretch.get_ros_file_path()).parse()
    with apartment_world.modify_world():
        stretch_root = stretch_sem_world.root
        base_connection = DifferentialDrive.create_with_dofs(
            world=apartment_world,
            parent=apartment_world.root,
            child=stretch_root,
        )
        apartment_world.merge_world(stretch_sem_world, base_connection)
        base_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
            1.5, 2.5, 0
        )

    apartment_world.get_body_by_name("milk.stl").parent_connection.origin = (
        HomogeneousTransformationMatrix.from_xyz_rpy(
            2.37, 2, 1.05, reference_frame=apartment_world.root
        )
    )
    apartment_world.get_body_by_name("breakfast_cereal.stl").parent_connection.origin = (
        HomogeneousTransformationMatrix.from_xyz_rpy(
            2.37, 1.8, 1.05, reference_frame=apartment_world.root
        )
    )
    with apartment_world.modify_world():
        apartment_world.add_semantic_annotation(
            Milk(root=apartment_world.get_body_by_name("milk.stl"))
        )

    return apartment_world


parser = argparse.ArgumentParser(
    description="Stretch pick-and-place demo with a selectable simulation/visualization engine."
)
parser.add_argument(
    "--sim",
    choices=["mujoco", "rviz"],
    default="rviz",
    help=(
        "Engine to run alongside the kinematic executor: "
        "'rviz' publishes the world as RViz2 markers + TF (open RViz2 to see it); "
        "'mujoco' runs a MuJoCo physics simulation of the world in its own viewer. "
        "(default: rviz)"
    ),
)
args, _ = parser.parse_known_args()

world = setup_world_stretch(args.sim)

spoon = STLParser(_coraplex_resource("objects", "spoon.stl")).parse()
bowl = STLParser(_coraplex_resource("objects", "bowl.stl")).parse()

with world.modify_world():
    world.merge_world_at_pose(
        bowl,
        HomogeneousTransformationMatrix.from_xyz_quaternion(
            2.4, 2.2, 1, reference_frame=world.root
        ),
    )
    connection = FixedConnection(
        parent=world.get_body_by_name("cabinet10_drawer_top"),
        child=spoon.root,
        parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
            -0.05, -0.05, 0
        ),
    )
    world.merge_world(spoon, connection)


node = None
if args.sim == "rviz":
    try:
        import rclpy

        rclpy.init()
        from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
            VizMarkerPublisher,
        )

        node = rclpy.create_node("viz_marker")
        v = VizMarkerPublisher(_world=world, node=node).with_tf_publisher()
    except ImportError:
        node = None

stretch = Stretch.from_world(world)
context = Context(world=world, robot=stretch, _debug=False, ros_node=node)

with world.modify_world():
    world_reasoner = WorldReasoner(world)
    world_reasoner.reason()
    world.add_semantic_annotations(
        [
            Bowl(root=world.get_body_by_name("bowl.stl")),
            Spoon(root=world.get_body_by_name("spoon.stl")),
        ]
    )
    world.add_semantic_annotation_recursively(
        Drawer(
            root=world.get_body_by_name("cabinet10_drawer_top"),
            handle=Handle(root=world.get_body_by_name("handle_cab10_t")),
        )
    )

context.evaluate_conditions = False

# Stretch has a single arm; ViewManager resolves it for any Arms value.
end_effector = ViewManager.get_end_effector_view(Arms.LEFT, stretch)

plan = sequential(
    [
        ParkArmsAction(Arms.BOTH),
        MoveTorsoAction(TorsoState.HIGH),
        TransportAction(
            world.get_body_by_name("milk.stl"),
            Pose.from_xyz_rpy(4.9, 3.3, 0.8, yaw=1.57, reference_frame=world.root),
            Arms.LEFT,
        ),
        TransportAction(
            world.get_body_by_name("bowl.stl"),
            Pose.from_xyz_rpy(5, 3.3, 0.75, yaw=1.57, reference_frame=world.root),
            Arms.LEFT,
        ),
        TransportAction(
            world.get_body_by_name("spoon.stl"),
            Pose.from_xyz_rpy(5.1, 3.3, 0.75, yaw=1.57, reference_frame=world.root),
            Arms.LEFT,
            # Stretch's telescoping arm grasps horizontally from the front, so a top-down grasp
            # (VerticalAlignment.TOP, as the PR2 demo uses) has no reachable base pose. NoAlignment
            # lets the planner pick a front grasp Stretch can actually reach.
            GraspDescription(
                ApproachDirection.FRONT,
                VerticalAlignment.NoAlignment,
                end_effector,
            ),
        ),
    ],
    context=context,
).plan

# --- Run the plan, with the selected engine ----------------------------------------------------
# The kinematic `simulated_robot` executor always drives the plan and updates world.state.
# With --sim rviz the motion is shown via the RViz markers/TF published above.
# With --sim mujoco a MuJoCo physics simulation of the SAME world is run as a second engine:
# MujocoSim builds an MJCF from `world` and a synchronizer mirrors world.state into MuJoCo while
# the plan runs.
if args.sim == "mujoco":
    # Set DEMO_MUJOCO_HEADLESS=true to run without the MuJoCo viewer window (headless machine / CI).
    mujoco_headless = os.environ.get("DEMO_MUJOCO_HEADLESS", "false").lower() == "true"
    _prepare_meshes_for_mujoco(world)  # strip textures + decimate >200k-face meshes for MuJoCo

    mujoco_sim = None
    try:
        mujoco_sim = MujocoSim(world=world, headless=mujoco_headless, step_size=1e-3)
        # One-way world->sim sync so MuJoCo mirrors the kinematic plan without its physics fighting
        # the controller. Raise sync_rate_hz (e.g. 30) for full bidirectional co-simulation.
        mujoco_sim.synchronizer.sync_rate_hz = 0

        # The spoon starts nested inside the drawer; when it is picked up MuJoCo rejects the
        # re-parented free joint ("free joint can only be used on top level"). Make runtime
        # model-change mirroring non-fatal so the plan still completes and the robot keeps animating
        # via state sync; the affected attach/detach is simply not reflected in MuJoCo.
        _orig_on_model_change = mujoco_sim.synchronizer.on_model_change

        def _safe_on_model_change(**kwargs):
            try:
                _orig_on_model_change(**kwargs)
            except Exception as model_exc:  # noqa: BLE001
                print(f"[demo_stretch] MuJoCo model-sync skipped a change: {model_exc!r}")

        mujoco_sim.synchronizer.on_model_change = _safe_on_model_change

        mujoco_sim.start_simulation()
        print("[demo_stretch] MuJoCo second engine started.")
    except Exception as exc:  # noqa: BLE001 - keep the demo running even if MuJoCo export fails
        print(f"[demo_stretch] WARNING: MuJoCo second engine could not start: {exc!r}")
        mujoco_sim = None

    try:
        with simulated_robot:
            plan.perform()
        if mujoco_sim is not None and not mujoco_headless:
            # Keep the MuJoCo viewer open briefly so the final scene stays visible.
            time.sleep(float(os.environ.get("DEMO_MUJOCO_LINGER", "10")))
    finally:
        if mujoco_sim is not None:
            mujoco_sim.stop_simulation()
else:  # --sim rviz
    with simulated_robot:
        plan.perform()
