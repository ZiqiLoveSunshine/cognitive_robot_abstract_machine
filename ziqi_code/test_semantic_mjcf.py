"""
Inspect the *semantic meaning* contained in the kitchen MJCF scene.

This module loads ``semantic_digital_twin/resources/mjcf/kitchen-small.xml`` and surfaces the
meaning the package can extract from it on two levels:

1. **Structural layer** -- what :class:`MJCFParser` puts into the :class:`World` directly: bodies,
   connections (drawers -> :class:`PrismaticConnection`, doors/knobs -> :class:`RevoluteConnection`,
   rigid mounts -> :class:`FixedConnection`) and degrees of freedom.
2. **Inferred semantic layer** -- the high level concepts (:class:`Handle`, :class:`Drawer`,
   :class:`Door`, :class:`Fridge`, ...) that :class:`WorldReasoner` derives from the bare
   kinematic structure.

The tests print what they find so the semantics are visible, and assert the exact counts observed
for ``kitchen-small.xml`` so they double as a regression guard (same style as
``test_semantic_annotations.test_generated_semantic_annotations``).

Run it -- ``cram-env`` has no ``pytest-xdist``, so the ``-n auto`` baked into ``pytest.ini`` must
be overridden or the run aborts before printing anything::

    pytest ziqi_code/test_semantic_mjcf.py -o addopts="-s -v"
    # or simply:
    python ziqi_code/test_semantic_mjcf.py
"""

import os.path
from collections import Counter

import pytest

from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Drawer,
    Fridge,
    Handle,
    Wardrobe,
)
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    PrismaticConnection,
    RevoluteConnection,
)

def _repo_resource_dir(*parts) -> str:
    """
    Locate ``<repo>/semantic_digital_twin/resources/<*parts>`` by walking up from this file.

    Robust to where this module lives in the repo (it was moved from the test tree into
    ``ziqi_code/``), so the path keeps working if the file is moved again.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    while here != os.path.dirname(here):  # stop at the filesystem root
        resources = os.path.join(here, "semantic_digital_twin", "resources")
        if os.path.isdir(resources):
            return os.path.join(resources, *parts)
        here = os.path.dirname(here)
    raise FileNotFoundError(
        "Could not find semantic_digital_twin/resources above " + os.path.abspath(__file__)
    )


MJCF_DIR = _repo_resource_dir("mjcf")

# Substrings in MuJoCo body names that carry kitchen semantics.
SEMANTIC_NAME_CUES = (
    "handle",
    "door",
    "drawer",
    "fridge",
    "oven",
    "sink",
    "island",
    "dish_washer",
    "stove",
)


@pytest.fixture
def kitchen_mjcf_parser():
    """An :class:`MJCFParser` for the small kitchen scene (mirrors test_mjcf.py)."""
    return MJCFParser(os.path.join(MJCF_DIR, "kitchen-small.xml"))


def _body_name(entity) -> str:
    """The plain string name of a kinematic structure entity."""
    return entity.name.name


def test_kitchen_mjcf_structural_semantics(kitchen_mjcf_parser):
    """
    The raw layer: parse the MJCF and inspect the geometry/kinematics the parser produced.

    Drawers show up as prismatic (sliding) joints, doors and knobs as revolute (hinge) joints,
    and everything else is rigidly mounted via fixed joints. The body names themselves already
    encode a lot of meaning (``oven_area_oven_door_handle`` etc.).
    """
    world = kitchen_mjcf_parser.parse()
    world.validate()

    bodies = world.bodies
    connections = world.connections
    dofs = world.degrees_of_freedom

    print("\n=== kitchen-small.xml :: structural layer ===")
    print(f"bodies:               {len(bodies)}")
    print(f"connections (joints): {len(connections)}")
    print(f"degrees of freedom:   {len(dofs)}")

    prismatic = world.get_connections_by_type(PrismaticConnection)
    revolute = world.get_connections_by_type(RevoluteConnection)
    fixed = world.get_connections_by_type(FixedConnection)

    print("\n-- connections by type --")
    print(f"PrismaticConnection (drawer slides): {len(prismatic)}")
    for c in prismatic:
        print(f"    slide  -> {_body_name(c.child)}")
    print(f"RevoluteConnection  (door/knob hinges): {len(revolute)}")
    for c in revolute:
        print(f"    hinge  -> {_body_name(c.child)}")
    print(f"FixedConnection     (rigid mounts): {len(fixed)}")

    print("\n-- bodies carrying semantic name cues --")
    for cue in SEMANTIC_NAME_CUES:
        matches = [_body_name(b) for b in bodies if cue in _body_name(b).lower()]
        if matches:
            print(f"  {cue:<12}: {len(matches)}  e.g. {matches[:3]}")

    handle_bodies = [b for b in bodies if "handle" in _body_name(b).lower()]

    # Exact counts for the current kitchen-small.xml scene (regression guard).
    assert len(bodies) == 77
    assert len(connections) == 76
    assert len(dofs) == 24  # one per prismatic + revolute joint (15 + 9)
    assert len(prismatic) == 15  # drawer slides
    assert len(revolute) == 9  # oven door + 5 oven/stove knobs + fridge door + dishwasher (x2)
    assert len(fixed) == 52
    assert len(handle_bodies) == 18


def test_kitchen_mjcf_inferred_semantic_annotations(kitchen_mjcf_parser):
    """
    The meaning layer: run :class:`WorldReasoner` over the parsed world and inspect the semantic
    annotations it infers (handles, drawers, doors, ...).

    Inference works out of the box -- the RDR rules ship with the package -- and behaves the same
    whether the world came from URDF or MJCF. ``infer_semantic_annotations`` both returns the
    inferred annotations and registers them on the world.
    """
    world = kitchen_mjcf_parser.parse()

    reasoner = WorldReasoner(world)
    annotations = reasoner.infer_semantic_annotations()

    counts = Counter(type(a).__name__ for a in annotations)
    print("\n=== kitchen-small.xml :: inferred semantic layer ===")
    print(f"total inferred semantic annotations: {len(annotations)}")
    for type_name, count in sorted(counts.items()):
        examples = [
            _body_name(a.root)
            for a in annotations
            if type(a).__name__ == type_name and getattr(a, "root", None) is not None
        ]
        print(f"  {type_name:<12}: {count:>3}  e.g. {examples[:3]}")

    # Cross-check that inference also registered the annotations on the world.
    handles = world.get_semantic_annotations_by_type(Handle)
    drawers = world.get_semantic_annotations_by_type(Drawer)
    doors = world.get_semantic_annotations_by_type(Door)
    fridges = world.get_semantic_annotations_by_type(Fridge)
    wardrobes = world.get_semantic_annotations_by_type(Wardrobe)
    print(
        f"\nvia world.get_semantic_annotations_by_type -> "
        f"Handle={len(handles)}, Drawer={len(drawers)}, Door={len(doors)}, "
        f"Fridge={len(fridges)}, Wardrobe={len(wardrobes)}"
    )

    # Exact counts inferred by the shipped RDR rules on kitchen-small.xml (regression guard).
    assert len(annotations) == 40
    assert len(handles) == 18
    assert len(drawers) == 14
    assert len(doors) == 3  # oven door, fridge door, dishwasher door
    assert len(fridges) == 1
    assert len(wardrobes) == 4  # cabinet-like areas: oven_area, kitchen_island, sink_area, fridge_area


if __name__ == "__main__":
    import sys

    # Allow `python test_semantic_mjcf.py` to run this module directly. We delegate to pytest so
    # the fixtures and the conftest SymbolGraph setup the reasoner needs are applied, and override
    # pytest.ini's addopts -- cram-env has no pytest-xdist, so the inherited `-n auto` would
    # otherwise abort the run before anything is printed.
    sys.exit(pytest.main([__file__, "-o", "addopts=-s -v"]))
