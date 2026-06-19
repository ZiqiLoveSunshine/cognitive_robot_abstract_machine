import os
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.adapters.ros.visualization.viz_marker import VizMarkerPublisher
import rclpy
import time

def _repo_resource_dir(*parts) -> str:
    """Locate ``<repo>/semantic_digital_twin/resources/<*parts>`` by walking up from this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    while here != os.path.dirname(here):  # stop at the filesystem root
        resources = os.path.join(here, "semantic_digital_twin", "resources")
        if os.path.isdir(resources):
            return os.path.join(resources, *parts)
        here = os.path.dirname(here)
    raise FileNotFoundError(
        "Could not find semantic_digital_twin/resources above " + os.path.abspath(__file__)
    )


def kitchen_world():
    path = _repo_resource_dir("urdf", "kitchen-small.urdf")
    parser = URDFParser.from_file(file_path=path)
    world = parser.parse()
    world.validate()
    return world

if __name__ == "__main__":

    world = kitchen_world()
    rclpy.init()
    node = rclpy.create_node("kitchen_world_viz")
    creator = VizMarkerPublisher(node=node, _world=world).with_tf_publisher()
    time.sleep(100)
    # print(world)