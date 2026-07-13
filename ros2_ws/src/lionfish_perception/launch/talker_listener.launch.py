from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='lionfish_perception',
            executable='talker',
        ),
        Node(
            package='lionfish_perception',
            executable='listener',
        ),
    ])