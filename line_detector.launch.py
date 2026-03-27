from launch import LaunchDescription
from launch.actions import ExecuteProcess
import os

def generate_launch_description():
    script_path = os.path.join(os.path.dirname(__file__), 'line_detector_node.py')
    venv_python = os.path.join(os.path.dirname(__file__), 'venv/bin/python3')

    return LaunchDescription([
        ExecuteProcess(
            cmd=[venv_python, script_path,
                 '--ros-args',
                 '-p', 'video_path:=/home/zry/下载/VID_20260326_202145.mp4',
                 '-p', 'use_gpu:=true',
                 '-p', 'canny_low:=50',
                 '-p', 'canny_high:=150',
                 '-p', 'hough_threshold:=80',
                 '-p', 'min_line_length:=50',
                 '-p', 'max_line_gap:=10'],
            output='screen'
        )
    ])
