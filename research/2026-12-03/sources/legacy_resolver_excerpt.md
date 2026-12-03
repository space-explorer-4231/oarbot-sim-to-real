# Legacy whole-body controller audit

Repository: rpiRobotics/Assistive-Robotics
Commit: eefd0498486e6b0c6376941c4b115892d5b9c689
File: src/oarbot_control/src/oarbot_redundancy_resolver.py

The inspected source imports `rospy`, publishes `geometry_msgs/Twist` and Kinova
velocity messages, and uses a QP solver. It allocates a requested end-effector
twist between arm and base; it is not a trained policy. This ROS 1 implementation
is not a drop-in ROS 2 Jazzy/Isaac Lab controller. Its frames, joint conventions,
hardware limits and optimization formulation require an explicit port and test.
No physical robot commands were sent during this audit.

Permanent source link:
https://github.com/rpiRobotics/Assistive-Robotics/blob/eefd0498486e6b0c6376941c4b115892d5b9c689/src/oarbot_control/src/oarbot_redundancy_resolver.py
