"""N0 初始轨迹，N1 下降接触，N2 接触偏转，N3 保持纵向接触横移。"""

import copy
import math
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, Vector3
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from tutorial_interfaces.msg import Cloud

from .contact_analysis import estimate_rotation_center
from .motion_planning import Motion_planning
from .n3_contact_optimizer import N3ContactConfig, N3ContactOptimizer
from .tac3d_test import gripper_force_direct, gripper_force_only

CONTACT_GRAPH_DIR = Path(
    "/home/armyhand/contact_point_estimation_and_scene_reconstruct/robot_pivoting_estimate"
)
if CONTACT_GRAPH_DIR.exists() and str(CONTACT_GRAPH_DIR) not in sys.path:
    sys.path.append(str(CONTACT_GRAPH_DIR))
try:
    from contact_line_factor_graph import (  # type: ignore
        GtsamContactLineISAM2,
        ROTATION_LEFT_GT,
        ROTATION_RIGHT_GT,
        TRANS_LEFT_GT,
        TRANS_RIGHT_GT,
        select_top_n_indices,
        estimate_rigid_transform_kabsch,
        initial_line_from_object_poses,
        normalize,
    )
    from gtsam_tactile_factor_graph import make_pose, se3_log  # type: ignore
except Exception as exc:
    raise ImportError(
        f"Failed to import contact-line estimation dependencies from {CONTACT_GRAPH_DIR}"
    ) from exc

# 偏转使用原优化器。N3 只执行平面轨迹和接触力调节。
ROTATION_INPUTS = ('P_l', 'P_r', 'Fr_l', 'Fr_r', 'F_l', 'F_r', 'pose')


class MinimumJerkPosePlanner(Node):
    def __init__(self):
        super().__init__('min_jerk_pose_planner_py')
        self.Q = None
        self.cmd = Pose()
        self._trajectory_command_position = None
        self._trajectory_velocity = np.zeros(3, dtype=float)
        self.admittance_displacement = np.zeros(6, dtype=float)
        self.admittance_velocity = np.zeros(6, dtype=float)
        self.admittance_mass = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 80.0], dtype=float)
        self.admittance_stiffness = np.array([1000.0, 1000.0, 1000.0, 12000.0, 12000.0, 12000.0],dtype=float)
        self.admittance_damping = 3 * np.sqrt(self.admittance_mass * self.admittance_stiffness)
        self.admittance_target_wrench = np.array([0.01, 0.01, 2.0, 0.0, 0.0, 0.0], dtype=float)
        self.initial = None
        self.current = None
        self.target = None
        self.total_time = 0.0
        self.freq = 100
        self.velocity = 0.004 ##轨迹的期望运动速度m/s
        self.rotation_w = 0.02 ##轨迹的期望角速度rad/s
        self.start_time = None
        self.X, self.Y, self.Z = None, None, None
        self.world_rotation_line_point = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.world_rotation_line_direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.world_rotation_angle = np.deg2rad(-20.0)
        self.world_rotation_position_step = 0.006
        self.small_rotation_sequence = (
            (np.deg2rad(3.0), np.array([1., 0., 0.])),
            (np.deg2rad(-3.0), np.array([1., 0., 0.])),
            (np.deg2rad(3.0), np.array([0., 1., 0.])),
            (np.deg2rad(-3.0), np.array([0., 1., 0.])),
        )
        self.n3_displacement_xy = np.array([0.0, -0.1])  # 基坐标系，m
        self.n3_force_limit_xy = 2.0  # 每个横向分量的绝对值，N

        self.pose_pub = self.create_publisher(Pose, '/lbr/command/pose', 1)
        self.pose_sub = self.create_subscription(Pose, '/lbr/state/pose',
                                                 self.on_pose, 1)

        self.P_l = None  # 左手Tac3D marker点位置分布数据
        self.P_r = None  # 右手Tac3D marker点位置分布数据
        self.D_l = None  # 左手marker点位移分布数据
        self.D_r = None  # 右手marker点位移分布数据
        self.F_l = None  # 左手力分布
        self.F_r = None  # 右手力分布
        self.Fr_l = None  # 左手合力数据
        self.Fr_r = None  # 右手合力数据
        self.Mr_l = None  # 左手合力数据
        self.Mr_r = None  # 右手合力数据

        self.m = 0
        self.F_x_1 = np.zeros(0)
        self.F_y_1 = np.zeros(0)
        self.F_z_1 = np.zeros(0)
        self.f_x_mean = None
        self.f_y_mean = None
        self.f_z_mean = None
        self.N_list = []
        self.Force_left = []  # 左手合力集合
        self.Force_right = []  # 右手合力集合
        self.Matrix_left = []
        self.Matrix_right = []
        self.Force_dis_left = []  # 左手力分布集合
        self.Force_dis_right = []  # 右手力分布集合
        self.Position_left = []
        self.Position_right = []
        self.Displacement_left = []
        self.Displacement_right = []
        self.F_x, self.F_y, self.F_z, self.R_x, self.R_y, self.R_z = [], [], [], [], [], []
        self.Pose, self.Time, self.Quat = [], [], []
        self.fordis_left_mean, self.fordis_right_mean = 0.0, 0.0

        self.force_inside_flag = False
        self.force_above_flag = False
        self.moment_above_flag = False
        self.force_control_flag = False
        # 各轴独立保存微分历史。原 PID 的积分增益为零。
        self.force_pid_previous_error = np.zeros(3)
        self._adjustment_started = None
        self.i = 0
        self.N = 0
        self.contact_rotation_motion_count = 0
        self.n_now = 0

        self.window_size = 20
        self.contact_active = False
        self.contact_region = None
        self.contact_region_candidates = []
        self._contact_region_window = 200
        self._contact_region_samples = []
        self.Slip_score = []
        self._input_times = {}
        self._rotation_config = N3ContactConfig(linear_speed=self.velocity, angular_speed=self.rotation_w)
        self._rotation_optimizer = None
        self._rotation_trajectory = None
        self._rotation_lever_arm_segments = []
        self._rotation_reference_samples = []
        self._rotation_reference_count = 100
        self.estimated_contact_normal = None
        self._reference_rotation = None
        self._rotation_last_reason = None
        self._contact_frames = 0
        self._reference_stamps = (-np.inf, -np.inf)
        self.contact_line_frame_step = 5
        self.contact_line_min_frames = self.contact_line_frame_step + 1
        self.contact_line_top_n = 50
        self.contact_line_rebuild_result = None
        self.contact_line_lock = threading.Lock()

        self.P_l_sub = self.create_subscription(
            Cloud, '/positions_l', self.on_P_l, 10)
        self.P_r_sub = self.create_subscription(
            Cloud, '/positions_r', self.on_P_r, 10)
        self.D_l_sub = self.create_subscription(
            Cloud, '/displacements_l', self.on_D_l, 10)
        self.D_r_sub = self.create_subscription(
            Cloud, '/displacements_r', self.on_D_r, 10)
        self.F_l_sub = self.create_subscription(
            Cloud, '/forces_l', self.on_F_l, 10)
        self.F_r_sub = self.create_subscription(
            Cloud, '/forces_r', self.on_F_r, 10)
        self.Fr_l_sub = self.create_subscription(
            Vector3, '/resultant_force_l', self.on_Fr_l, 10)
        self.Fr_r_sub = self.create_subscription(
            Vector3, '/resultant_force_r', self.on_Fr_r, 10)
        self.Mr_l_sub = self.create_subscription(
            Vector3, '/resultant_moment_l', self.on_Mr_l, 10)
        self.Mr_r_sub = self.create_subscription(
            Vector3, '/resultant_moment_r', self.on_Mr_r, 10)

    def on_P_l(self, msg: Cloud):
        xyz = np.vstack([msg.row1, msg.row2, msg.row3]).T  # shape (400,3)
        self.P_l = xyz
        self._note_sample('P_l')

    def on_P_r(self, msg: Cloud):
        xyz = np.vstack([msg.row1, msg.row2, msg.row3]).T  # shape (400,3)
        self.P_r = xyz
        self._note_sample('P_r')

    def on_D_l(self, msg: Cloud):
        xyz = np.vstack([msg.row1, msg.row2, msg.row3]).T  # shape (400,3)
        self.D_l = xyz
        self._note_sample('D_l')

    def on_D_r(self, msg: Cloud):
        xyz = np.vstack([msg.row1, msg.row2, msg.row3]).T  # shape (400,3)
        self.D_r = xyz
        self._note_sample('D_r')

    def on_F_l(self, msg: Cloud):
        xyz = np.vstack([msg.row1, msg.row2, msg.row3]).T  # shape (400,3)
        self.F_l = xyz
        self._note_sample('F_l')

    def on_F_r(self, msg: Cloud):
        xyz = np.vstack([msg.row1, msg.row2, msg.row3]).T  # shape (400,3)
        self.F_r = xyz
        self._note_sample('F_r')

    @staticmethod
    def _tactile_vector(msg: Vector3):
        # 任一分量无效就丢弃整帧，避免把异常值当作接触力或用于零偏标定。
        vector = np.array([[msg.x, msg.y, msg.z]], dtype=float)
        if not np.isfinite(vector).all() or np.any(np.abs(vector) > 1e10):
            vector.fill(np.nan)
        return vector

    def on_Fr_l(self, msg: Vector3):
        self.Fr_l = self._tactile_vector(msg)
        self._note_sample('Fr_l')

    def on_Fr_r(self, msg: Vector3):
        self.Fr_r = self._tactile_vector(msg)
        self._note_sample('Fr_r')

    def on_Mr_l(self, msg: Vector3):
        self.Mr_l = self._tactile_vector(msg)
        self.Matrix_left.append(self.Mr_l)

    def on_Mr_r(self, msg: Vector3):
        self.Mr_r = self._tactile_vector(msg)
        self.Matrix_right.append(self.Mr_r)

    def on_pose(self, msg):
        self._note_sample('pose')
        if self.initial is None:  ##确定任务规划的起点
            self.initial = msg
            self.cmd.position.x = self.initial.position.x
            self.cmd.position.y = self.initial.position.y
            self.cmd.position.z = self.initial.position.z
            self.cmd.orientation = self.initial.orientation
            self.get_logger().info('Initial pose received.')

        else:
            # 如果已有初始与目标 且 未启动轨迹
            if self.start_time is None:
                if any(v is None for v in (self.Fr_r, self.Fr_l, self.Mr_r, self.Mr_l)):
                    self.get_logger().info('Waiting for tac3d information.')
                else:
                    if -10.5 < self.Fr_r[0, 2] < -8 and -10.5 < self.Fr_l[0, 2] < -8 and self.force_inside_flag == False:
                        # self.force_inside_flag = True
                        self.start_time = self.get_clock().now().to_msg().sec + \
                                          self.get_clock().now().to_msg().nanosec * 1e-9
                        self.get_logger().info('Starting minimum jerk trajectory.')
                    else:
                        if self.i % 100 == 0:
                            self.get_logger().info(f'Fr_r= {self.Fr_r}, Fr_l= {self.Fr_l}')
            # 如果轨迹已经启动
            if self.start_time is not None:
                if -15 < self.Fr_r[0, 2] < -5 and -15 < self.Fr_l[0, 2] < -5:
                    self.force_inside_flag = True
                else:
                    self.force_inside_flag = False
                    self.get_logger().info('The force is out of range!.')
                    self.get_logger().info(f'Fr_r= {self.Fr_r}, Fr_l= {self.Fr_l}')

                if self.force_inside_flag:
                    self.current = msg
                    if self.m < 20:
                        f_x, f_y, f_z, r_x, r_y, r_z = gripper_force_direct(self.Fr_l, self.Fr_r, self.Mr_l, self.Mr_r)
                        self.F_x_1 = np.append(self.F_x_1, f_x)
                        self.F_y_1 = np.append(self.F_y_1, f_y)
                        self.F_z_1 = np.append(self.F_z_1, f_z)
                        self.m += 1
                    elif self.m == 20:
                        self.f_x_mean = np.mean(self.F_x_1)
                        self.f_y_mean = np.mean(self.F_y_1)
                        self.f_z_mean = np.mean(self.F_z_1)
                        self.get_logger().info(
                            f'The mean initial force is f_x={self.f_x_mean}, f_y={self.f_y_mean}, f_z={self.f_z_mean}')
                        self.m += 1
                    else:
                        self.publish_at_time()

        self.i += 1

    def _realtime_tactile_sample_ready(self) -> bool:
        """检查当前时刻所需的全部 Tac3D 话题是否已提供有效样本。"""
        samples = (
            self.P_l,
            self.P_r,
            self.D_l,
            self.D_r,
            self.F_l,
            self.F_r,
            self.Fr_l,
            self.Fr_r,
            self.Mr_l,
            self.Mr_r,
        )
        if any(sample is None for sample in samples):
            return False
        marker_samples = [np.asarray(sample) for sample in samples[:6]]
        if any(
                sample.ndim != 2 or sample.shape[1] != 3
                for sample in marker_samples
        ):
            return False
        if len({sample.shape[0] for sample in marker_samples}) != 1:
            return False
        return all(np.all(np.isfinite(np.asarray(sample))) for sample in samples)

    def rotate_pose_about_world_line(self, position, quat, line_point, line_direction, angle):
        line_point = np.asarray(line_point, dtype=np.float64)
        line_direction = np.asarray(line_direction, dtype=np.float64)
        direction_norm = np.linalg.norm(line_direction)
        if direction_norm < 1e-12:
            return np.asarray(position, dtype=np.float64), quat
        line_direction = line_direction / direction_norm
        delta_rot = R.from_rotvec(line_direction * angle)
        relative_position = np.asarray(position, dtype=np.float64) - line_point
        rotated_position = delta_rot.apply(relative_position) + line_point
        current_rot = R.from_quat(quat)
        rotated = delta_rot * current_rot
        return rotated_position, rotated.as_quat()

    def generate_rotation_path_points(self, start_position, start_quat, line_point, line_direction, total_angle,
                                      position_step):
        start_position = np.asarray(start_position, dtype=np.float64)
        start_quat = np.asarray(start_quat, dtype=np.float64)
        line_point = np.asarray(line_point, dtype=np.float64)
        line_direction = np.asarray(line_direction, dtype=np.float64)
        direction_norm = np.linalg.norm(line_direction)
        if direction_norm < 1e-12:
            return [start_position.copy()], [start_quat.copy()]

        line_direction = line_direction / direction_norm
        relative_position = start_position - line_point
        radial_component = relative_position - np.dot(relative_position, line_direction) * line_direction
        rotation_radius = np.linalg.norm(radial_component)
        arc_length = rotation_radius * abs(total_angle)

        if arc_length < 1e-12 or position_step <= 0.0:
            num_segments = 1
        else:
            num_segments = max(1, int(np.ceil(arc_length / position_step)))

        path_points = []
        path_quats = []
        for step_index in range(1, num_segments + 1):
            angle = total_angle * step_index / num_segments
            rotated_position, rotated_quat = self.rotate_pose_about_world_line(
                position=start_position,
                quat=start_quat,
                line_point=line_point,
                line_direction=line_direction,
                angle=angle,
            )
            path_points.append(rotated_position)
            path_quats.append(rotated_quat)

        return path_points, path_quats

    def As_planner(self):
        if self.initial is not None and self.target is not None:
            M = Motion_planning(dx=0.001, dy=0.001, dz=0.001)
            start = np.array([self.initial.position.x, self.initial.position.y, self.initial.position.z])
            self.total_time = 0.0
            Points_recover = []
            Quats_recover = []
            Points_recover.append(start)
            q0 = np.array([self.initial.orientation.x,
                           self.initial.orientation.y,
                           self.initial.orientation.z,
                           self.initial.orientation.w])
            Quats_recover.append(q0)
            if self.N == 0:
                Points_recover.append(start.copy() + np.array([0.0, 0.0, 0.01]))
                Points_recover.append(start.copy() + np.array([0.0, 0.0, 0.0]))
                Quats_recover.append(np.array([0.0,
                                               math.sin(89.9 * math.pi / 180),
                                               0.0,
                                               math.cos(89.9 * math.pi / 180)]))
                Quats_recover.append(np.array([0.0,
                                               math.sin(90.0 * math.pi / 180),
                                               0.0,
                                               math.cos(90.0 * math.pi / 180)]))

            elif self.N == 1:  # 最多下降 100 mm，接触后停止推进
                Points_recover.extend((start + [0.0, 0.0, -0.05], start + [0.0, 0.0, -0.1]))
                Quats_recover.extend((q0.copy(), q0.copy()))

            elif self.N == 2: ##绕接触线旋转
                self.world_rotation_angle, self.world_rotation_line_direction = (
                    self.small_rotation_sequence[self.contact_rotation_motion_count])
                self.world_rotation_line_point = start - [0.0, 0.0, 0.4]
                self.get_logger().info(
                    f'N2 rotation {self.contact_rotation_motion_count + 1} around '
                    f'{self.world_rotation_line_direction} at {self.world_rotation_line_point}')
                rotation_path_points, rotation_path_quats = self.generate_rotation_path_points(
                    start_position=start,
                    start_quat=q0,
                    line_point=self.world_rotation_line_point,
                    line_direction=self.world_rotation_line_direction,
                    total_angle=self.world_rotation_angle,
                    position_step=self.world_rotation_position_step,
                )
                Points_recover.extend(rotation_path_points)
                Quats_recover.extend(rotation_path_quats)

            elif self.N == 3:
                delta = np.r_[self.n3_displacement_xy, 0.0]
                Points_recover.extend((start + 0.5 * delta, start + delta))
                Quats_recover.extend((q0.copy(), q0.copy()))
                self.get_logger().info(f'N3 horizontal travel (m): {delta}')

            else:
                return
            if len(Points_recover) != len(Quats_recover):
                self.get_logger().error(
                    f'Invalid trajectory: {len(Points_recover)} points but {len(Quats_recover)} orientations.')
                return
            for j in range(len(Points_recover) - 1):
                quat_angle = abs(np.arccos(np.clip(np.dot(Quats_recover[j], Quats_recover[j + 1]), -1.0, 1.0)) * 2.0)
                self.total_time += max(np.linalg.norm(Points_recover[j + 1] - Points_recover[j]) / self.velocity,
                                       quat_angle / self.rotation_w)

            self.get_logger().info(f"N={self.N}. Press 'q' and Enter to continue...")
            while input().strip() != 'q':
                self.get_logger().info("Press 'q' and Enter to continue...")
            self.X, self.Y, self.Z, self.Q = M.path_smoothing(
                Path_points=Points_recover, Path_quats=Quats_recover,
                t_final=self.total_time, freq=self.freq)
            self._reset_motion()

    def _smooth_trajectory_position(self, desired_position):
        """Limit commanded Cartesian velocity and acceleration between cycles."""
        desired_position = np.asarray(desired_position, dtype=float)
        if self._trajectory_command_position is None:
            self._trajectory_command_position = np.array([
                self.cmd.position.x, self.cmd.position.y, self.cmd.position.z
            ], dtype=float)
            self._trajectory_velocity[:] = 0.0

        dt = 1.0 / self.freq
        max_speed = 1.2 * self.velocity
        max_acceleration = 0.03
        requested_velocity = (desired_position - self._trajectory_command_position) / dt
        requested_speed = np.linalg.norm(requested_velocity)
        if requested_speed > max_speed:
            requested_velocity *= max_speed / requested_speed
        velocity_delta = requested_velocity - self._trajectory_velocity
        max_velocity_delta = max_acceleration * dt
        velocity_delta_norm = np.linalg.norm(velocity_delta)
        if velocity_delta_norm > max_velocity_delta:
            velocity_delta *= max_velocity_delta / velocity_delta_norm
        self._trajectory_velocity += velocity_delta
        self._trajectory_command_position += self._trajectory_velocity * dt
        return self._trajectory_command_position.copy()

    def _update_admittance(self, f_vec, r_vec):
        """Update six-axis compliant displacement from force and moment."""
        dt = 1.0 / self.freq
        measured_wrench = np.concatenate((f_vec, r_vec))
        if not np.all(np.isfinite(measured_wrench)):
            self.admittance_velocity *= 0.9
            return self.admittance_displacement.copy()
        wrench_error = measured_wrench - self.admittance_target_wrench
        acceleration = (
            wrench_error
            - self.admittance_damping * self.admittance_velocity
            - self.admittance_stiffness * self.admittance_displacement
        ) / self.admittance_mass
        self.admittance_velocity += acceleration * dt

        velocity_limits = np.array([0.001, 0.001, 0.001, 0.03, 0.03, 0.03])
        self.admittance_velocity = np.clip(
            self.admittance_velocity, -velocity_limits, velocity_limits)
        self.admittance_displacement += self.admittance_velocity * dt
        return self.admittance_displacement.copy()

    @staticmethod
    def _apply_orientation_offset(base_quat, delta_quat):
        """Apply a world-frame compliance rotation to a trajectory quaternion."""
        base_quat = np.asarray(base_quat, dtype=float)
        delta_quat = np.asarray(delta_quat, dtype=float)
        if (not np.all(np.isfinite(base_quat)) or
                not np.all(np.isfinite(delta_quat)) or
                np.linalg.norm(base_quat) < 1e-9 or
                np.linalg.norm(delta_quat) < 1e-9):
            return base_quat
        base_quat /= np.linalg.norm(base_quat)
        delta_quat /= np.linalg.norm(delta_quat)
        return (R.from_quat(delta_quat) * R.from_quat(base_quat)).as_quat()

    def _note_sample(self, name):
        self._input_times[name] = time.monotonic()

    def _reset_motion(self):
        self._trajectory_command_position = None
        self._trajectory_velocity.fill(0.0)
        self.admittance_displacement.fill(0.0)
        self.admittance_velocity.fill(0.0)

    def _reset_force_control(self):
        self.force_control_flag = False
        self.force_above_flag = False
        self.moment_above_flag = False
        self.force_pid_previous_error.fill(0.0)
        self._adjustment_started = None

    def _finish_trajectory(self, next_stage):
        self.initial = None
        self.total_time = 0.0
        self.n_now = 0
        self.X, self.Y, self.Z, self.Q = None, None, None, None
        self._reset_motion()
        self._reset_force_control()
        self.force_inside_flag = False
        self.N = next_stage

    def _pid_velocity(self, axis, error):
        """沿用原 PID 的 P、D 增益和限速，返回 m/s，各轴互不串扰。"""
        derivative = (error - self.force_pid_previous_error[axis]) * self.freq
        self.force_pid_previous_error[axis] = error
        velocity = 0.0035 * error + 0.001 * derivative
        # 卸力时微分项可能瞬间反向，超限期间禁止继续向受阻方向施力。
        if self.N in (1, 3) and velocity * error <= 0.0:
            velocity = 0.0035 * error
        return float(np.clip(velocity, -0.0035, 0.0035))

    def _adjustment_timed_out(self):
        now = time.monotonic()
        if self._adjustment_started is None:
            self._adjustment_started = now
        if now - self._adjustment_started < self._rotation_config.wrench_recovery_timeout:
            return False
        self.get_logger().warning(f'N{self.N} adjustment timeout. Holding pose.', throttle_duration_sec=1.0)
        return True

    def _adjust_z(self, force, moment, *, allow_motion=True):
        """原力/力矩恢复区间。调力时始终检查当前载荷，避免旧力矩误差压过已超限的力。"""
        # 失压时力矩也可能为零，先恢复纵向支持力。
        if self.N != 0 and moment < 40.0 and (force <= 0.5 or self.force_above_flag and moment <= 0.05):
            self.force_above_flag = True
            self.moment_above_flag = False
        if self.moment_above_flag:
            restored = 18.0 < moment < 22.0 and 0.7 < force < 2.0
        else:
            restored = 0.5 < moment < 40.0 and 2.0 < force < 2.5
        if restored:
            self.force_above_flag = self.moment_above_flag = False
            self.force_pid_previous_error[2] = 0.0
            return

        if allow_motion:
            error = self._vertical_error(force, moment)
            dz = self._pid_velocity(2, error) / self.freq
            if self.N == 1:
                # 短暂接触后失压，调力也不得突破本次下降的终点。
                dz = max(dz, min(0.0, self.Z[-1] - self.cmd.position.z))
            self.cmd.position.z += dz

    def _vertical_error(self, force, moment):
        error = force - 2.1 if self.force_above_flag else 0.0
        if self.moment_above_flag:
            error += 0.3 * (moment - 19.0)
        if self.N in (0, 2):
            return error
        # 力矩已回到目标区间，但支持力仍不满足力矩恢复条件时，继续调节支持力。
        if self.moment_above_flag and 18.0 < moment < 22.0 and 0.5 < force < 10.0:
            return force - 1.35
        if force >= 10.0 or moment >= 40.0:
            return max(error, force - 2.1, 0.3 * (moment - 19.0))
        if force <= 0.5:
            return force - 2.1
        return error

    def _update_contact_region(self, force, moment):
        """用连续两个稳定窗口估计夹爪坐标系下的接触区域，力矩单位为 N·mm。"""
        samples = self._contact_region_samples
        required_frames = self._contact_region_window + 1
        samples.append(np.concatenate((force, moment)))
        del samples[:-required_frames]
        if len(samples) < required_frames:
            return

        self.contact_region = None
        self.contact_region_candidates = []
        wrenches = np.asarray(samples)
        force_norms = np.linalg.norm(wrenches[:, :3], axis=1)
        moment_norms = np.linalg.norm(wrenches[:, 3:], axis=1)
        if not (np.isfinite(wrenches).all() and np.all((0.5 < force_norms) & (force_norms < 10.0))
                and np.all(wrenches[:, 2] > 0.5) and np.all(moment_norms < 40.0)):
            return

        mean_tolerance = np.array([0.2, 0.2, 0.2, 2.0, 2.0, 2.0])
        std_tolerance = np.array([0.2, 0.2, 0.2, 1.0, 1.0, 1.0])
        for window in (wrenches[:-1], wrenches[1:]):
            first_half, second_half = np.split(window, 2)
            mean_change = np.abs(second_half.mean(axis=0) - first_half.mean(axis=0))
            std_change = np.abs(second_half.std(axis=0) - first_half.std(axis=0))
            if np.any(mean_change > mean_tolerance) or np.any(std_change > std_tolerance):
                return

        force, moment = wrenches[1:].mean(axis=0).reshape(2, 3)
        force_to_pose_axes = np.array([-1.0, 1.0, -1.0])
        force *= force_to_pose_axes
        moment *= force_to_pose_axes
        approach = R.from_quat(self.Quat[-1]).inv().apply([0.0, 0.0, -1.0])
        normal_axis = int(np.argmax(np.abs(approach)))
        normal_force = np.zeros(3)
        normal_force[normal_axis] = force[normal_axis]
        if (abs(force[normal_axis]) < 1.5 * np.linalg.norm(force - normal_force)
                or approach[normal_axis] * force[normal_axis] >= 0.0):
            return

        transverse_position = np.cross(normal_force, moment) / np.dot(normal_force, normal_force)
        signs = np.where(np.abs(transverse_position) > 1.0, np.sign(transverse_position), 0).astype(int)
        signs[normal_axis] = int(np.sign(approach[normal_axis]))
        self.contact_region_candidates = [
            '/'.join(('+' if sign > 0 else '-') + axis for sign, axis in zip(octant, 'XYZ'))
            for octant in ((sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
            if all(known == 0 or known == sign for known, sign in zip(signs, octant))
        ]
        if len(self.contact_region_candidates) == 1:
            self.contact_region = self.contact_region_candidates[0]

    def _collect_rotation_reference(self, force, normal_known=True):
        """取初次纵向接触的稳定合力方向作为偏转初值，不假设已知平面法向。"""
        samples = self._rotation_reference_samples
        samples.append(force.copy())
        del samples[:-self._rotation_reference_count]
        if (len(samples) < self._rotation_reference_count
                or len(self._contact_region_samples) <= self._contact_region_window):
            return
        forces = np.asarray(samples)
        if np.any(np.std(forces, axis=0) >= 0.1):
            return
        mean_force = forces.mean(axis=0)
        if normal_known:
            self.estimated_contact_normal = np.array([0.08598544, -0.01797746, 0.99613419], dtype=float)
        else:
            self.estimated_contact_normal = mean_force / np.linalg.norm(mean_force)
        normal_forces = forces @ self.estimated_contact_normal
        tangential = forces - normal_forces[:, None] * self.estimated_contact_normal
        self._normal_reference = float(normal_forces.mean())
        self._tangent_reference = float(np.linalg.norm(tangential, axis=1).mean())
        self._reference_rotation = R.from_quat(self.Quat[-1])
        self.get_logger().info(
            f'N1 stable contact: n={self.estimated_contact_normal}, '
            f'Fn={self._normal_reference:.3f} N, Ft={self._tangent_reference:.3f} N, '
            f'contact region candidates (gripper frame)={self.contact_region_candidates}')
        self._finish_trajectory(2)

    def _follow_path(self):
        """N0 原轨迹和 N1 初触前的下降轨迹。"""
        k = self.n_now
        target = np.array([self.X[k], self.Y[k], self.Z[k]])
        self.n_now += 1
        orientation = self.Q[k]
        if self.N == 0 and self.contact_active:
            target[:2] += self.admittance_displacement[:2]
            target[2] = self.cmd.position.z + self.admittance_velocity[2] / self.freq
            orientation = self._apply_orientation_offset(
                orientation, R.from_rotvec(self.admittance_displacement[3:]).as_quat())
        position = self._smooth_trajectory_position(target)
        if self.N == 1:
            position[2] = max(position[2], self.Z[-1])
        self.cmd.position.x, self.cmd.position.y, self.cmd.position.z = position
        self.cmd.orientation.x, self.cmd.orientation.y, self.cmd.orientation.z, self.cmd.orientation.w = orientation

    def _publish_initial(self, force, moment, mean_force, mean_moment):
        """N0 保留原始运动、接触导纳和力/力矩门限。"""
        if self.force_control_flag:
            self.admittance_displacement.fill(0.0)
            self.admittance_velocity.fill(0.0)
            self._adjust_z(mean_force, mean_moment)
            if not (self.force_above_flag or self.moment_above_flag):
                self._reset_force_control()
            return
        if self.n_now >= len(self.X):
            self.contact_active = False
            self._finish_trajectory(1)
            return
        if self.contact_active:
            self._update_admittance(force, moment)
        force_ok = 0.5 < mean_force < 10.0
        moment_ok = 0.05 < mean_moment < 40.0
        if force_ok and moment_ok:
            if not self.contact_active:
                self.contact_active = True
        elif self.contact_active or mean_force > 11.0 or mean_moment > 50.0:
            self.force_control_flag = True
            self.force_above_flag = not force_ok
            self.moment_above_flag = not moment_ok
        self._follow_path()

    def _publish_approach(self, force, moment, mean_force, mean_moment):
        """N1 只在有纵向支撑时采集偏转参考。未接触走完行程则保持当前位置。"""
        if not self.contact_active:
            if force[2] > 0.5:
                self.contact_active = True
                self._reset_motion()
                self._contact_frames = 0
                self.get_logger().info('N1 plane contact. Holding XY and collecting reference.')
            elif np.linalg.norm(force) > 11.0 or np.linalg.norm(moment) > 50.0:
                self.get_logger().warning('N1 stopped: wrench limit before contact.', throttle_duration_sec=1.0)
                return
            elif self.n_now < len(self.X):
                self._follow_path()
                return
            else:
                self.get_logger().warning('N1 descent ended without contact.', throttle_duration_sec=1.0)
                return

        stamps = (self._input_times['Fr_l'], self._input_times['Fr_r'])
        if any(t <= old for t, old in zip(stamps, self._reference_stamps)):
            return
        self._reference_stamps = stamps
        self._contact_frames += 1
        force_norm = np.linalg.norm(force)
        moment_norm = np.linalg.norm(moment)
        # 初触后的均值窗口还含有空载帧，先保持当前位置，超载则立即调力。
        if self._contact_frames < self.window_size:
            if 0.5 < force[2] and force_norm < 10.0 and moment_norm < 40.0:
                return
            mean_force, mean_moment = force_norm, moment_norm
        if self._contact_frames == self.window_size and not 2.1 < mean_force < 2.5:
            self.force_above_flag = True
        if force_norm > 11.0 or force[2] <= 0.5:
            mean_force = force[2] if force[2] <= 0.5 else force_norm
        if moment_norm > 50.0:
            mean_moment = moment_norm
        self.force_above_flag |= not 0.5 < mean_force < 10.0
        self.moment_above_flag |= not 0.05 < mean_moment < 40.0
        if self.force_above_flag or self.moment_above_flag:
            self._rotation_reference_samples.clear()
            self._contact_region_samples.clear()
            self.force_control_flag = True
            self._adjust_z(mean_force, mean_moment, allow_motion=not self._adjustment_timed_out())
            return
        if self.force_control_flag:
            self._reset_force_control()
        self._update_contact_region(force, moment)
        self._collect_rotation_reference(force)

    def _publish_horizontal(self, force, moment, mean_force, mean_moment):
        """N3 横向保持接触。触发调力后，恢复则进入 N4，超时则保持位姿。"""
        # 与偏转优化器的力坐标约定一致，使用偏转开始前的固定轴。
        if not self.contact_active:
            return
        relative = R.from_quat(self.Quat[-1]) * self._reference_rotation.inv()
        bias = np.array([self.f_x_mean, self.f_y_mean, self.f_z_mean])
        force = relative.apply(force + bias) - bias
        over_xy = np.abs(force[:2]) > self.n3_force_limit_xy
        xy_over_limit = over_xy.any()
        if np.linalg.norm(moment) > 50.0:
            mean_moment = np.linalg.norm(moment)
        force_in_range = 0.5 < force[2] < 10.0 and 0.5 < mean_force < 10.0
        self.force_above_flag |= not force_in_range
        self.moment_above_flag |= not 0.05 < mean_moment < 40.0
        k = self.n_now
        current_xy = self.Pose[-1][:2]
        if not self.force_control_flag and (xy_over_limit or self.force_above_flag or self.moment_above_flag):
            self.force_control_flag = True
            self._reset_motion()
            self.get_logger().info(f'N3 paused at {k}, force={force}, moment={mean_moment:.2f}')

        if self.force_control_flag:
            if self._adjustment_timed_out():
                return
            if self.force_above_flag or self.moment_above_flag:
                self._adjust_z(force[2], mean_moment)
            elif xy_over_limit:
                self._update_admittance(force, moment)
                self.cmd.position.z += self.admittance_velocity[2] / self.freq

            if force_in_range and not (xy_over_limit or self.force_above_flag or self.moment_above_flag):
                self.get_logger().info(
                    f'N3 adjustment complete at {k}. Entering N4. '
                    f'force={force} N, mean_moment={mean_moment:.2f} N·mm, position={self.Pose[-1]} m')
                self._finish_trajectory(4)
                return

            # 参考 node_10，只有超限的横向轴在实测位置上叠加修正速度 / 频率。
            for axis, field, target in ((0, 'x', 0.05), (1, 'y', 0.1)):
                if over_xy[axis]:
                    velocity = self._pid_velocity(axis, force[axis] - target)
                    setattr(self.cmd.position, field, current_xy[axis] + velocity / self.freq)
                else:
                    self.force_pid_previous_error[axis] = 0.0
            return

        self._update_admittance(force, moment)
        self.cmd.position.z += self.admittance_velocity[2] / self.freq
        target_xy = np.array([self.X[k], self.Y[k]])
        # 每周期限制横向步长，实测位置到达终点后再结束。
        error = target_xy - current_xy
        distance = np.linalg.norm(error)
        step = self.velocity / self.freq
        if distance > step:
            error *= step / distance
        self.cmd.position.x, self.cmd.position.y = current_xy + error
        self.cmd.orientation.x, self.cmd.orientation.y, self.cmd.orientation.z, self.cmd.orientation.w = self.Q[k]
        if k == len(self.X) - 1:
            if distance <= 0.25 * step:
                self.get_logger().info('N3 horizontal motion complete.')
                self._finish_trajectory(4)
        elif distance <= 2.0 * step:
            self.n_now += 1

    def _record_rotation_lever_arm_sample(self, quat):
        segment = self._rotation_lever_arm_segments[-1]
        force = np.zeros(3)
        moment = np.zeros(3)
        clouds = []
        for points, distributed, indices, rotation, translation in zip(
                (self.P_l, self.P_r), (self.F_l, self.F_r), segment['indices'],
                (ROTATION_LEFT_GT, ROTATION_RIGHT_GT), (TRANS_LEFT_GT, TRANS_RIGHT_GT)):
            positions = np.asarray(points, dtype=float) @ rotation.T + translation
            forces = np.asarray(distributed, dtype=float) @ rotation.T
            force += forces.sum(axis=0)
            moment += np.cross(positions, forces).sum(axis=0)
            clouds.append(positions[indices])
        segment['samples'].append((force, moment, np.vstack(clouds), quat.copy()))

    def _report_rotation_lever_arm_fits(self, segments):
        from scipy.optimize import least_squares

        def rigid_fit(source, target):
            weights = np.ones(len(source))
            for iteration in range(8):
                normalized = weights / weights.sum()
                source_center = normalized @ source
                target_center = normalized @ target
                left, singular, right = np.linalg.svd(
                    ((source - source_center) * normalized[:, None]).T @ (target - target_center))
                correction = np.diag([1.0, 1.0, np.linalg.det(right.T @ left.T)])
                rotation = right.T @ correction @ left.T
                translation = target_center - rotation @ source_center
                errors = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
                scale = max(0.01, 1.4826 * np.median(np.abs(errors - np.median(errors))))
                weights = np.minimum(1.0, 1.345 * scale / np.maximum(errors, 1e-12))
            return rotation, translation

        for stage_index, segment in enumerate(segments, start=1):
            axis = segment['axis']
            direction = ('+' if segment['angle'] >= 0.0 else '-') + 'XYZ'[axis]
            prefix = (f'（偏转阶段{stage_index}：{direction}；'
                      f'偏转角度：{abs(np.rad2deg(segment["angle"])):.3f}度；')
            try:
                samples = segment['samples']
                if len(samples) < 8:
                    raise ValueError('旋转采样不足8帧')
                source = samples[0][2]
                forces, moments = [], []
                for force, moment, cloud, quat in samples:
                    rotation, translation = rigid_fit(source, cloud)
                    forces.append(rotation.T @ force)
                    moments.append(rotation.T @ (moment - np.cross(translation, force)))
                forces = np.asarray(forces)
                moments = np.asarray(moments)
                if not np.all(np.isfinite(forces)) or not np.all(np.isfinite(moments)):
                    raise ValueError('力或力矩包含无效值')
                design = np.zeros((len(forces), 3, 3))
                design[:, 0, 1], design[:, 0, 2] = forces[:, 2], -forces[:, 1]
                design[:, 1, 0], design[:, 1, 2] = -forces[:, 2], forces[:, 0]
                design[:, 2, 0], design[:, 2, 1] = forces[:, 1], -forces[:, 0]
                columns = [component for component in range(3) if component != axis]
                design = design[:, axis, :][:, columns]
                target = moments[:, axis]
                centered = design - design.mean(axis=0)
                centered_target = target - target.mean()
                if np.linalg.matrix_rank(centered, tol=1e-8) < 2:
                    raise ValueError('横向力臂不可辨识：力变化未覆盖两个独立方向')
                if np.linalg.norm(centered_target) < 1e-12:
                    raise ValueError('旋转轴力矩变化不足，NRMSE不可计算')
                initial = np.linalg.lstsq(centered, centered_target, rcond=1e-8)[0]
                scale = max(float(np.std(centered_target)) * 0.15, 1e-8)
                result = least_squares(
                    lambda lever: (centered @ lever - centered_target) / scale,
                    initial, loss='soft_l1')
                if not result.success or not np.all(np.isfinite(result.x)):
                    raise ValueError('力臂拟合未收敛')
                intercept = np.mean(target - design @ result.x)
                residual = target - (design @ result.x + intercept)
                nrmse = np.linalg.norm(residual) / np.linalg.norm(centered_target)
                lever = np.zeros(3)
                lever[columns] = result.x
                lever_text = ','.join(
                    '不可观测' if component == axis else f'{lever[component]:.6f}'
                    for component in range(3))
                self.get_logger().info(
                    prefix + f'拟合NRMSE：{nrmse:.6f}；参考力臂(mm)：[{lever_text}]；'
                    f'模式：marker_fixed_origin；采样帧数：{len(samples)}）')
            except (ValueError, np.linalg.LinAlgError) as exc:
                self.get_logger().warning(prefix + f'拟合不可用：{exc}）')

    def _publish_rotation_optimized(self, force, moment, in_target_range):
        """N2 沿用原偏转优化器及四段轨迹，保留其接触、时效和摩擦约束。"""
        config = self._rotation_config
        position, quat = self.Pose[-1], self.Quat[-1]
        sensor_times = tuple(self._input_times.get(k, -np.inf) for k in ROTATION_INPUTS)
        controller = self._rotation_optimizer
        if controller is None:
            if not self.contact_active or time.monotonic() - min(sensor_times) > config.sensor_timeout:
                return
            self._rotation_marker_indices = [
                np.argsort(np.linalg.norm(values, axis=1))[-50:] for values in (self.F_l, self.F_r)
            ]
        clouds = [
            ((rotation @ np.asarray(points)[indices].T).T + translation) / 1000.0
            for points, indices, rotation, translation in zip(
                (self.P_l, self.P_r), self._rotation_marker_indices,
                (ROTATION_LEFT_GT, ROTATION_RIGHT_GT), (TRANS_LEFT_GT, TRANS_RIGHT_GT))
        ]
        if controller is None:
            # 仅下降时无法辨识三维 K，用原优化器的各向同性回退值。
            # 平均力定向后切向参考可能为零，须为摩擦约束保留力余量。
            mu_safe = max(config.mu_floor,
                          (1.2 * self._tangent_reference + config.force_reserve) / self._normal_reference)
            try:
                controller = N3ContactOptimizer(
                    position, quat, clouds, config,
                    force_bias=np.array([self.f_x_mean, self.f_y_mean, self.f_z_mean]),
                    normal=self.estimated_contact_normal, stiffness=None,
                    normal_force_reference=self._normal_reference,
                    tangent_force_reference=self._tangent_reference, mu_safe=mu_safe)
            except (ValueError, np.linalg.LinAlgError) as exc:
                self.get_logger().error(f'N2 initialization stopped: {exc}', throttle_duration_sec=1.0)
                return
            self._rotation_optimizer = controller
        if self._rotation_trajectory is not self.X:
            controller.start_segment()
            self._rotation_trajectory = self.X
            self._rotation_lever_arm_segments.append({
                'axis': int(np.argmax(np.abs(self.world_rotation_line_direction))),
                'angle': self.world_rotation_angle,
                'samples': [],
                'indices': [
                    np.argsort(np.median(np.linalg.norm(
                        np.asarray(history[-30:], dtype=float), axis=2), axis=0))[-80:]
                    for history in (self.Displacement_left, self.Displacement_right)
                ],
                'frame_count': 0,
            })
            self._record_rotation_lever_arm_sample(quat)

        k = self.n_now
        target = np.array([self.X[k], self.Y[k], self.Z[k]])
        command, orientation, advance = controller.step(
            position, quat, force, moment, target, self.Q[k],
            self.world_rotation_line_point, clouds, sensor_times, self.contact_active,
            final_point=k == len(self.X) - 1, force_control=not in_target_range,
            wrench_in_target=in_target_range)
        status = controller.status
        if status.get('mode') == 'recovery' and status.get('pid_recovery'):
            self.force_control_flag = True
            self.force_above_flag |= (status['normal_force'] <= 0.1
                                      or not 0.5 < status['force_norm'] < 10.0)
            self.moment_above_flag |= not 0.05 < status['moment_norm'] < 40.0
            error = self._vertical_error(status['force_norm'], status['moment_norm'])
            correction = self._pid_velocity(2, error)
            command = position.copy()
            command[2] += correction / self.freq
            controller.command_position = command.copy()
            controller.previous_velocity[2] = correction
        elif self.force_control_flag and controller.wrench_recovery_started_at is None:
            self._reset_force_control()
        self.cmd.position.x, self.cmd.position.y, self.cmd.position.z = command
        self.cmd.orientation.x, self.cmd.orientation.y, self.cmd.orientation.z, self.cmd.orientation.w = orientation
        reason = status.get('reason', '')
        if self.i % 75 == 0 or reason != self._rotation_last_reason:
            self.get_logger().info(
                f'N2 optimizer: point={k}/{len(self.X)}, mode={status.get("mode")}, '
                f'reason={reason}, force={status.get("force_norm")}, moment={status.get("moment_norm")}, '
                f'optimized_delta={status.get("optimized_delta_position")}')
        self._rotation_last_reason = reason
        if advance:
            segment = self._rotation_lever_arm_segments[-1]
            segment['frame_count'] += 1
            if segment['frame_count'] % 5 == 0:
                previous_quat = segment['samples'][-1][3]
                if (R.from_quat(quat) * R.from_quat(previous_quat).inv()).magnitude() > 1e-6:
                    self._record_rotation_lever_arm_sample(quat)
            self.n_now += 1
        near_end = (reason in ('no_progress_timeout', 'friction_recovery')
                    and self.n_now >= len(self.X) - 4)
        if self.n_now < len(self.X) and not near_end:
            return
        if near_end:
            self.get_logger().warning(f'N2 segment stopped near endpoint: {reason}')
            self._rotation_optimizer = None
        self.contact_rotation_motion_count += 1
        self._rotation_trajectory = None
        if self.contact_rotation_motion_count < len(self.small_rotation_sequence):
            self._finish_trajectory(2)
            return
        threading.Thread(target=self._report_rotation_lever_arm_fits,
                         args=(self._rotation_lever_arm_segments,), daemon=True).start()
        self.contact_rotation_motion_count = 0
        self._rotation_optimizer = None
        self._finish_trajectory(3)

    def publish_at_time(self):
        self.cmd = copy.deepcopy(self.current)  ##发布量的原始值为当前位置
        stamp = self.get_clock().now().to_msg()
        current_time = stamp.sec + stamp.nanosec * 1e-9
        if self.N in (1, 2, 3):
            # 力矩还依赖两侧位移云。已启动的偏转优化器自行检查另外七路输入。
            inputs = ('D_l', 'D_r')
            if self.N != 2 or self._rotation_optimizer is None:
                inputs += ROTATION_INPUTS
            oldest = min(self._input_times.get(key, -np.inf) for key in inputs)
            if time.monotonic() - oldest > self._rotation_config.sensor_timeout:
                self._rotation_reference_samples.clear()
                self._contact_region_samples.clear()
                self.get_logger().warning('Waiting for fresh pose and tactile data.', throttle_duration_sec=1.0)
                return
        if not self._realtime_tactile_sample_ready():
            self._rotation_reference_samples.clear()
            self._contact_region_samples.clear()
            if self.i % 100 == 0:
                self.get_logger().info('Waiting for complete realtime Tac3D data.')
            return
        ##进行触觉反馈探索
        if all(v is not None for v in (self.Fr_r, self.Fr_l, self.Mr_r, self.Mr_l)):
            f_x, f_y, f_z = gripper_force_only(self.Fr_l, self.Fr_r)
            f_x = f_x - self.f_x_mean
            f_y = f_y - self.f_y_mean
            f_z = f_z - self.f_z_mean

            self.F_x.append(f_x)
            self.F_y.append(f_y)
            self.F_z.append(f_z)
            self.Force_dis_left.append(self.F_l)
            self.Force_dis_right.append(self.F_r)
            self.Force_left.append(self.Fr_l)
            self.Force_right.append(self.Fr_r)
            self.Position_left.append(self.P_l)
            self.Position_right.append(self.P_r)
            self.Displacement_left.append(self.D_l)
            self.Displacement_right.append(self.D_r)
            self.Pose.append(np.array(
                [self.current.position.x, self.current.position.y, self.current.position.z]))
            self.Quat.append(np.array(
                [self.current.orientation.x, self.current.orientation.y, self.current.orientation.z,
                 self.current.orientation.w]))
            self.Time.append(current_time)
            self.N_list.append(self.N)

            ##检测contact是否开始，然后进行估计
            baseline_frames = 30
            top_n = 50
            if len(self.Force_dis_left) < baseline_frames:
                print('continue collect frames')
                self.R_x.append(0.0)
                self.R_y.append(0.0)
                self.R_z.append(0.0)
            elif len(self.Force_dis_left) == baseline_frames:
                fordis_left = np.asarray(self.Force_dis_left, dtype=float)
                fordis_right = np.asarray(self.Force_dis_right, dtype=float)
                self.fordis_left_mean = np.mean(fordis_left, axis=0)
                self.fordis_right_mean = np.mean(fordis_right, axis=0)
                self.R_x.append(0.0)
                self.R_y.append(0.0)
                self.R_z.append(0.0)
            else:
                """由实时缓存计算夹爪坐标系合力和合力矩。"""
                position_left = np.asarray(self.Position_left[-baseline_frames:], dtype=float)
                position_right = np.asarray(self.Position_right[-baseline_frames:], dtype=float)
                displacement_left = np.asarray(self.Displacement_left[-baseline_frames:], dtype=float)
                displacement_right = np.asarray(self.Displacement_right[-baseline_frames:], dtype=float)
                fordis_left = np.asarray(self.Force_dis_left[-baseline_frames:], dtype=float)
                fordis_right = np.asarray(self.Force_dis_right[-baseline_frames:], dtype=float)

                # Tac3D 的分布力也需要使用接触前样本消除零偏。
                fordis_left = fordis_left - self.fordis_left_mean
                fordis_right = fordis_right - self.fordis_right_mean

                # 计算传感器坐标系下的力矩。
                torque_left_sensor = np.cross(position_left, fordis_left)  # (T, 400, 3)
                torque_right_sensor = np.cross(position_right, fordis_right)  # (T, 400, 3)
                # 转化到世界坐标系
                torque_left_world = np.array(
                    [
                        (ROTATION_LEFT_GT @ torque_left_sensor[t].T).T
                        for t in range(len(torque_left_sensor))
                    ]
                )
                torque_right_world = np.array(
                    [
                        (ROTATION_RIGHT_GT @ torque_right_sensor[t].T).T
                        for t in range(len(torque_right_sensor))
                    ]
                )
                rotation_center_world_left, rotation_center_world_right = estimate_rotation_center(
                    position_left,
                    position_right,
                    displacement_left,
                    displacement_right,
                    ROTATION_LEFT_GT,
                    ROTATION_RIGHT_GT,
                    top_n=top_n,
                    min_rotation_deg=0.5,
                    min_motion_mm=0.02,
                    regularization=1e-3, )
                d_right = -(rotation_center_world_right + np.array([0.0, 4.0, 0.0]))
                d_left = -(rotation_center_world_left + np.array([0.0, -4.0, 0.0]))
                ##计算转换到世界坐标系下的力矩
                fordis_left_W = np.array(
                    [(ROTATION_LEFT_GT @ fordis_left[t].T).T for t in range(len(fordis_left))]
                )
                fordis_right_W = np.array(
                    [(ROTATION_RIGHT_GT @ fordis_right[t].T).T for t in range(len(fordis_right))]
                )
                torque_left_add_world = np.array(
                    [np.cross(d_left[t], fordis_left_W[t]) for t in range(len(fordis_left_W))]
                )  # (T, 400, 3)
                torque_right_add_world = np.array(
                    [np.cross(d_right[t], fordis_right_W[t]) for t in range(len(fordis_right_W))]
                )  # (T, 400, 3)
                torque_additional = np.sum(torque_left_add_world, axis=1) + np.sum(
                    torque_right_add_world, axis=1
                )  # (T, 3)
                # 计算总力矩
                total_torque_left = np.sum(torque_left_world, axis=1)  # (T, 3)
                total_torque_right = np.sum(torque_right_world, axis=1)  # (T, 3)
                moment = total_torque_left + total_torque_right + torque_additional

                ##计算合力矢量
                f_vec = np.array([f_x, f_y, f_z])
                r_vec = moment[-1]
                self.R_x.append(r_vec[0])
                self.R_y.append(r_vec[1])
                self.R_z.append(r_vec[2])
                # N0 保持原来的滤波方式。后续阶段每帧只统计一次。
                forces = np.column_stack([a[-self.window_size:] for a in (self.F_x, self.F_y, self.F_z)])
                if self.N == 0:
                    forces = np.vstack((forces[1:], f_vec))
                moments = np.column_stack([a[-self.window_size:] for a in (self.R_x, self.R_y, self.R_z)])
                force_norm = np.linalg.norm(forces.mean(axis=0))
                moment_norm = np.linalg.norm(moments.mean(axis=0))

                if self.X is None:
                    if self.N < 4:
                        self.As_planner()
                elif self.N == 0:
                    self._publish_initial(f_vec, r_vec, force_norm, moment_norm)
                elif self.N == 1:
                    self._publish_approach(f_vec, r_vec, force_norm, moment_norm)
                elif self.N == 2:
                    in_range = 0.5 < force_norm < 10.0 and 0.05 < moment_norm < 40.0
                    self._publish_rotation_optimized(f_vec, r_vec, in_range)
                elif self.N == 3:
                    self._publish_horizontal(f_vec, r_vec, force_norm, moment_norm)
                self.pose_pub.publish(self.cmd)

                if self.i % 75 == 0:
                    self.get_logger().info(
                        f'N={self.N}, point={self.n_now}/{len(self.X)}, F={f_vec}, M={r_vec}, '
                        f'force_control={self.force_control_flag}, '
                        f'Gripper_pose={self.Pose[-1]}, Gripper_quat={self.Quat[-1]}')


ESTIMATION_QUEUE_MAX_SIZE = 500
ESTIMATION_FRAME_MAX_COUNT = 75
CONTROL_PERIOD_SECONDS = 0.01
HISTORY_MAX_FRAMES = 500
SAVE_QUEUE_MAX_SIZE = 4
RESULT_QUEUE_MAX_SIZE = 32


def _put_latest(target_queue, item) -> bool:
    try:
        target_queue.put_nowait(item)
        return True
    except queue.Full:
        try:
            target_queue.get_nowait()
        except queue.Empty:
            return False
        try:
            target_queue.put_nowait(item)
            return True
        except queue.Full:
            return False


def _pose_from_sample(sample: dict) -> np.ndarray:
    rotation = R.from_quat(sample["quat"]).as_matrix()
    return make_pose(rotation, np.asarray(sample["position"], dtype=float) * 1000.0)


def _tactile_transform_from_sample(
        sample: dict,
        initial_points: np.ndarray,
        selected_indices: np.ndarray,
        transforms_GS: np.ndarray,
) -> np.ndarray:
    left_current = (
        ROTATION_LEFT_GT @ np.asarray(sample["position_left"], dtype=float).T
    ).T + TRANS_LEFT_GT
    current_points = left_current[selected_indices]
    rotation, translation = estimate_rigid_transform_kabsch(
        initial_points, current_points
    )
    return transforms_GS @ make_pose(rotation, translation)


def _append_factor_graph_frame(
        estimator: GtsamContactLineISAM2,
        gripper_pose: np.ndarray,
        tactile_transform: np.ndarray,
        force: np.ndarray,
        moment: np.ndarray,
) -> int:
    estimator.tactile_transforms = np.concatenate(
        [estimator.tactile_transforms, tactile_transform[None, :, :]], axis=0
    )
    estimator.gripper_poses = np.concatenate(
        [estimator.gripper_poses, gripper_pose[None, :, :]], axis=0
    )
    estimator.forces = np.concatenate(
        [estimator.forces, force.reshape(1, 3)], axis=0
    )
    estimator.moments = np.concatenate(
        [estimator.moments, moment.reshape(1, 3)], axis=0
    )
    estimator.tactile_measurements = np.concatenate(
        [estimator.tactile_measurements, se3_log(tactile_transform)[None, :]], axis=0
    )
    object_pose = gripper_pose @ tactile_transform
    estimator.initial_object_poses = np.concatenate(
        [estimator.initial_object_poses, object_pose[None, :, :]], axis=0
    )
    initial_point, initial_direction = initial_line_from_object_poses(
        estimator.initial_object_poses
    )
    estimator.initial_point = np.asarray(initial_point, dtype=float)
    estimator.initial_direction = normalize(initial_direction)

    index = len(estimator.gripper_poses) - 1
    estimator.add_step(index)
    return index


def _current_factor_graph_result(
        estimator: GtsamContactLineISAM2,
        index: int,
        session_id: int,
        sample_time: float,
        queued_at: float,
        compute_seconds: float,
) -> dict:
    values = estimator.isam.calculateEstimate()
    point = estimator.point_array(values.atPoint3(estimator.line_point_key(index)))
    direction = normalize(
        estimator.point_array(values.atPoint3(estimator.line_direction_key(index)))
    )
    return {
        "type": "estimate",
        "session_id": session_id,
        "processed_frames": index + 1,
        "sample_time": sample_time,
        "queued_at": queued_at,
        "compute_seconds": compute_seconds,
        "representative_point": point,
        "representative_direction": direction,
    }


def contact_line_estimation_process(input_queue, result_queue) -> None:
    try:
        os.nice(5)
    except OSError:
        pass
    rclpy.init(args=None)
    process_node = rclpy.create_node('contact_line_factor_graph_estimator')
    estimator = None
    session_id = None
    initial_points = None
    selected_indices = None
    pending_frames = []
    transforms_GS = np.array([
        [-1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, -1, 300],
        [0, 0, 0, 1]
    ], dtype=float)

    try:
        while True:
            message = input_queue.get()
            message_type = message.get("type")
            if message_type == "stop":
                break
            if message_type == "reset":
                estimator = None
                session_id = int(message["session_id"])
                initial_points = None
                selected_indices = None
                pending_frames = []
                continue
            if message_type == "end":
                if session_id == int(message["session_id"]):
                    estimator = None
                    initial_points = None
                    selected_indices = None
                    pending_frames = []
                continue
            if message_type != "sample":
                continue

            sample_session_id = int(message["session_id"])
            if sample_session_id != session_id:
                estimator = None
                session_id = sample_session_id
                initial_points = None
                selected_indices = None
                pending_frames = []
            if estimator is not None and len(estimator.gripper_poses) >= ESTIMATION_FRAME_MAX_COUNT:
                initial_point, initial_direction = initial_line_from_object_poses(
                    estimator.initial_object_poses
                )
                retain_count = max(1, int(message["min_frames"]))
                retain_start = max(
                    0, len(estimator.gripper_poses) - retain_count
                )
                gripper_poses = np.array(
                    estimator.gripper_poses[retain_start:], copy=True
                )
                tactile_transforms = np.array(
                    estimator.tactile_transforms[retain_start:], copy=True
                )
                forces = np.array(estimator.forces[retain_start:], copy=True)
                moments = np.array(estimator.moments[retain_start:], copy=True)
                estimator = GtsamContactLineISAM2(
                    gripper_poses=gripper_poses,
                    tactile_transforms=tactile_transforms,
                    initial_point=initial_point,
                    initial_direction=initial_direction,
                    forces=forces,
                    moments=moments,
                )
                estimator.tactile_transforms = tactile_transforms
                for index in range(len(gripper_poses)):
                    estimator.add_step(index)

            started_at = time.perf_counter()
            try:
                gripper_pose = _pose_from_sample(message)
                if initial_points is None:
                    selected_indices = select_top_n_indices(
                        np.asarray(message["selection_displacement_left"], dtype=float),
                        n=int(message["top_n"]),
                    )
                    left_initial = (
                        ROTATION_LEFT_GT
                        @ np.asarray(message["position_left"], dtype=float).T
                    ).T + TRANS_LEFT_GT
                    initial_points = left_initial[selected_indices]

                tactile_transform = _tactile_transform_from_sample(
                    message,
                    initial_points,
                    selected_indices,
                    transforms_GS,
                )
                force = np.asarray(message["force"], dtype=float).reshape(3)
                moment = np.asarray(message["moment"], dtype=float).reshape(3)

                if estimator is None:
                    pending_frames.append(
                        (gripper_pose, tactile_transform, force, moment)
                    )
                    if len(pending_frames) < int(message["min_frames"]):
                        continue
                    gripper_poses = np.asarray(
                        [frame[0] for frame in pending_frames]
                    )
                    tactile_transforms = np.asarray(
                        [frame[1] for frame in pending_frames]
                    )
                    forces = np.asarray([frame[2] for frame in pending_frames])
                    moments = np.asarray([frame[3] for frame in pending_frames])
                    initial_object_poses = np.asarray([
                        gripper @ tactile
                        for gripper, tactile in zip(gripper_poses, tactile_transforms)
                    ])
                    initial_point, initial_direction = initial_line_from_object_poses(
                        initial_object_poses
                    )
                    estimator = GtsamContactLineISAM2(
                        gripper_poses=gripper_poses,
                        tactile_transforms=tactile_transforms,
                        initial_point=initial_point,
                        initial_direction=initial_direction,
                        forces=forces,
                        moments=moments,
                    )
                    estimator.tactile_transforms = tactile_transforms
                    for index in range(len(pending_frames)):
                        estimator.add_step(index)
                    pending_frames = []
                else:
                    index = _append_factor_graph_frame(
                        estimator,
                        gripper_pose,
                        tactile_transform,
                        force,
                        moment,
                    )

                compute_seconds = time.perf_counter() - started_at
                result = _current_factor_graph_result(
                    estimator,
                    index,
                    session_id,
                    float(message["sample_time"]),
                    float(message["queued_at"]),
                    compute_seconds,
                )
                _put_latest(result_queue, result)
            except Exception as exc:
                _put_latest(result_queue, {
                    "type": "error",
                    "session_id": session_id,
                    "message": repr(exc),
                })
                process_node.get_logger().error(f'Contact line estimation failed: {exc}')
    finally:
        process_node.destroy_node()
        rclpy.shutdown()


class AsyncNpzWriter:
    def __init__(self) -> None:
        self._queue = queue.Queue(maxsize=SAVE_QUEUE_MAX_SIZE)
        self._savez = np.savez
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.dropped_jobs = 0
        self.errors = []

    def submit(self, path, *, wait_for_space=False, **data) -> bool:
        safe_data = {
            name: list(value) if isinstance(value, list) else np.array(value, copy=True)
            for name, value in data.items()
        }
        job = (str(path), safe_data)
        if wait_for_space:
            self._queue.put(job)
        else:
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                self.dropped_jobs += 1
                return False
        return True

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                path, data = job
                try:
                    self._savez(path, **data)
                except Exception as exc:
                    self.errors.append((path, repr(exc)))
            finally:
                self._queue.task_done()

    def close(self) -> None:
        self._queue.join()
        self._queue.put(None)
        self._thread.join()


class DecoupledMinimumJerkPosePlanner(MinimumJerkPosePlanner):
    def __init__(self):
        self.pose_state_lock = threading.Lock()
        self.latest_pose = None
        super().__init__()

        self.control_callback_group = MutuallyExclusiveCallbackGroup()
        self.control_timer = self.create_timer(
            CONTROL_PERIOD_SECONDS,
            self.control_timer_callback,
            callback_group=self.control_callback_group,
        )
        self.monitor_timer = self.create_timer(
            1.0,
            self.report_realtime_status,
            callback_group=self.control_callback_group,
        )

        context = mp.get_context("spawn")
        self.estimation_queue = context.Queue(maxsize=ESTIMATION_QUEUE_MAX_SIZE)
        self.estimation_result_queue = context.Queue(maxsize=RESULT_QUEUE_MAX_SIZE)
        self.estimation_process = context.Process(
            target=contact_line_estimation_process,
            args=(self.estimation_queue, self.estimation_result_queue),
            daemon=True,
        )
        self.estimation_process.start()

        self.async_writer = AsyncNpzWriter()
        self.contact_session_id = 0
        self.contact_session_sample_count = 0
        self.estimation_dropped_frames = 0
        self.estimation_processed_frames = 0
        self.estimation_compute_seconds = 0.0
        self.estimation_result_age = math.inf
        self.estimation_limit_reported = False
        self.last_control_started_at = None
        self.control_period_max = 0.0
        self.control_deadline_misses = 0
        self.control_execution_max = 0.0
        self.control_execution_overruns = 0
        self.control_period_overruns = 0
        self.control_samples = 0
        self.stream_chunk_index = 0
        self.stream_records = []
        self.stream_contact_point_index = 0
        self.force_torque_plot_history = {
            "Time": [], "F_x": [], "F_y": [], "F_z": [],
            "R_x": [], "R_y": [], "R_z": [], "Pose": [],
        }
        self.rebuild_contact_point_history = []

    def on_pose(self, msg):
        with self.pose_state_lock:
            self.latest_pose = copy.deepcopy(msg)
            self._note_sample('pose')

    def on_Mr_l(self, msg):
        super().on_Mr_l(msg)
        if len(self.Matrix_left) > HISTORY_MAX_FRAMES:
            del self.Matrix_left[:-HISTORY_MAX_FRAMES]

    def on_Mr_r(self, msg):
        super().on_Mr_r(msg)
        if len(self.Matrix_right) > HISTORY_MAX_FRAMES:
            del self.Matrix_right[:-HISTORY_MAX_FRAMES]

    def _advance_pose_state(self, msg):
        if self.initial is None:  ##确定任务规划的起点
            self.initial = msg
            self.current = msg
            self.cmd.position.x = self.initial.position.x
            self.cmd.position.y = self.initial.position.y
            self.cmd.position.z = self.initial.position.z
            self.cmd.orientation = self.initial.orientation
            self.get_logger().info('Initial pose received.')
        else:
            self.current = msg
            # 如果已有初始与目标 且 未启动轨迹
            if self.start_time is None:
                if any(v is None for v in (self.Fr_r, self.Fr_l, self.Mr_r, self.Mr_l)):
                    if self.i % 100 == 0:
                        self.get_logger().info('Waiting for tac3d information.')
                else:
                    if -10.5 < self.Fr_r[0, 2] < -8 and -10.5 < self.Fr_l[0, 2] < -8 and self.force_inside_flag == False:
                        # self.force_inside_flag = True
                        self.start_time = self.get_clock().now().to_msg().sec + \
                                          self.get_clock().now().to_msg().nanosec * 1e-9
                        self.get_logger().info('Starting minimum jerk trajectory.')
                    else:
                        if self.i % 100 == 0:
                            self.get_logger().info(f'Fr_r= {self.Fr_r}, Fr_l= {self.Fr_l}')
            # 如果轨迹已经启动
            if self.start_time is not None:
                if -15 < self.Fr_r[0, 2] < -5 and -15 < self.Fr_l[0, 2] < -5:
                    self.force_inside_flag = True
                else:
                    self.force_inside_flag = False
                    if self.i % 100 == 0:
                        self.get_logger().info('The force is out of range!.')
                        self.get_logger().info(f'Fr_r= {self.Fr_r}, Fr_l= {self.Fr_l}')

                if self.force_inside_flag:
                    if self.m < 20:
                        f_x, f_y, f_z, r_x, r_y, r_z = gripper_force_direct(
                            self.Fr_l, self.Fr_r, self.Mr_l, self.Mr_r
                        )
                        self.F_x_1 = np.append(self.F_x_1, f_x)
                        self.F_y_1 = np.append(self.F_y_1, f_y)
                        self.F_z_1 = np.append(self.F_z_1, f_z)
                        self.m += 1
                    elif self.m == 20:
                        self.f_x_mean = np.mean(self.F_x_1)
                        self.f_y_mean = np.mean(self.F_y_1)
                        self.f_z_mean = np.mean(self.F_z_1)
                        self.get_logger().info(
                            f'The mean initial force is f_x={self.f_x_mean}, f_y={self.f_y_mean}, f_z={self.f_z_mean}'
                        )
                        self.m += 1
                    else:
                        self.publish_at_time()

        self.i += 1

    def control_timer_callback(self):
        started_at = time.perf_counter()
        if self.last_control_started_at is not None:
            period = started_at - self.last_control_started_at
            self.control_period_max = max(self.control_period_max, period)
            if period > CONTROL_PERIOD_SECONDS * 1.5:
                self.control_deadline_misses += 1
            if period > CONTROL_PERIOD_SECONDS:
                self.control_period_overruns += 1
        self.last_control_started_at = started_at
        self.control_samples += 1

        with self.pose_state_lock:
            pose = copy.deepcopy(self.latest_pose)
        if pose is None:
            return

        previous_sample_count = len(self.Time)
        previous_contact_active = self.contact_active
        self._advance_pose_state(pose)

        if not previous_contact_active and self.contact_active:
            self._begin_contact_session()
        if len(self.Time) > previous_sample_count:
            self._record_latest_sample()
            self._queue_latest_estimation_sample()
            self._trim_histories()
        if self.contact_active is False and previous_contact_active is True:
            self._end_contact_session()
        self._poll_estimation_results()

        execution_seconds = time.perf_counter() - started_at
        self.control_execution_max = max(self.control_execution_max, execution_seconds)
        self.control_execution_overruns += int(execution_seconds > CONTROL_PERIOD_SECONDS)

    def _begin_contact_session(self):
        self.contact_session_id += 1
        self.contact_session_sample_count = 0
        self.estimation_processed_frames = 0
        self.estimation_limit_reported = False
        with self.contact_line_lock:
            self.contact_line_rebuild_result = None
        self._drain_estimation_queue()
        _put_latest(self.estimation_queue, {
            "type": "reset",
            "session_id": self.contact_session_id,
        })

    def _end_contact_session(self):
        self._drain_estimation_queue()
        _put_latest(self.estimation_queue, {
            "type": "end",
            "session_id": self.contact_session_id,
        })
        self.contact_active = False
        self.contact_session_sample_count = 0

    def _queue_latest_estimation_sample(self):
        if not self.N_list or self.N_list[-1] != 2 or not self.contact_active or not self.Pose or not self.R_x:
            return
        self.contact_session_sample_count += 1
        if (
                self.contact_session_sample_count != 1
                and self.contact_session_sample_count % self.contact_line_frame_step != 0
        ):
            return
        sample = {
            "type": "sample",
            "session_id": self.contact_session_id,
            "sample_time": float(self.Time[-1]),
            "queued_at": time.monotonic(),
            "top_n": self.contact_line_top_n,
            "min_frames": self.contact_line_min_frames,
            "position": np.array(self.Pose[-1], copy=True),
            "quat": np.array(self.Quat[-1], copy=True),
            "position_left": np.array(self.Position_left[-1], copy=True),
            "position_right": np.array(self.Position_right[-1], copy=True),
            "displacement_left": np.array(self.Displacement_left[-1], copy=True),
            "selection_displacement_left": np.array(
                self.Displacement_left[-11]
                if self.contact_session_sample_count == 1 and len(self.Displacement_left) >= 11
                else self.Displacement_left[-1],
                copy=True,
            ),
            "displacement_right": np.array(self.Displacement_right[-1], copy=True),
            "force": np.array([self.F_x[-1], self.F_y[-1], self.F_z[-1]], dtype=float),
            "moment": np.array([self.R_x[-1], self.R_y[-1], self.R_z[-1]], dtype=float),
        }
        if not _put_latest(self.estimation_queue, sample):
            self.estimation_dropped_frames += 1

    def _poll_estimation_results(self):
        while True:
            try:
                result = self.estimation_result_queue.get_nowait()
            except queue.Empty:
                break
            if int(result.get("session_id", -1)) != self.contact_session_id:
                continue
            if result["type"] == "error":
                self.get_logger().error(
                    f'Contact line estimation failed: {result["message"]}'
                )
                continue
            if result["type"] == "limit":
                if not self.estimation_limit_reported:
                    self.get_logger().warning(
                        f'Contact line estimation reached {ESTIMATION_FRAME_MAX_COUNT} frames.'
                    )
                    self.estimation_limit_reported = True
                continue

            self.estimation_processed_frames = int(result["processed_frames"])
            self.estimation_compute_seconds = float(result["compute_seconds"])
            self.estimation_result_age = max(
                0.0, time.monotonic() - float(result["queued_at"])
            )
            point = np.array(result["representative_point"], dtype=float, copy=True)
            with self.contact_line_lock:
                self.contact_line_rebuild_result = SimpleNamespace(
                    representative_point=point,
                    representative_direction=np.array(
                        result["representative_direction"], dtype=float, copy=True
                    ),
                )
            self.rebuild_contact_point_history.append((float(result["sample_time"]), *point))
            self.get_logger().info(
                f'rebuild_contact_point(mm)= {result["representative_point"]}, '
                f'rebuild_contact_line= {result["representative_direction"]}, '
                f'estimation_frames={self.estimation_processed_frames}',
                throttle_duration_sec=1.0,
            )

    def _record_latest_sample(self):
        self.force_torque_plot_history["Time"].append(self.Time[-1])
        self.force_torque_plot_history["Pose"].append(np.array(self.Pose[-1], copy=True))
        for name in ("F_x", "F_y", "F_z", "R_x", "R_y", "R_z"):
            self.force_torque_plot_history[name].append(getattr(self, name)[-1])
        self.stream_records.append({
            "Time": self.Time[-1],
            "Pose": self.Pose[-1],
            "Quat": self.Quat[-1],
            "F_x": self.F_x[-1],
            "F_y": self.F_y[-1],
            "F_z": self.F_z[-1],
            "R_x": self.R_x[-1],
            "R_y": self.R_y[-1],
            "R_z": self.R_z[-1],
            "Fordis_left": self.Force_dis_left[-1],
            "Fordis_right": self.Force_dis_right[-1],
            "Position_left": self.Position_left[-1],
            "Position_right": self.Position_right[-1],
            "Displacement_left": self.Displacement_left[-1],
            "Displacement_right": self.Displacement_right[-1],
            "Matrix_left": self.Mr_l,
            "Matrix_right": self.Mr_r,
            "N": self.N_list[-1],
        })
        if len(self.stream_records) > HISTORY_MAX_FRAMES:
            self._flush_stream_records()

    def _flush_stream_records(self, *, final=False):
        """Save buffered samples and new estimates, leaving one sample for shutdown."""
        if not self.stream_records:
            return
        record_count = len(self.stream_records) if final else HISTORY_MAX_FRAMES
        records = self.stream_records[:record_count]
        del self.stream_records[:record_count]
        data = {
            name: [record[name] for record in records]
            for name in records[0]
        }
        contact_history = np.asarray(
            self.rebuild_contact_point_history[self.stream_contact_point_index:], dtype=float
        ).reshape(-1, 4)
        path = f'Force_data_stream_{self.stream_chunk_index:06d}.npz'
        self.stream_chunk_index += 1
        if self.async_writer.submit(
                path, wait_for_space=final, **data,
                rebuild_contact_point=contact_history[:, 1:],
                rebuild_contact_point_time=contact_history[:, 0]):
            self.stream_contact_point_index += len(contact_history)

    def _trim_histories(self):
        aligned_histories = (
            self.Force_left,
            self.Force_right,
            self.Force_dis_left,
            self.Force_dis_right,
            self.Position_left,
            self.Position_right,
            self.Displacement_left,
            self.Displacement_right,
            self.F_x,
            self.F_y,
            self.F_z,
            self.R_x,
            self.R_y,
            self.R_z,
            self.Pose,
            self.Time,
            self.Quat,
            self.N_list,
        )
        for history in aligned_histories:
            if len(history) > HISTORY_MAX_FRAMES:
                del history[:-HISTORY_MAX_FRAMES]
        if len(self.Slip_score) > HISTORY_MAX_FRAMES:
            del self.Slip_score[:-HISTORY_MAX_FRAMES]

    def _drain_estimation_queue(self):
        while True:
            try:
                self.estimation_queue.get_nowait()
                self.estimation_dropped_frames += 1
            except queue.Empty:
                return

    def report_realtime_status(self):
        self._poll_estimation_results()
        try:
            queue_size = self.estimation_queue.qsize()
        except (NotImplementedError, AttributeError):
            queue_size = -1
        age_text = (
            'none' if not math.isfinite(self.estimation_result_age)
            else f'{self.estimation_result_age * 1000.0:.1f}ms'
        )
        self.get_logger().info(
            f'control_max_period={self.control_period_max * 1000.0:.2f}ms, '
            f'deadline_misses={self.control_deadline_misses}, '
            f'control_period_over_10ms={self.control_period_overruns}, '
            f'control_execution_max={self.control_execution_max * 1000.0:.2f}ms, '
            f'control_execution_over_10ms={self.control_execution_overruns}, '
            f'estimation_queue={queue_size}/{ESTIMATION_QUEUE_MAX_SIZE}, '
            f'estimation_dropped={self.estimation_dropped_frames}, '
            f'estimation_frames={self.estimation_processed_frames}/{ESTIMATION_FRAME_MAX_COUNT}, '
            f'estimation_step={self.estimation_compute_seconds * 1000.0:.1f}ms, '
            f'estimation_age={age_text}'
        )
        self.control_period_max = 0.0
        self.control_deadline_misses = 0
        self.control_execution_max = 0.0
        self.control_execution_overruns = 0
        self.control_period_overruns = 0

    def request_final_save(self):
        self._flush_stream_records(final=True)
        self._save_force_torque_plot()
        contact_history = np.asarray(self.rebuild_contact_point_history, dtype=float).reshape(-1, 4)
        contact_points = contact_history[:, 1:]
        self.async_writer.submit(
            'Force_data_decoupled_final.npz',
            wait_for_space=True,
            Fordis_left=self.Force_dis_left,
            Fordis_right=self.Force_dis_right,
            Matrix_left=self.Matrix_left,
            Matrix_right=self.Matrix_right,
            Position_left=self.Position_left,
            Position_right=self.Position_right,
            Displacement_left=self.Displacement_left,
            Displacement_right=self.Displacement_right,
            F_x=self.F_x,
            F_y=self.F_y,
            F_z=self.F_z,
            R_x=self.R_x,
            R_y=self.R_y,
            R_z=self.R_z,
            Pose=self.Pose,
            Time=self.Time,
            Quat=self.Quat,
            slip_score=self.Slip_score,
            N=self.N_list,
            rebuild_contact_point=contact_points,
            rebuild_contact_point_time=contact_history[:, 0],
        )
        try:
            np.save('rebuild_contact_point.npy', contact_points)
        except OSError as exc:
            self.get_logger().error(f'Failed to save rebuild_contact_point.npy: {exc}')

    def _save_force_torque_plot(self):
        """Save complete force/moment and end-effector position time histories."""
        history = self.force_torque_plot_history
        sample_count = min(len(history[name]) for name in history)
        if sample_count == 0:
            return
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            time_data = np.asarray(history["Time"][:sample_count], dtype=float)
            if (not np.all(np.isfinite(time_data)) or
                    np.any(np.diff(time_data) < 0.0)):
                time_data = np.arange(sample_count, dtype=float) / self.freq
            else:
                time_data -= time_data[0]
            figure, (force_axis, moment_axis) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
            force_axis.plot(time_data, history["F_x"][:sample_count], label='F_x')
            force_axis.plot(time_data, history["F_y"][:sample_count], label='F_y')
            force_axis.plot(time_data, history["F_z"][:sample_count], label='F_z')
            force_axis.set_ylabel('Force')
            force_axis.set_title('End-effector force and moment history')
            force_axis.grid(True, alpha=0.3)
            force_axis.legend()
            moment_axis.plot(time_data, history["R_x"][:sample_count], label='R_x')
            moment_axis.plot(time_data, history["R_y"][:sample_count], label='R_y')
            moment_axis.plot(time_data, history["R_z"][:sample_count], label='R_z')
            moment_axis.set_xlabel('Time (s)')
            moment_axis.set_ylabel('Moment')
            moment_axis.grid(True, alpha=0.3)
            moment_axis.legend()
            figure.tight_layout()
            figure.savefig('Force_torque_time_series.png', dpi=150)
            plt.close(figure)
            self.get_logger().info('Saved force/moment time-series plot: Force_torque_time_series.png')

            position_data = np.asarray(history["Pose"][:sample_count], dtype=float) * 1000.0
            figure, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
            for coordinate, (axis, label) in enumerate(zip(axes, ('X', 'Y', 'Z'))):
                axis.plot(time_data, position_data[:, coordinate], label=label)
                axis.set_ylabel(f'{label} (mm)')
                axis.grid(True, alpha=0.3)
                axis.legend()
            axes[0].set_title('End-effector position history')
            axes[-1].set_xlabel('Time (s)')
            figure.tight_layout()
            figure.savefig('End_effector_position_time_series.png', dpi=150)
            plt.close(figure)
            self.get_logger().info(
                'Saved end-effector position time-series plot: End_effector_position_time_series.png')
        except Exception as exc:
            self.get_logger().error(f'Failed to save force/moment or position time-series plot: {exc}')

    def _save_rebuild_contact_point_plot(self):
        if not self.rebuild_contact_point_history:
            return

        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            history = np.asarray(self.rebuild_contact_point_history, dtype=float)
            time_data = history[:, 0] - history[0, 0]
            figure, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
            try:
                for coordinate, (axis, label) in enumerate(zip(axes, ('X', 'Y', 'Z')), start=1):
                    axis.plot(time_data, history[:, coordinate], label=label, marker='.', markersize=3)
                    axis.set_ylabel(f'{label} (mm)')
                    axis.grid(True, alpha=0.3)
                    axis.legend()
                axes[0].set_title('Reconstructed contact point history')
                axes[-1].set_xlabel('Time (s)')
                figure.tight_layout()
                figure.savefig('Rebuild_contact_point_time_series.png', dpi=150)
            finally:
                plt.close(figure)
            self.get_logger().info(
                'Saved contact point time-series plot: Rebuild_contact_point_time_series.png')
        except Exception as exc:
            self.get_logger().error(f'Failed to save contact point time-series plot: {exc}')

    def shutdown_workers(self):
        _put_latest(self.estimation_queue, {"type": "stop"})
        self.estimation_process.join(timeout=5.0)
        if self.estimation_process.is_alive():
            self.estimation_process.terminate()
            self.estimation_process.join(timeout=1.0)
        try:
            self._poll_estimation_results()
            self.request_final_save()
        finally:
            self.async_writer.close()


def main(args=None):
    rclpy.init(args=args)
    node = DecoupledMinimumJerkPosePlanner()

    # 设置拉杆：假定先设置 total_time，可通过 launch 参数或 Node 参数改动
    # node.total_time = 8.0  # 例如 5 秒完成轨迹
    node.target = Pose()
    node.target.position.x = 0.0
    node.target.position.y = 0.0
    node.target.position.z = 0.0

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_workers()
        node._save_rebuild_contact_point_plot()
        executor.remove_node(node)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
