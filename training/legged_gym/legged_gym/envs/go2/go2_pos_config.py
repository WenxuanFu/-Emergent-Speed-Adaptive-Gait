# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause
#
# GO2 body + ABS Go1Pos reward/curriculum (reward scales identical to go1_pos_config)

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfgPPO, LeggedRobotCfgPPOLagrangian
from legged_gym.envs.base.legged_robot_pos_config import LeggedRobotPosCfg
import numpy as np


class Go2PosRoughCfg(LeggedRobotPosCfg):
    """
    Notes:
    - Robot physical definition (URDF/default joints/PD) comes from your go2_config.py :contentReference[oaicite:2]{index=2}
    - Task/reward/curriculum mirrors go1_pos_config.py, especially rewards.scales (IDENTICAL) 
    """

    class env(LeggedRobotPosCfg.env):
        # go1 是 61，这里先保持一致（Go2 也是 12 dof 时通常维度不变）
        # 如果你后来 obs 拼接改了（比如多了传感器/priv obs），这里再跟着改
        num_observations = 61  # same as go1_pos_config
        num_envs = 1280
        episode_length_s = 9  # randomized in [T-minus, T] via domain_rand.randomize_timer_minus

    class init_state(LeggedRobotPosCfg.init_state):
        # from go2_config.py :contentReference[oaicite:4]{index=4}
        pos = [0.0, 0.0, 0.42]
        default_joint_angles = {
            'FL_hip_joint': 0.1,
            'RL_hip_joint': 0.1,
            'FR_hip_joint': -0.1,
            'RR_hip_joint': -0.1,

            'FL_thigh_joint': 0.8,
            'RL_thigh_joint': 1.0,
            'FR_thigh_joint': 0.8,
            'RR_thigh_joint': 1.0,

            'FL_calf_joint': -1.5,
            'RL_calf_joint': -1.5,
            'FR_calf_joint': -1.5,
            'RR_calf_joint': -1.5,
        }

    class commands:
        # identical to go1_pos_config :contentReference[oaicite:5]{index=5}
        curriculum = False
        max_curriculum = 1.0
        num_commands = 3

        class ranges:
            use_polar = False
            pos_1 = [1.5, 7.5]     # [m]
            pos_2 = [-2.0, 2.0]    # [m] (or rad if polar)
            heading = [-0.3, 0.3]  # residual heading plus theta

    class control(LeggedRobotPosCfg.control):
        # from go2_config.py :contentReference[oaicite:6]{index=6}
        control_type = 'P'
        stiffness = {'joint': 20.0}
        damping = {'joint': 0.5}
        action_scale = 0.25
        decimation = 4

    class asset(LeggedRobotPosCfg.asset):
        # from go2_config.py :contentReference[oaicite:7]{index=7}
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1  # keep same as go2_config

        # copy from go1_pos_config (dynamic objects setup) :contentReference[oaicite:8]{index=8}
        load_dynamic_object = True
        object_files = {
            '{LEGGED_GYM_ROOT_DIR}/resources/objects/cylindar.urdf': 0.4,
        }
        object_num = 8
        test_mode = False
        test_obj_pos = []

    class terrain(LeggedRobotPosCfg.terrain):
        # identical to go1_pos_config :contentReference[oaicite:9]{index=9}
        terrain_types = ['flat', 'rough', 'low_obst']
        terrain_proportions = [0.5, 0.5, 0.5]
        measure_heights = False

    class domain_rand:
        # identical to go1_pos_config :contentReference[oaicite:10]{index=10}
        randomize_friction = True
        friction_range = [-0.2, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1.5, 1.5]
        randomize_dof_bias = True
        max_dof_bias = 0.08

        randomize_timer_minus = 2.0
        timer_minus_curriculum = True
        timer_minus_stage_values = [2.0, 4.0, 6.0]
        timer_minus_stage_iters = [2000, 4000]

        push_robots = True
        push_interval_s = 2.5
        max_push_vel_xy = 0.0

        randomize_yaw = True
        init_yaw_range = [-3.14, 3.14]
        randomize_roll = False
        randomize_pitch = False

        randomize_xy = True
        init_x_range = [-0.5, 0.5]
        init_y_range = [-0.5, 0.5]

        randomize_velo = True
        init_vlinx_range = [-0.5, 0.5]
        init_vliny_range = [-0.5, 0.5]
        init_vlinz_range = [-0.5, 0.5]
        init_vang_range = [-0.5, 0.5]

        randomize_init_dof = True
        init_dof_factor = [0.5, 1.5]
        stand_bias3 = [0.0, 0.0, 0.0]

        erfi = True
        erfi_torq_lim = 7.0 / 9

    class sensors:
        # identical to go1_pos_config :contentReference[oaicite:11]{index=11}
        class ray2d:
            enable = True
            log2 = True
            min_dist = 0.1
            max_dist = 6.0
            theta_start = -np.pi / 4
            theta_end = np.pi / 4 + 0.0001
            theta_step = np.pi / 20
            x_0 = -0.05
            y_0 = 0.0
            front_rear = False
            illusion = True
            raycolor = (0, 0.5, 0.5)

        class depth_cam:
            enable = False
            resolution = [1280 // 8, 720 // 8]
            x = 0.0
            y = 0
            z = 0.27
            far_plane = 10.0
            hfov = 102.0
            min_ = 0.1
            max_ = 6.0

    class normalization:
        # identical to go1_pos_config :contentReference[oaicite:12]{index=12}
        class obs_scales:
            lin_vel = 1.0
            ang_vel = 1.0
            dof_pos = 1.0
            dof_vel = 0.2
            height_measurements = 2.0
            ray2d = 1.0

        clip_observations = 100.0
        clip_actions = 100.0

    class noise:
        # identical to go1_pos_config :contentReference[oaicite:13]{index=13}
        add_noise = True
        noise_level = 1.0

        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1
            ray2d = 0.2

    class rewards:
        # ===== rewards: IDENTICAL to go1_pos_config.py ===== 
        class scales:
            termination = -200.
            reach_pos_target_soft = 60.0
            reach_pos_target_tight = 60.0
            reach_heading_target = 30.0
            reach_pos_target_times_heading = 0.0
            velo_dir = 0.0
            torques = -0.0005
            dof_pos_limits = -20.0
            dof_vel = -0.0005
            torque_limits = -20.0
            dof_vel_limits = -20.0
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            dof_acc = -2.0e-7
            collision = -100.
            feet_collision = -100.
            action_rate = -0.01
            stand_still_pos = -10.0
            orientation = -20.0
            fly = -20.0
            nomove = -80.0
            bias = 1  # exploration reward

        soft_dof_pos_limit = 0.95
        base_height_target = 0.25
        only_positive_rewards = False
        position_target_sigma_soft = 2.0
        position_target_sigma_tight = 0.5
        heading_target_sigma = 1.0
        rew_duration = 2.0
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.85
        max_contact_force = 100.
        bias_anneal_steps = 2_000_000


class Go2PosRoughCfgNoPenalty(Go2PosRoughCfg):
    # identical idea as go1_pos_config 
    class domain_rand(Go2PosRoughCfg.domain_rand):
        init_x_range = [-0.3, 0.3]
        init_y_range = [-0.3, 0.3]

    class rewards(Go2PosRoughCfg.rewards):
        class scales(Go2PosRoughCfg.rewards.scales):
            collision = 0.0
            feet_collision = 0.0
            termination = 0.0


class Go2PosRoughCfgPPO(LeggedRobotCfgPPO):
    # keep PPO settings aligned with go1_pos_config for apples-to-apples
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.003

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'go2_pos_rough'


class Go2PosRoughCfgPPOLagrangian(LeggedRobotCfgPPOLagrangian):
    class algorithm(LeggedRobotCfgPPOLagrangian.algorithm):
        entropy_coef = 0.003

    class runner(LeggedRobotCfgPPOLagrangian.runner):
        run_name = ''
        experiment_name = 'go2_pos_rough_lag'

