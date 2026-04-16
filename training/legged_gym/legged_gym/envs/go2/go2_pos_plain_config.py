# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause
#
# GO2 body (unchanged) + POS plain task (plane, no ray2d), rewards unchanged

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfgPPO, LeggedRobotCfgPPOLagrangian
from legged_gym.envs.base.legged_robot_pos_config import LeggedRobotPosCfg
import numpy as np


class Go2PosPlainCfg(LeggedRobotPosCfg):

    class env(LeggedRobotPosCfg.env):
        # plain: no ray2d => 50 dims (same idea as go1_pos_plain_config)
        num_observations = 50
        num_envs = 1280
        episode_length_s = 9

    # === go2 默认机器人设置：保持不动（来自你现有 go2_pos_config）===
    class init_state(LeggedRobotPosCfg.init_state):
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
        curriculum = False
        max_curriculum = 1.0
        num_commands = 3

        class ranges:
            use_polar = False
            pos_1 = [4.5, 6.5]#[1.5, 7.5]
            pos_2 = [-2.0, 2.0]#[-2.0, 2.0]
            heading = [-0.3, 0.3]#[-0.1, 0.1]

    class control(LeggedRobotPosCfg.control):
        control_type = 'P'
        stiffness = {'joint': 30.0}#20#30
        damping = {'joint': 0.65}#0.5#0.65
        action_scale = 0.25
        decimation = 4

    class asset(LeggedRobotPosCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1

        # plain: 关掉动态物体（任务层，不是机器人默认）
        load_dynamic_object = False
        object_files = {}
        object_num = 0
        test_mode = False
        test_obj_pos = []

    # === plain 的核心：plane + flat ===
    class terrain(LeggedRobotPosCfg.terrain):
        mesh_type = "plane"
        terrain_types = ['flat']
        terrain_proportions = [1.0]
        measure_heights = False
        curriculum = False

    class domain_rand:
        # 保持你现有 go2_pos_config 的 domain rand（不属于 reward/机器人默认，按你 rough 配置沿用）
        randomize_friction = True
        friction_range = [-0.2, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1.5, 1.5]
        randomize_dof_bias = True
        max_dof_bias = 0.08

        randomize_timer_minus = 2.0
        timer_minus_curriculum = False
        timer_minus_stage_values = [2.0, 4.0, 6.0]#[2.0, 4.0, 6.0]
        timer_minus_stage_iters = [1500, 3000]#[2000, 4000]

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

        erfi = False
        erfi_torq_lim = 7.0 / 9

    class sensors:
        # plain: 关掉 ray2d（对应 obs 从 61 -> 50）
        class ray2d:
            enable = False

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
        # ✅ 奖励参数：（原样沿用你当前 go2_pos_config 的 rewards）
        class scales:
            # termination = -200. 
            # reach_pos_target_soft = 60.0
            # reach_pos_target_tight = 60.0
            # reach_heading_target = 30.0
            # reach_pos_target_times_heading = 0.0
            # velo_dir = 0.0#要修改的核心（10）
            # torques = -0.0005
            # dof_pos_limits = -20.0 #unitree-5
            # dof_vel = -0.0005
            # torque_limits = -20.0
            # dof_vel_limits = -20.0
            # lin_vel_z = -2.0#-2.0
            # ang_vel_xy = -0.05#-0.05
            # dof_acc = -2.0e-7
            # collision = -100.
            # feet_collision = -100.
            # action_rate = -0.01
            # stand_still_pos = -10.0
            # orientation = -20.0
            # fly = -20.0
            # nomove = -200.0
            # bias = 5 #探索奖励（10）
            # toe_drag = -1.0
            
            termination = -100. 
            reach_pos_target_soft = 60.0
            reach_pos_target_tight = 60.0
            reach_heading_target = 30.0
            reach_pos_target_times_heading = 0.0
            velo_dir = 10.0#要修改的核心（10）
            torques = -0.0005
            dof_pos_limits = -20.0 #unitree-5
            dof_vel = -0.0005
            torque_limits = -20.0
            dof_vel_limits = -20.0
            lin_vel_z = -2.0#-2.0
            ang_vel_xy = -0.05#-0.05
            dof_acc = -2.0e-7
            collision = -100.
            feet_collision = -100.
            action_rate = -0.01
            stand_still_pos = -10.0
            orientation = -20.0
            fly = -20.0
            nomove = -20.0
            bias = 5 #探索奖励（10）

            # #unitree 对比项
            # base_height = -10.0
            # hip_pos = -0.1#（-1.0）
            # contact_no_vel = -0.02#(-0.2)
            # feet_swing_height = -2.0#(-20.0)

        soft_dof_pos_limit = 0.95
        base_height_target = 0.36#可能会导致趴着，适当提高（0.35）
        only_positive_rewards = False
        position_target_sigma_soft = 2.0
        position_target_sigma_tight = 0.5
        heading_target_sigma = 1.0
        rew_duration = 2.0
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.85
        max_contact_force = 100.


class Go2PosPlainCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.003

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'go2_pos_plain'


class Go2PosPlainCfgPPOLagrangian(LeggedRobotCfgPPOLagrangian):
    class algorithm(LeggedRobotCfgPPOLagrangian.algorithm):
        entropy_coef = 0.003

    class runner(LeggedRobotCfgPPOLagrangian.runner):
        run_name = ''
        experiment_name = 'go2_pos_plain_lag'
