# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import time
import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry
from isaacgym.torch_utils import quat_apply

import numpy as np
import torch
import time
import matplotlib.pyplot as plt


EXPORT_POLICY = True
RECORD_FRAMES = False
MOVE_CAMERA = False

def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # overwrite some parameters for testing

    
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    env_cfg.terrain.num_rows = 2
    env_cfg.terrain.num_cols = 2
    env_cfg.terrain.curriculum = False

    env_cfg.env.episode_length_s = 6.0 #固定episode时间

    #关闭课程
    if hasattr(env_cfg.domain_rand, "timer_minus_curriculum"):
        env_cfg.domain_rand.timer_minus_curriculum = False
        
    env_cfg.domain_rand.randomize_timer_minus = 0.0


    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = True
    env_cfg.domain_rand.max_push_vel_xy = 0.0
    env_cfg.domain_rand.randomize_dof_bias = False
    env_cfg.domain_rand.erfi = False
    env_cfg.domain_rand.randomize_base_mass = True
    env_cfg.domain_rand.added_mass_range = [0, 0]
    env_cfg.domain_rand.randomize_timer_minus = 0.0


    # 1) 关动态障碍物
    env_cfg.asset.load_dynamic_object = False
    env_cfg.asset.object_num = 0
    env_cfg.asset.object_files = {}

    # 2) 强制纯平地
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.terrain_types = ['flat']
    env_cfg.terrain.terrain_proportions = [1.0]
    env_cfg.terrain.measure_heights = False

    #3)关闭视觉
    env_cfg.sensors.ray2d.enable = False

    # ===== speed logging =====
    t_log = []
    speed_xy_log = []
    forward_speed_log = []
    # =========================


    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.debug_viz = True
    obs = env.get_observations()

    if hasattr(env, "terrain_levels"):
        env.terrain_levels[:] = 9
    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    exported_policy_name = str(task_registry.loaded_policy_path.split('/')[-2]) + str(task_registry.loaded_policy_path.split('/')[-1])
    print('Loaded policy from: ', task_registry.loaded_policy_path)
    # export policy as a jit module (used to run it from C++)
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path, exported_policy_name)
        print('Exported policy as jit script to: ', os.path.join(path, exported_policy_name))

    camera_position = np.array(env_cfg.viewer.pos, dtype=np.float64)
    camera_vel = np.array([1., 1., 0.])
    camera_direction = np.array(env_cfg.viewer.lookat) - np.array(env_cfg.viewer.pos)
    img_idx = 0

    need_set_target = True#（保证目标点episode更新）

    print(int(env.max_episode_length))

    for i in range(1 * int(env.max_episode_length)): #原本（20）个周期

       # === 只在 reset 后设置一次目标 ===
        if need_set_target:
            with torch.no_grad():
                base_pos = env.root_states[:, 0:3]
                forward = quat_apply(env.base_quat, env.forward_vec)

                  # 左 45°：forward 旋转 +45°
                theta = torch.tensor(torch.pi / 4, device=env.device)
                cos_t = torch.cos(theta)
                sin_t = torch.sin(theta)

                left_theta = torch.zeros_like(forward)
                left_theta[:, 0] = cos_t * forward[:, 0] - sin_t * forward[:, 1]
                left_theta[:, 1] = sin_t * forward[:, 0] + cos_t * forward[:, 1]
                # z 不动

                env.position_targets[:] = base_pos + 8.0 * left_theta
                env.position_targets[:, 2] = base_pos[:, 2]

                # 目标朝向也指向左 45°
                env.heading_targets[:] = (
                    torch.atan2(forward[:, 1], forward[:, 0]) + theta
                )
            need_set_target = False
        ######

        time.sleep(0.05)
        actions = policy(obs.detach())
        obs, _, rews, dones, infos = env.step(actions.detach())

        # ===== compute speed =====
        lin_vel = env.root_states[:, 7:10]          # world frame linear vel
        speed_xy = torch.norm(lin_vel[:, :2], dim=1)  # xy 平面速度大小

        # 机体前向速度（更有意义）
        forward = quat_apply(env.base_quat, env.forward_vec)  # world forward vec
        forward_xy = forward.clone()
        forward_xy[:, 2] = 0.0
        forward_xy = forward_xy / torch.norm(forward_xy, dim=1, keepdim=True).clamp(min=1e-6)
        forward_speed = torch.sum(lin_vel * forward_xy, dim=1)

        # 低频打印，别每步都 print，不然你会被 IO 拖死
        if i % 10 == 0:
            print(f"[{i:05d}] speed_xy={speed_xy[0].item():.3f}  forward_speed={forward_speed[0].item():.3f}")

        # 记录（用仿真时间更靠谱）
        t_log.append(i * env.dt)
        speed_xy_log.append(speed_xy[0].item())
        forward_speed_log.append(forward_speed[0].item())


        # =========================


        # 如果 episode 结束，下一个 episode 重新设目标
        if dones.any():
            need_set_target = True
            print(i)
        #####

        if RECORD_FRAMES:
            if i % 2:
                filename = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'frames', f"{img_idx}.png")
                env.gym.write_viewer_image_to_file(env.viewer, filename)
                img_idx += 1 
        if MOVE_CAMERA:
            camera_position += camera_vel * env.dt
            env.set_camera(camera_position, camera_position + camera_direction)

    # ===== plot curve =====
    plt.figure()
    plt.plot(t_log, speed_xy_log, label="speed_xy (m/s)")
    plt.plot(t_log, forward_speed_log, label="forward_speed (m/s)")

    plt.xlabel("time (s)")
    plt.ylabel("speed (m/s)")
    plt.title("Robot speed over time")
    plt.legend()
    plt.grid(True)

    save_path = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", train_cfg.runner.experiment_name, "exported", "speed_curve.png")
    plt.savefig(save_path, dpi=200)
    print("Saved speed curve to:", save_path)

    plt.show()
    # ======================



if __name__ == '__main__':
    args = get_args()
    play(args)
