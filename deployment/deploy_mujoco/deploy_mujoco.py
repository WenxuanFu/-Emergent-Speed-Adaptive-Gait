import time
import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml
from legged_gym import LEGGED_GYM_ROOT_DIR


def get_gravity_orientation(quat):
    qw, qx, qy, qz = quat
    return np.array([
        2 * (-qz * qx + qw * qy),
        -2 * (qz * qy + qw * qx),
        1 - 2 * (qw * qw + qz * qz)
    ])


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q) * kp + (target_dq - dq) * kd

def quat_to_yaw(q):
    w, x, y, z = q
    return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

def reset_env(model, data, default_q, episode_length):
    # ===== 1. base state =====
    data.qpos[:3] = np.array([0.0, 0.0, 0.34])   # 高度很关键
    data.qpos[3:7] = np.array([1, 0, 0, 0])     # quaternion

    # ===== 2. joints =====
    data.qpos[7:] = default_q.copy()

    # ===== 3. velocities =====
    data.qvel[:] = 0.0
    target_q = default_q.copy()

    # ===== 4. 清控制输入 =====
    data.ctrl[:] = 0.0

    # ===== 5. 让物理稳定一下（关键）=====
    mujoco.mj_forward(model, data)

    # ===== 6. reset 变量 =====
    time_left = episode_length
    action = np.zeros_like(default_q)
    last_contact = np.zeros(4, dtype=bool)

    q_init = data.qpos[7:].copy()

    return time_left, action, last_contact, default_q.copy(),q_init

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str)
    args = parser.parse_args()

    # ===== load config =====
    with open(f"{LEGGED_GYM_ROOT_DIR}/../../deployment/deploy_mujoco/configs/{args.config_file}") as f:
        cfg = yaml.safe_load(f)

    policy_path = cfg["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    xml_path = cfg["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

    # sim
    dt = cfg["simulation_dt"]
    decimation = cfg["control_decimation"]

    # control
    kp = np.array(cfg["kps"], dtype=np.float32)
    kd = np.array(cfg["kds"], dtype=np.float32)
    default_q = np.array(cfg["default_angles"], dtype=np.float32)
    action_scale = cfg["action_scale"]

    # obs scale（ABS对齐）
    ang_vel_scale = cfg["ang_vel_scale"]
    dof_pos_scale = cfg["dof_pos_scale"]
    dof_vel_scale = cfg["dof_vel_scale"]
    cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)

    num_obs = cfg["num_obs"]
    num_actions = cfg["num_actions"]

    # ===== mujoco =====
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    model.opt.timestep = dt

    # ===== policy =====
    policy = torch.jit.load(policy_path)

    # ===== buffers =====
    obs = np.zeros(num_obs, dtype=np.float32)
    action = np.zeros(num_actions, dtype=np.float32)
    target_q = default_q.copy()

    # ABS task command
    target_pos = np.array([5.0, 0.0, 0.0])  # 举例
    cmd = np.array(cfg["cmd_init"], dtype=np.float32)

    counter = 0

    episode_length = 9.0
    time_left = episode_length

    last_contact = np.zeros(4, dtype=bool)

    foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]  # 按你的xml改名字
    feet_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in foot_names]

    time_left, action, last_contact, target_q ,q_init= reset_env(model, data, default_q, episode_length)

    sim_time = 0
    dt = 0.01

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():

            # ===== PD control =====
            tau = pd_control(
                target_q,
                data.qpos[7:],
                kp,
                np.zeros_like(kd),
                data.qvel[6:],
                kd
            )
            tau = np.clip(tau, -10, 10)
            data.ctrl[:] = tau

            mujoco.mj_step(model, data)

            counter += 1
            if counter % decimation == 0:

                # ===== state =====
                q = data.qpos[7:]
                dq = data.qvel[6:]
                quat = data.qpos[3:7]
                omega = data.qvel[3:6]

                # ===== contact（你之前完全没有）=====
                # 简化版：根据 foot z force
                contact_now = np.array([
                    np.linalg.norm(data.cfrc_ext[i, :3]) > 10.0
                    for i in feet_ids
                ], dtype=bool)
                
                contact_filt = np.logical_or(contact_now, last_contact)
                last_contact = contact_now.copy()

                contact = contact_filt.astype(np.float32) * 2 - 1.0

                # ===== normalization =====
                q = (q - default_q) * dof_pos_scale   # 暂时不加 bias（后面说）
                dq = dq * dof_vel_scale
                omega = omega * ang_vel_scale
                g = get_gravity_orientation(quat)

                # ===== timer（ABS特有）=====
                time_left = max(0.0, time_left - dt)

                timer = np.array([9 / episode_length], dtype=np.float32)
                # ===== cmd=====
               

                robot_pos = data.qpos[:3]
                quat = data.qpos[3:7]

                pos_diff = target_pos[:2] - robot_pos[:2]

                yaw = quat_to_yaw(quat)

                R = np.array([
                    [ np.cos(yaw), np.sin(yaw)],
                    [-np.sin(yaw), np.cos(yaw)]
                ])

                cmd_xy = R @ pos_diff

                cmd = np.array([
                    cmd_xy[0],
                    cmd_xy[1],
                    0.0
                ], dtype=np.float32)

                # ===== obs拼接（严格对齐 ABS）=====
                idx = 0
                obs[idx:idx+4] = contact; idx += 4
                obs[idx:idx+3] = omega; idx += 3
                obs[idx:idx+3] = g; idx += 3
                obs[idx:idx+3] = cmd * cmd_scale; idx += 3
                obs[idx:idx+1] = timer; idx += 1

                obs[idx:idx+num_actions] = q; idx += num_actions
                obs[idx:idx+num_actions] = dq; idx += num_actions
                obs[idx:idx+num_actions] = action
              

                if time_left <= 0:#or data.qpos[2] < 0.15
                    time_left, action, last_contact, target_q = reset_env(model, data, default_q, episode_length)
                    continue

                # ===== debug（你以后会感谢我）=====
                if counter % 200 == 0:
                    print("obs sample:", obs[:10])

                # ===== policy =====
                obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                action = policy(obs_tensor).detach().cpu().numpy().squeeze()

                if sim_time < 2:
                    target_q = q_init
                    sim_time += dt
                else:
                    target_q = default_q + action * action_scale


            viewer.sync()
