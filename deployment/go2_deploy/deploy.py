import torch
import numpy as np
import socket
import time
import struct

# ===============================
# 1️⃣ RL 模型加载
# ===============================
policy = torch.jit.load("03_26_03-47-05_model_4000.pt")
policy.eval()

# ===============================
# 2️⃣ UDP 配置
# ===============================
udp_ip = "127.0.0.1"   # C++ low-level 控制器
udp_port = 8000
sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

udp_port_in = 8001     # C++ low-level 发送 LowState 数据
sock_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock_in.bind(("0.0.0.0", udp_port_in))
sock_in.setblocking(False)

# ===============================
# 3️⃣ 默认关节 & 控制参数
# ===============================
# 训练顺序: FL, FR, RL, RR
# SDK顺序: FR, FL, RR, RL
default_dof_pos = np.array([
   -0.1, 0.8, -1.5,  # FR (索引 0-2)
    0.1, 0.8, -1.5,  # FL (索引 3-5)
   -0.1, 0.8, -1.5,  # RR (索引 6-8)
    0.1, 0.8, -1.5   # RL (索引 9-11)
])

# SDK -> Policy 映射函数
def sdk_to_policy(data):
    result = np.zeros(12)
    result[0:3] = data[3:6]   # FL
    result[3:6] = data[0:3]   # FR
    result[6:9] = data[9:12]  # RL
    result[9:12] = data[6:9]  # RR
    return result

# Policy -> SDK 映射函数
def policy_to_sdk(action):
    result = np.zeros(12)
    result[0:3] = action[3:6]   # FL -> FR
    result[3:6] = action[0:3]   # FR -> FL
    result[6:9] = action[9:12]  # RL -> RR
    result[9:12] = action[6:9]  # RR -> RL
    return result

action_scale = 0.25
last_action = np.zeros(12)
dof_bias = np.zeros(12)

# ===============================
# 4️⃣ 工具函数
# ===============================
def quat_rotate_inverse(q, v):
    """把世界向量 v 投影到 body frame"""
    w, x, y, z = q
    R = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y + 2*w*z,     2*x*z - 2*w*y],
        [2*x*y - 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z + 2*w*x],
        [2*x*z + 2*w*y,     2*y*z - 2*w*x,     1 - 2*x*x - 2*y*y]
    ])
    return R.T @ v

def build_obs(foot_force, dof_pos, dof_vel, last_action, imu_ang_vel, quat):
    obs_scales = {"ang_vel":1.0, "dof_pos":1.0, "dof_vel":0.2, "gravity":1.0}

    # ===== contact
    threshold = 10.0 #特殊值

    contact_filt = np.zeros(4, dtype=bool)

    # 每一步更新
    contact = foot_force > threshold          # 或者和训练相同阈值
    contact_filt = np.logical_or(contact, last_contacts)
    last_contacts[:] = contact             # 更新上一帧

    contact_obs = contact_filt.astype(float) * 2 - 1.0  # 0:4


    # ===== IMU
    base_ang_vel = np.array(imu_ang_vel) * obs_scales["ang_vel"]
    g_world = np.array([0,0,-1])
    gravity = quat_rotate_inverse(quat, g_world) * obs_scales["gravity"]

    # ===== command / timer
    command = np.array([5.0, 0.0, 0.0])
    timer = np.array([7/9])

    # ===== joint
    dof_pos_scaled = (dof_pos - default_dof_pos - dof_bias) * obs_scales["dof_pos"]
    dof_vel_scaled = dof_vel * obs_scales["dof_vel"]

     # ===== ray2d
    ray = np.ones(11) * 6.0
    ray_log2 = np.log2(ray)

    # ===== 拼接 obs 61维
    obs = np.concatenate([
        contact_obs,
        base_ang_vel,
        gravity,
        command,
        timer,
        dof_pos_scaled,
        dof_vel_scaled,
        last_action,
        ray_log2
    ])
    return obs

# ===============================
# 5️⃣ 初始化
# ===============================
foot_force = np.ones(4) * 0.0
dof_pos = np.copy(default_dof_pos)
dof_vel = np.zeros(12)
imu_ang_vel = np.zeros(3)
quat = np.array([1,0,0,0])  # 单位四元数
last_contacts = np.zeros(4, dtype=bool)

# command (前进5m/s, 不转向)
command = np.array([5.0, 0.0, 0.0])

print("🚀 RL deploy started. Receiving LowState from C++ and sending actions...")

# ===============================
# 6️⃣ 主循环
# ===============================
try:
    while True:
        # ===== 接收 C++ 发送的数据
        try:
            data, _ = sock_in.recvfrom(1024)
            # C++ 按顺序发送:
            # foot_force[4] + dof_pos[12] + dof_vel[12] + imu_ang_vel[3] + quat[4] = 35 float32
            unpacked = struct.unpack('35f', data)
            foot_force = np.array(unpacked[0:4])
            dof_pos_sdk = np.array(unpacked[4:16])
            dof_vel_sdk = np.array(unpacked[16:28])
            imu_ang_vel = np.array(unpacked[28:31])
            quat = np.array(unpacked[31:35])
            
            # 转换SDK顺序到训练顺序
            dof_pos = sdk_to_policy(dof_pos_sdk)
            dof_vel = sdk_to_policy(dof_vel_sdk)
        except BlockingIOError:
            pass  # 没收到新数据用上一次

        # ===== 构建 obs
        obs = build_obs(foot_force, dof_pos, dof_vel, last_action, imu_ang_vel, quat)
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

        # ===== RL 推理
        action = policy(obs_tensor).detach().cpu().numpy()[0]
        #action = np.clip(action, -0.5, 0.5)
        last_action[:] = action
        
        print("action:", action[:4])   

        # ===== 转换action到SDK顺序并发送
        action_sdk = policy_to_sdk(action)
        sock_out.sendto(action_sdk.tobytes(), (udp_ip, udp_port))

        time.sleep(0.02)  # 50Hz

except KeyboardInterrupt:
    print("Stopping RL deploy. Closing sockets...")
    sock_out.close()
    sock_in.close()
