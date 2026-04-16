from unitree_sdk2py.go2.low_level.go2_udp import Go2UDP

# 1️⃣ 初始化机器人
robot = Go2UDP()

# 2️⃣ 关闭高层控制服务（MCF / sport_mode）
robot.switch_sport_mode(False)  # False = 停止主运动控制服务

# 3️⃣ 可选：检查状态
state = robot.get_state()
print("robot state:", state)
