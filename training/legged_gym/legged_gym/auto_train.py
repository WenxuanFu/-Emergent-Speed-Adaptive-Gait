import subprocess
import time
import os

# 绝对路径指向 scripts 目录中的 train.py
TRAIN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "train.py")

# 定义训练任务
tasks = [
    {"task": "go1_pos_rough", "iterations": 4000, "desc": "Agile Policy"},
    {"task": "go1_pos_rough_ppo_lagrangian", "iterations": 4000, "desc": "Agile Policy (Lagrangian Ver)"},
    {"task": "go1_rec_rough", "iterations": 1000, "desc": "Recovery Policy"},
]

def run_training(task_name, max_iterations, desc):
    print("=" * 80)
    print(f"开始训练: {desc}  ({task_name})")
    print("=" * 80)

    # 构造训练命令
    command = [
        "python", TRAIN_SCRIPT,
        "--task", task_name,
        "--max_iterations", str(max_iterations),
        "--headless"
    ]

    # 执行命令
    result = subprocess.run(command)

    if result.returncode == 0:
        print(f" {desc} ({task_name}) 训练完成！")
    else:
        print(f" {desc} ({task_name}) 训练失败，错误码: {result.returncode}")

# 依次执行所有任务
for task in tasks:
    run_training(task["task"], task["iterations"], task["desc"])
    print("\n等待 60 秒以缓冲系统资源...\n")
    time.sleep(60)

print("所有训练任务全部完成！")

