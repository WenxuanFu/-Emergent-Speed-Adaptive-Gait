# ===========================
# record_gait.py (inherits play.py behavior)
# 目标：
# 1) 只修改本文件，不改 play.py
# 2) 运行时完全复用 play.py 的环境/目标点/episode 等设定
# 3) 命令行可指定 experiment_name 与 seed
# 4) 输出文件名用 experiment_name_seedX（不再用速度）
# 5) 记录完自动保存 gait 时序图和 duty factor 图
# ===========================

import os
import csv
import argparse
import importlib.util

# 重要：IsaacGym 必须最先导入（在 torch 之前），否则会触发 “torch imported before isaacgym” 的报错
import isaacgym
from isaacgym import gymapi

# 画图依赖（你要求“自动画图”）
import numpy as np
import matplotlib.pyplot as plt


def load_play_module(play_path: str):
    """
    动态加载 scripts/play.py 作为模块，避免在顶层 import legged_gym 导致 ABS 的循环导入问题。
    """
    spec = importlib.util.spec_from_file_location("play_module", play_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GaitRecorder:
    """
    记录足端接触（用 contact_forces 的合力阈值判定接触），并保存 CSV + 自动画图。
    """
    def __init__(self, experiment_name: str, seed: int, contact_thr: float, out_dir: str):
        self.experiment_name = experiment_name
        self.seed = seed
        self.contact_thr = float(contact_thr)
        self.out_dir = out_dir

        self.rows = []          # 每行：[time, c0, c1, c2, c3]
        self.foot_names = None  # 脚名表头
        self.t = 0.0
        self.dt = None
        self.csv_path = None

    def init_from_env(self, env):
        """
        第一次拿到 env 后初始化：dt、脚名、输出路径。
        """
        # 延迟导入 torch（确保 isaacgym 已经 import 过）
        import torch  # noqa: F401

        self.dt = float(env.dt)

        # 获取刚体名字列表，脚名字用 feet_indices 找到
        try:
            body_names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
            self.foot_names = [body_names[int(i.item())] for i in env.feet_indices]
        except Exception:
            # 如果接口不可用，退化成 foot_0/1/2/3
            self.foot_names = [f"foot_{k}" for k in range(len(env.feet_indices))]

        os.makedirs(self.out_dir, exist_ok=True)
        safe_exp = str(self.experiment_name).replace("/", "_")
        self.csv_path = os.path.join(self.out_dir, f"{safe_exp}_seed{self.seed}.csv")

        print(f"[RECORD] contact_thr={self.contact_thr} | dt={self.dt} | save_to={self.csv_path}")

    def record_step(self, env):
        """
        在 env.step() 之后调用：读取 contact_forces，记录每只脚是否接触。
        """
        import torch

        if self.dt is None or self.csv_path is None:
            self.init_from_env(env)

        # contact_forces: [env_id, rigid_body_id, xyz]
        cf = env.contact_forces[0, env.feet_indices, :]       # [num_feet, 3]
        force_mag = torch.linalg.norm(cf, dim=-1)             # [num_feet]
        contacts = (force_mag > self.contact_thr).to(torch.int).cpu().tolist()

        self.rows.append([self.t] + contacts)
        self.t += self.dt

    def save_csv(self):
        """
        保存 CSV 文件。
        """
        if (not self.rows) or (self.csv_path is None):
            print("[RECORD] No data recorded, nothing to save.")
            return

        with open(self.csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s"] + (self.foot_names or []))
            w.writerows(self.rows)

        print(f"[SAVE] Gait CSV saved: {self.csv_path}")

    def plot_and_save(self, show: bool = False):
        """
        自动画图并保存：
        1) *_gait.png：接触时序图（每条腿一行）
        2) *_duty.png：duty factor（接触占空比）
        """
        if (not self.rows) or (self.csv_path is None):
            print("[PLOT] No data, skip plotting.")
            return

        arr = np.array(self.rows, dtype=float)
        t = arr[:, 0]
        data = arr[:, 1:].astype(int)  # [T, num_feet]

        labels = self.foot_names if self.foot_names else [f"foot_{i}" for i in range(data.shape[1])]

        # 1) Gait contact timeline
        plt.figure(figsize=(12, 4))
        for i in range(data.shape[1]):
            plt.step(t, data[:, i] + i * 1.2, where="post", label=labels[i])
        plt.yticks([i * 1.2 for i in range(data.shape[1])], labels)
        plt.xlabel("Time (s)")
        plt.title(f"Gait Contacts | {self.experiment_name} | seed={self.seed} | TIMER_SEC  = 3.0 ")
        plt.grid(alpha=0.3)
        plt.legend(loc="upper right")
        plt.tight_layout()

        gait_png = self.csv_path.replace(".csv", "_gait.png")
        plt.savefig(gait_png, dpi=200)
        if show:
            plt.show()
        plt.close()
        print(f"[PLOT] Saved: {gait_png}")

        # 2) Duty factor
        duty = data.mean(axis=0)  # 每条腿接触比例
        plt.figure(figsize=(8, 3))
        x = np.arange(len(duty))
        plt.bar(x, duty)
        plt.xticks(x, labels, rotation=20)
        plt.ylim(0, 1)
        plt.ylabel("Contact Ratio")
        plt.title(f"Duty Factor | {self.experiment_name} | seed={self.seed}")
        plt.tight_layout()

        duty_png = self.csv_path.replace(".csv", "_duty.png")
        plt.savefig(duty_png, dpi=200)
        if show:
            plt.show()
        plt.close()
        print(f"[PLOT] Saved: {duty_png}")


def parse_args():
    p = argparse.ArgumentParser("Record gait by inheriting play.py behavior (no play.py changes)")

    p.add_argument("--task", type=str, required=True, help="Task name, e.g., go1_pos_rough")
    p.add_argument("--experiment_name", type=str, required=True, help="Experiment name (logs/<experiment_name>/...)")

    p.add_argument("--seed", type=int, default=1, help="Random seed")
    p.add_argument("--headless", action="store_true", help="Run without viewer")

    p.add_argument("--contact_thr", type=float, default=15.0, help="Contact force threshold (norm of force)")
    p.add_argument("--out_dir", type=str, default=None, help="Output dir for csv/png; default logs/gait_logs")

    p.add_argument("--load_run", type=str, default=None, help="Which run to load (optional)")
    p.add_argument("--checkpoint", type=int, default=-1, help="Which checkpoint to load (-1 latest)")

    p.add_argument("--show_plot", action="store_true", help="Show plot windows (not recommended in headless)")

    return p.parse_args()


def build_dummy_args(user_args):
    """
    构造一个 DummyArgs，模拟 play.py 的 get_args() 输出。
    ABS 的 helpers.py / parse_sim_params 会访问很多字段，所以这里尽量补齐常用项。
    """
    class DummyArgs:
        pass

    d = DummyArgs()

    # play/runner 常用
    d.task = user_args.task
    d.seed = user_args.seed
    d.headless = user_args.headless

    d.experiment_name = user_args.experiment_name
    d.load_run = user_args.load_run
    d.checkpoint = user_args.checkpoint

    # 关键：不覆盖 cfg（继承 play 的 cfg），因此设为 None
    d.max_iterations = None
    d.resume = True
    d.run_name = None
    d.horovod = False

    # 设备/仿真
    d.sim_device = "cuda:0"
    d.rl_device = "cuda:0"
    d.pipeline = "gpu"
    d.graphics_device_id = 0

    # 物理引擎必须是枚举值，不是字符串
    d.physics_engine = gymapi.SIM_PHYSX

    # parse_sim_params 需要
    d.use_gpu = True
    d.use_gpu_pipeline = True

    # 其它兼容字段（不同版本可能访问）
    d.subscenes = 0
    d.num_threads = 0
    d.slices = 0
    d.num_envs = 1

    d.flex = False
    d.physx = True
    d.compute_device_id = 0

    return d


def main():
    args = parse_args()

    # 找到 play.py（默认同目录 scripts/）
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    play_path = os.path.join(scripts_dir, "play_carrot.py")
    if not os.path.exists(play_path):
        raise FileNotFoundError(f"Cannot find play_carrot.py at: {play_path}")

    # 动态加载 play.py
    play_mod = load_play_module(play_path)

    # play.py 必须暴露 task_registry
    if not hasattr(play_mod, "task_registry"):
        raise RuntimeError("play.py does not expose `task_registry`. Your play.py structure differs.")

    # 现在再导入 LEGGED_GYM_ROOT_DIR（避免循环导入在顶层发生）
    from legged_gym import LEGGED_GYM_ROOT_DIR

    out_dir = args.out_dir or os.path.join(LEGGED_GYM_ROOT_DIR, "logs", "gait_logs")
    recorder = GaitRecorder(
        experiment_name=args.experiment_name,
        seed=args.seed,
        contact_thr=args.contact_thr,
        out_dir=out_dir,
    )

    # Monkeypatch：hook make_env -> hook env.step
    original_make_env = play_mod.task_registry.make_env

    def make_env_hook(name, args=None, env_cfg=None):
        env, cfg = original_make_env(name=name, args=args, env_cfg=env_cfg)

        original_step = env.step

        def step_hook(actions):
            ret = original_step(actions)
            try:
                recorder.record_step(env)
            except Exception as e:
                # 记录失败不要影响 play 正常跑
                print("[RECORD][WARN] record_step failed:", e)
            return ret

        env.step = step_hook
        return env, cfg

    play_mod.task_registry.make_env = make_env_hook

    dummy = build_dummy_args(args)

    try:
        # 直接跑 play，完全继承它的逻辑（目标点、episode、相机、policy 加载等）
        play_mod.play(dummy)
    finally:
        # 恢复 hook，保存数据与画图
        play_mod.task_registry.make_env = original_make_env
        recorder.save_csv()
        recorder.plot_and_save(show=(args.show_plot and (not args.headless)))


if __name__ == "__main__":
    main()
