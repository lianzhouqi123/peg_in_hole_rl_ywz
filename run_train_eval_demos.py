import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
LOG_ROOT = PROJECT_ROOT / "log" / "batch_train_eval"

TRAIN_JOBS = [
    ("main_ms_tcn", PROJECT_ROOT / "train_fc" / "Train_fc_tcnhf2_warp_eval_3.py"),
    ("mlp_single_frame", PROJECT_ROOT / "train_baseline" / "Train_mlp_eval.py"),
    ("mlp_his_obs", PROJECT_ROOT / "train_baseline" / "Train_mlp_his_obs_eval.py"),
]


def run_job(job_name, script_path, log_dir):
    if not script_path.exists():
        raise FileNotFoundError(f"未找到训练脚本: {script_path}")

    log_path = log_dir / f"{job_name}.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [sys.executable, str(script_path)]
    print(f"\n========== 开始任务: {job_name} ==========")
    print(f"脚本: {script_path}")
    print(f"日志: {log_path}")

    start_time = datetime.now()
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"job: {job_name}\n")
        log_file.write(f"script: {script_path}\n")
        log_file.write(f"start_time: {start_time.isoformat(timespec='seconds')}\n")
        log_file.write(f"command: {' '.join(cmd)}\n\n")
        log_file.flush()

        process = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            log_file.flush()

        return_code = process.wait()
        end_time = datetime.now()
        duration = end_time - start_time
        log_file.write("\n")
        log_file.write(f"end_time: {end_time.isoformat(timespec='seconds')}\n")
        log_file.write(f"duration: {duration}\n")
        log_file.write(f"return_code: {return_code}\n")

    if return_code != 0:
        raise RuntimeError(f"任务 {job_name} 失败，返回码: {return_code}，日志: {log_path}")

    print(f"========== 完成任务: {job_name} | 耗时: {duration} ==========")


def main():
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = LOG_ROOT / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)

    print("将按顺序执行以下训练任务：")
    for idx, (job_name, script_path) in enumerate(TRAIN_JOBS, start=1):
        print(f"{idx}. {job_name}: {script_path.relative_to(PROJECT_ROOT)}")
    print(f"\n批量日志目录: {log_dir}")

    succeeded = []
    failed = []

    for job_name, script_path in TRAIN_JOBS:
        try:
            run_job(job_name, script_path, log_dir)
            succeeded.append(job_name)
        except Exception as exc:
            failed.append((job_name, str(exc)))
            print(f"\n!!!!!!!!!! 任务失败但继续后续任务: {job_name} !!!!!!!!!!")
            print(exc)

    print("\n批量 eval 训练任务已结束。")
    print(f"批量日志目录: {log_dir}")

    if succeeded:
        print("\n成功任务：")
        for job_name in succeeded:
            print(f"- {job_name}")

    if failed:
        print("\n失败任务：")
        for job_name, message in failed:
            print(f"- {job_name}: {message}")
        sys.exit(1)

    print("\n全部任务成功完成。")


if __name__ == "__main__":
    main()
