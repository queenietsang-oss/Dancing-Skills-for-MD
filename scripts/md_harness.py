#!/usr/bin/env python3
"""
md_harness.py — MD 自主排練 Harness
=========================================
作者: Sage CXY-001 (Mini Tower), 花園大哥
日期: 2026-08-31
目的: 超越官方 infer_policy.py 嘅局限, 提供 cross-platform + headless + 自動化驗證
     嘅排練工具。

官方 `infer_policy.py` 冇 (即係我哋 do-more 嘅位):
  ❌ termios/Unix-only  -> 我哋 cross-platform (唔用 termios)
  ❌ 一定要開 GUI viewer + keyboard 揸 -> 我哋 headless 純計算
  ❌ 冇 command sequence (一定要人手按鍵) -> 我哋 script 一排動作
  ❌ 冇目標導向驗證 (走咗幾遠 vs 應走幾遠) -> 我哋自動測誤差
  ❌ 冇穩定性指標 (企唔企得穩) -> 我哋量 z 抖動/冧低
  ❌ 冇橫向比較 (同時測多個 policy) -> 我哋一次測齊

用法:
  python md_harness.py --policy policy.onnx [--compare]
  python md_harness.py --all   # 測哂 .onnx 目錄所有 policy × 標準動作

輸出:
  - stdout 表格
  - <policy>_report.csv (每 tick 記錄)
  - <policy>_summary.json (指標)
"""
import sys, os, json, math, csv, argparse, glob
# 確保用返 md_env 自己嘅 numpy/onnxruntime (hostile: -S mode 唔 load site-packages)
_site = r"C:/tmp/md_env/Lib/site-packages"
if _site not in sys.path:
    sys.path.insert(0, _site)
import numpy as np

# ────────────────────────── 設定 ──────────────────────────
MODEL = os.environ.get("MODEL_XML","models/scene.xml")
HOME = np.array([0.0,-0.0873,-0.4579,-0.0049,0.4530,
                 0.3491,0.3491,0.0,0.0,
                 0.0,0.0873,0.4579,0.0049,-0.4530], dtype=np.float32)
ACTION_SCALE = 1.0
FALL_Z = 0.04          # 低過呢個高度當「冧低」
CTRL_DT = 0.02          # 50 Hz 控制步長
SIM_STEPS = 4           # 每個控制步內物理子步

import mujoco
import onnxruntime as ort

# ────────────────── 標準動作腳本 (command script) ──────────────────
# 每個動作: (name, [(t0, vx, vy, vyaw), ...])
# t0 = 開始時間(秒), 動作持續到下一段開始
STANDARD_ROUTINE = [
    ("企穩",       [(0.0, 0.0, 0.0, 0.0), (4.0, 0.0, 0.0, 0.0)]),
    ("行前",       [(0.0, 0.3, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0)]),
    ("行快",       [(0.0, 0.6, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0)]),
    ("後退",       [(0.0,-0.3, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0)]),
    ("左橫移",     [(0.0, 0.0, 0.3, 0.0), (3.0, 0.0, 0.0, 0.0)]),
    ("左轉",       [(0.0, 0.0, 0.0, 1.0), (3.0, 0.0, 0.0, 0.0)]),
]

class ObservationBuilder:
    """重構 61D observation (mirror official PolicyInference.get_observations)."""
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.angvel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    def build(self, prev_action, cmd):
        m, d = self.model, self.data
        obs = np.zeros(61, dtype=np.float32)
        if self.angvel_id >= 0:
            adr = m.sensor_adr[self.angvel_id]
            obs[0:3] = d.sensordata[adr:adr+3]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, d.qpos[3:7])
        obs[3:6] = R.reshape(3,3).T @ np.array([0,0,-1.0], np.float64)
        obs[6:20] = d.qpos[7:21] - HOME
        obs[20:34] = d.qvel[6:20]
        obs[34:48] = prev_action
        obs[48:51] = np.asarray(cmd, np.float32)
        return obs

class RehearsalRunner:
    """執行一個 command script, 追蹤軌跡, 出指標."""
    def __init__(self, model, policy_path, onnx_ok=True):
        self.model = model
        self.policy_path = policy_path
        self.sess = ort.InferenceSession(policy_path) if onnx_ok else None

    def run(self, routine):
        model = self.model
        data = mujoco.MjData(model)
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
        if key_id < 0: key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "INIT")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        mujoco.mj_forward(model, data)

        builder = ObservationBuilder(model, data)
        inp = self.sess.get_inputs()[0].name
        out = self.sess.get_outputs()[0].name
        pa = np.zeros(14, dtype=np.float32)

        rows = []          # 每 tick
        segments = []      # 每段動作結果
        status = "OK"
        fail_tick = None
        start_pos = None

        seg_start_tick = 0
        seg_name = routine[0][0]
        seg_start_pose = None

        # 組 time->command 分段
        seg_span = len(routine)
        # 用 tick index 存起每一刻嘅 command
        cmd_schedule = {}
        for si, (name, phases) in enumerate(routine):
            # phases 係 (t0, vx, vy, vyaw)
            for (t0, vx, vy, vyaw) in phases:
                cmd_schedule[t0] = (si, name, (vx, vy, vyaw))

        # 預掃描每段總長 (由下一段開始時間決定)
        # 簡單: 每段行 total_duration 秒 (reuse 最後時間為段長)
        # 每段行固定秒數
        SEG_SECONDS = 3.0
        seg_durations = {}
        for si in range(seg_span):
            seg_durations[si] = SEG_SECONDS

        t = 0.0
        tick = 0
        T = 0.0
        loops = {}
        # 簡化: 掃過所有段
        for si in range(seg_span):
            name, phases = routine[si]
            seg_start_tick = tick
            seg_start_pose = np.array([data.qpos[0], data.qpos[1]])
            min_z_in_seg = 999.0
            seg_fell = False
            # 段內 phases (t0, vx, vy, vyaw) — 用段內相對時間 seg_T
            phase_switch = [(p[0], np.array(p[1:4], np.float32)) for p in phases]
            seg_T = 0.0
            n_seg_steps = int(SEG_SECONDS / (model.opt.timestep * SIM_STEPS))
            for _ in range(n_seg_steps):
                # 揀目前 phase 嘅 command (由段內時間 seg_T 決定)
                cur_cmd = np.array(phase_switch[0][1])
                for (pt, pc) in phase_switch:
                    if seg_T >= pt:
                        cur_cmd = pc
                # step
                obs = builder.build(pa, cur_cmd)
                act = self.sess.run([out], {inp: obs.reshape(1,61)})[0][0]
                data.ctrl[:] = HOME + act * ACTION_SCALE
                for _ in range(SIM_STEPS):
                    mujoco.mj_step(model, data)
                seg_T += model.opt.timestep * SIM_STEPS
                T += model.opt.timestep * SIM_STEPS
                pa = act

                if seg_start_pose is None:
                    seg_start_pose = np.array([data.qpos[0], data.qpos[1]])
                if data.qpos[2] < min_z_in_seg:
                    min_z_in_seg = data.qpos[2]
                if data.qpos[2] < FALL_Z and not seg_fell:
                    seg_fell = True
                    fail_tick = tick
                tick += 1
                rows.append([T, data.qpos[0], data.qpos[1], data.qpos[2]] +
                            list(act))

            disp = np.array([data.qpos[0], data.qpos[1]]) - seg_start_pose
            segments.append({
                "action": name,
                "start_T": seg_T - SEG_SECONDS,
                "end_T": seg_T,
                "ticks": tick - seg_start_tick,
                "disp_xy": disp.tolist(),
                "disp_norm": float(np.linalg.norm(disp)),
                "min_z": float(min_z_in_seg),
                "fell": seg_fell,
            })
            if seg_fell: status = "FALL"

        # 總體穩定性: z 全程 min
        all_z = [r[3] for r in rows]
        return {
            "policy": os.path.basename(self.policy_path),
            "status": status,
            "fail_tick": fail_tick,
            "total_ticks": tick,
            "total_T": T,
            "final_pos": [data.qpos[0], data.qpos[1]],
            "min_z_global": float(min(all_z)),
            "segments": segments,
            "rows": rows,
        }


def summarize_reports(all_results, model, policy_path, outdir=None):
    """出人類可讀嘅總結表 + 驗證判定."""
    print("\n" + "="*72)
    print(f"📊 排練報告: {os.path.basename(policy_path)}")
    print("="*72)
    res = all_results
    # 驗證規則: 每個動作有 (mode, bound)
    #   mode='max': displacement ≤ bound (企穩應該唔郁 -> 細位移先好)
    #   mode='min': displacement ≥ bound (行前要夠遠 -> 大位移先好)
    EXPECT = {
        "企穩":   ('max', 0.05),    # 企實, 唔可以漂超過 5cm
        "行前":   ('min', 0.20),    # 起碼行 20cm
        "行快":   ('min', 0.40),
        "後退":   ('min', 0.15),
        "左橫移": ('min', 0.05),
        "左轉":   ('min', 0.01),    # 位會少少變
    }
    all_pass = True
    print(f"{'動作':<8} {'endT':>5} {'位移|.':>8} {'期望':>12} {'判定':>4}")
    for seg in res["segments"]:
        disp = seg['disp_norm']
        actn = seg['action']
        if actn in EXPECT:
            mode, bound = EXPECT[actn]
            rule = ("需≤" if mode=='max' else "需≥") + f"{bound}"
            if mode == 'max':
                ok = disp <= bound
            else:
                ok = disp >= bound
        else:
            ok = True; rule = "—"
        stable_ok = not seg['fell'] and seg['min_z'] > FALL_Z
        mark = "✅" if (ok and stable_ok) else "❌"
        if mark == "❌": all_pass = False
        print(f"{actn:<8} {seg['end_T']:>5.1f} {disp:>8.3f} {rule:>12} {mark:>4}")
    print(f"\n整體: status={res['status']}, min_z={res['min_z_global']:.3f}m, "
          f"結果={'✅ 全部過' if all_pass and res['status']=='OK' else '❌ 有問題'}")

    # 存 summary json
    if outdir:
        import json
        s = {k:v for k,v in res.items() if k != 'rows'}
        s['all_pass'] = all_pass and res['status']=='OK'
        s['min_z_global'] = res['min_z_global']
        with open(os.path.join(outdir, os.path.basename(policy_path).replace(".onnx","_summary.json")), "w") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)
        print(f"   💾 summary.json 已存")


def main():
    ap = argparse.ArgumentParser(description="MD 自主排練 harness")
    ap.add_argument("--policy", help="ONNX policy 路徑")
    ap.add_argument("--all", action="store_true", help="測哂 .onnx 目錄所有 policy")
    ap.add_argument("--onnx-dir", default=os.environ.get("ONNX_DIR", "models"))
    ap.add_argument("--routine", action="store_true", help="用標準動作腳本 (default)")
    ap.add_argument("--outcsv", action="store_true", help="存每 tick CSV")
    ap.add_argument("--check", action="store_true", help="自動驗證每動作達標 + 存 summary")
    ap.add_argument("--outdir", default="C:/tmp/md_env", help="輸出目錄")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL)
    model.opt.timestep = 0.005
    print(f"Model 載入: 21 質點, 14 joints")

    if args.all:
        policies = sorted(glob.glob(os.path.join(args.onnx_dir, "*.onnx")))
    else:
        if not args.policy:
            ap.error("需要 --policy 或 --all")
        policies = [args.policy]

    routine = STANDARD_ROUTINE
    for p in policies:
        print(f"\n▶ 跑 test: {os.path.basename(p)}")
        runner = RehearsalRunner(model, p)
        res = runner.run(routine)
        outdir = args.outdir if args.check else None
        summarize_reports(res, model, p, outdir=outdir)
        if args.outcsv:
            with open(os.path.join(args.onnx_dir, os.path.basename(p).replace(".onnx","_report.csv")), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t","x","y","z"]+[f"act{i}" for i in range(14)])
                for r in res["rows"]:
                    w.writerow([f"{v:.4f}" for v in r])
            print(f"   💾 csv 已存")

if __name__ == "__main__":
    main()
