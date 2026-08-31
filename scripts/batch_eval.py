"""批量評測 — 落晒所有官方 pretrained policies + 用 harness 全部測一輪.
本地 CPU run, 零雲端 token, 盡情跑. 目的: 整一份「官方鴨能力地圖」.
"""
import sys, os, glob
sys.path.insert(0, r'C:/tmp/md_env/Lib/site-packages')
import mujoco, onnxruntime as ort, numpy as np

# 已落嘅 policies
ONNX_DIR = os.environ.get("ONNX_DIR", "models")
MODEL = os.environ.get("MODEL_XML","models/scene.xml")
HOME = np.array([0.0,-0.0873,-0.4579,-0.0049,0.4530,0.3491,0.3491,0.0,0.0,0.0,0.0873,0.4579,0.0049,-0.4530],np.float32)
FALL_Z = 0.04

model = mujoco.MjModel.from_xml_path(MODEL)
av = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")

def run_policy(path, cmds, ticks_each=100):
    """每個 command 行 ticks_each, 計位移/穩定性/落低. cmds = list of (name, vx,vy,vyaw)."""
    sess = ort.InferenceSession(path)
    inp = sess.get_inputs()[0].name; out = sess.get_outputs()[0].name
    results = []
    for cname, vx, vy, vyaw in cmds:
        data = mujoco.MjData(model)
        k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY,"STAND")
        if k<0: k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY,"INIT")
        mujoco.mj_resetDataKeyframe(model,data,k); mujoco.mj_forward(model,data)
        pa = np.zeros(14,np.float32)
        cmd = np.array([vx,vy,vyaw],np.float32)
        start = np.array([data.qpos[0],data.qpos[1]])
        min_z = 999.0; fell=False; fallen_tick=None
        for i in range(ticks_each):
            o=np.zeros(61,np.float32)
            o[0:3]=data.sensordata[model.sensor_adr[av]:model.sensor_adr[av]+3]
            R=np.zeros(9); mujoco.mju_quat2Mat(R,data.qpos[3:7])
            o[3:6]=R.reshape(3,3).T@np.array([0,0,-1.])
            o[6:20]=data.qpos[7:21]-HOME; o[20:34]=data.qvel[6:20]; o[34:48]=pa; o[48:51]=cmd
            a=sess.run([out],{inp:o.reshape(1,61)})[0][0]
            data.ctrl[:]=HOME+a
            for _ in range(4): mujoco.mj_step(model,data)
            pa=a
            z=data.qpos[2]
            if z<min_z: min_z=z
            if z<FALL_Z and not fell:
                fell=True; fallen_tick=i
        disp = np.linalg.norm(np.array([data.qpos[0],data.qpos[1]])-start)
        results.append((cname, disp, min_z, fell, fallen_tick))
    return results

# 標準動作集
CMDS = [
    ("企穩",0.0,0.0,0.0), ("行前",0.3,0.0,0.0), ("行快",0.6,0.0,0.0),
    ("後退",-0.3,0.0,0.0), ("左移",0.0,0.3,0.0), ("左轉",0.0,0.0,1.0),
]

print(f"{'policy':<18} " + " ".join(f"{n:>7}" for n,_  in [("企穩",0),("行前",0),("行快",0),("後退",0),("左移",0),("左轉",0)] if False))
print(f"{'policy':<18} " + "".join(f"{cname:>8}" for cname in ["企穩","行前","行快","後退","左移","左轉"]))
for p in sorted(glob.glob(os.path.join(ONNX_DIR,"*.onnx"))):
    name = os.path.basename(p)
    try:
        res = run_policy(p, CMDS, ticks_each=100)
        marks = "".join("✅" if (not f and mz>FALL_Z) else "💥" for _,_,mz,f,_ in res)
        disps = "".join(f"{(d):>6.2f}" for _,d,_,_,_ in res)
        print(f"{name:<18} {marks}   「{disps}」")
    except Exception as e:
        print(f"{name:<18} ❌ ERROR: {e}")
