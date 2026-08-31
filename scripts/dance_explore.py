"""舞步探索 — 用 command「節奏」砌舞步, 睇 roughwalk/moonwalk 有咩舞蹈潛力.
冇專門 dance policy, 但可以用 rapid command 切換模擬舞步 (似 DJ 節奏).
每個「舞步」= (名字, [(vx,vy,vyaw, ticks), ...])
"""
import sys
sys.path.insert(0, r'C:/tmp/md_env/Lib/site-packages')
import mujoco, onnxruntime as ort, numpy as np

MODEL=os.environ.get("MODEL_XML","models/scene.xml")
HOME=np.array([0.0,-0.0873,-0.4579,-0.0049,0.4530,0.3491,0.3491,0.0,0.0,0.0,0.0873,0.4579,0.0049,-0.4530],np.float32)

DJ_TICKS = 10  # 每個 command 保持 10 tick (~0.2s) => 快速切換 = 節奏

def dance_routine(path, label, routine):
    """routine: list of (stepname, [cmds]) where cmds = [(vx,vy,vyaw),...] 每步 DJ_TICKS tick."""
    model=mujoco.MjModel.from_xml_path(MODEL)
    data=mujoco.MjData(model)
    k=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"STAND")
    if k<0:k=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"INIT")
    mujoco.mj_resetDataKeyframe(model,data,k); mujoco.mj_forward(model,data)
    sess=ort.InferenceSession(path)
    inp=sess.get_inputs()[0].name; out=sess.get_outputs()[0].name
    av=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SENSOR,"imu_ang_vel")
    pa=np.zeros(14,np.float32)
    total_disp_x=0; total_rot=0; fell=False; min_z=999
    start=np.array([data.qpos[0],data.qpos[1]])
    prev_yaw=0
    for stepname, cmds in routine:
        for c in cmds:
            cmd=np.array(c,np.float32)
            for _ in range(DJ_TICKS):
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
                if z<0.04: fell=True; break
    disp=np.linalg.norm(np.array([data.qpos[0],data.qpos[1]])-start)
    st="💥" if fell else f"✅(zmin={min_z:.3f})"
    print(f"{label:<10} | {st} | 位移 {disp:.2f}m | 結尾 z={data.qpos[2]:.3f}")
    return dict(fell=fell, disp=disp, min_z=min_z)

# 舞步組合 (用 command 節奏模擬)
ROUTINES = {
    "迪斯科(左右跳)": [("bop", [(0,0.3,0),(0,-0.3,0),(0,0.3,0),(0,-0.3,0)])],
    "迪斯科(前後)":   [("stride", [(0.25,0,0),(-0.15,0,0),(0.25,0,0),(-0.15,0,0)])],
    "轉圈迪斯科":     [("spin", [(0,0,1.5)]*6)],
    "華爾滋三步":     [("waltz", [(0.2,0,0),(0,0,0),(0,0,0)])*2],
    "太空漫步loop":   [("moon", [(0.15,0,0)]*4 + [(-0.05,0,0)]*2)],
    "貓步(慢直)":     [("cat", [(0.3,0,0)]*4 + [(0,0,0.3)]*1)],
}

print("舞步探索 — command 節奏模擬舞蹈:\n")
ONNX_DIR = os.environ.get("ONNX_DIR", "models")
for rname, routine in ROUTINES.items():
    print(f"※ {rname}:")
    for p, label in [
        (os.path.join(ONNX_DIR, "walk.onnx"), "walk"),
        (os.path.join(ONNX_DIR, "moonwalk.onnx"), "moonwalk"),
    ]:
        dance_routine(p, label, routine)
    print()
