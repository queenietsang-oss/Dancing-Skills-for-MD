"""評估 moonwalk/roughwalk 做唔做到「Catwalk」— 直線性 + 節奏穩定 + 有姿態.
Catwalk 核心指標:
  1. 直線性 (lean) — 側向偏差細 (|y| 細 over 路程)
  2. 步態穩定 — z 高度抖動細, 唔跌
  3. 有「款式」— 步態周期明顯 (可做 spectro 分析)
"""
import sys
sys.path.insert(0, r'C:/tmp/md_env/Lib/site-packages')
import mujoco, onnxruntime as ort, numpy as np

MODEL=os.environ.get("MODEL_XML","models/scene.xml")
HOME=np.array([0.0,-0.0873,-0.4579,-0.0049,0.4530,0.3491,0.3491,0.0,0.0,0.0,0.0873,0.4579,0.0049,-0.4530],np.float32)

def catwalk_eval(path, label):
    model=mujoco.MjModel.from_xml_path(MODEL)
    data=mujoco.MjData(model)
    k=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"STAND")
    if k<0:k=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"INIT")
    mujoco.mj_resetDataKeyframe(model,data,k); mujoco.mj_forward(model,data)
    sess=ort.InferenceSession(path)
    inp=sess.get_inputs()[0].name; out=sess.get_outputs()[0].name
    av=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SENSOR,"imu_ang_vel")
    pa=np.zeros(14,np.float32)
    cmd=np.array([0.4,0.0,0.0],np.float32)  # 直線前進
    xs=[]; ys=[]; zs=[]
    N=int(5.0/(model.opt.timestep*4))  # 5s
    for i in range(N):
        o=np.zeros(61,np.float32)
        o[0:3]=data.sensordata[model.sensor_adr[av]:model.sensor_adr[av]+3]
        R=np.zeros(9); mujoco.mju_quat2Mat(R,data.qpos[3:7])
        o[3:6]=R.reshape(3,3).T@np.array([0,0,-1.])
        o[6:20]=data.qpos[7:21]-HOME; o[20:34]=data.qvel[6:20]; o[34:48]=pa; o[48:51]=cmd
        a=sess.run([out],{inp:o.reshape(1,61)})[0][0]
        data.ctrl[:]=HOME+a
        for _ in range(4): mujoco.mj_step(model,data)
        pa=a
        xs.append(data.qpos[0]); ys.append(data.qpos[1]); zs.append(data.qpos[2])
        if data.qpos[2]<0.04: break
    xs=np.array(xs); ys=np.array(ys); zs=np.array(zs)
    total_x=xs[-1]-xs[0]
    max_lat=np.abs(ys).max()   # 側向最大偏差
    lean = max_lat/max(1e-6,abs(total_x))  # 直線性: 越細=越直
    # 步態節奏: z 抖動頻率 (粗略 — 數 z 轉向次數 / 時間)
    z_deriv=np.diff(zs)
    steps=np.sum(np.diff(np.sign(z_deriv))!=0)
    freq=steps/(len(zs)*0.02) if len(zs)>0 else 0  # 步態周期頻率近似
    fell = zs[-1]<0.04
    print(f"{label:<12} | 路程 {total_x:+.2f}m | 側偏 {max_lat:.3f}m | 直線度 {lean:.2f} | z抖動min {zs.min():.3f} | 步態頻 " + (f"{freq:.1f}Hz" if not fell else "💥"))
    return dict(label=label,total_x=abs(total_x),lean=lean,min_z=zs.min(),fell=fell,max_lat=max_lat)

print("Catwalk (直線前進 0.4 m/s, 5s) 評估:\n")
ONNX_DIR = os.environ.get("ONNX_DIR", "models")
r1 = catwalk_eval(os.path.join(ONNX_DIR, "walk.onnx"), "walk")
r2 = catwalk_eval(os.path.join(ONNX_DIR, "moonwalk.onnx"), "moonwalk")
print(f"\n評: '曲線' 係 catwalk 最忌 — 側偏越細越好, 直線度要 <0.3 先算 catwalk")
