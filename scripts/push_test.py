"""抗擾動測試 — 排練中途推隻鴨, 睇佢識唔識維持平衡 (velstand 抗推).
模擬官方 random_push 機制: 撮 tick 時直接用 velocity 俾一個橫向衝擊.
"""
import sys
sys.path.insert(0, r'C:/tmp/md_env/Lib/site-packages')
import mujoco, onnxruntime as ort, numpy as np

MODEL=os.environ.get("MODEL_XML","models/scene.xml")
HOME=np.array([0.0,-0.0873,-0.4579,-0.0049,0.4530,0.3491,0.3491,0.0,0.0,0.0,0.0873,0.4579,0.0049,-0.4530],dtype=np.float32)
POLICY = os.path.join(os.environ.get("ONNX_DIR", "models"), "walk.onnx")

model=mujoco.MjModel.from_xml_path(MODEL)
data=mujoco.MjData(model)
k=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"STAND")
if k<0:k=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,"INIT")
mujoco.mj_resetDataKeyframe(model,data,k); mujoco.mj_forward(model,data)

sess=ort.InferenceSession(POLICY)
inp=sess.get_inputs()[0].name; out=sess.get_outputs()[0].name
av=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SENSOR,"imu_ang_vel")
pa=np.zeros(14,np.float32)
cmd=np.array([0.0,0.0,0.0],np.float32)

# trunk freejoint qvel address (push 用)
fj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"trunk_base_freejoint")
trunk_qvel=int(model.jnt_dofadr[fj])

def get_obs():
    o=np.zeros(61,np.float32)
    o[0:3]=data.sensordata[model.sensor_adr[av]:model.sensor_adr[av]+3]
    R=np.zeros(9); mujoco.mju_quat2Mat(R,data.qpos[3:7])
    o[3:6]=R.reshape(3,3).T@np.array([0,0,-1.])
    o[6:20]=data.qpos[7:21]-HOME; o[20:34]=data.qvel[6:20]; o[34:48]=pa; o[48:51]=cmd
    return o

def step():
    global pa
    obs=get_obs()
    a=sess.run([out],{inp:obs.reshape(1,61)})[0][0]
    data.ctrl[:]=HOME+a
    for _ in range(4): mujoco.mj_step(model,data)
    pa=a
    return data.qpos[2]

# 先企穩 2s
print("先企穩 2s...")
for i in range(100):
    z=step()
print(f"  z={z:.3f}")

# 測試唔同力度嘅推力 (前/側/後)
print(f"\n測試推力 (設 velocity 衝擊):")
for label, ang in [("前",0),("左",90),("後",180),("右",270)]:
    # reset 企穩
    mujoco.mj_resetDataKeyframe(model,data,k); mujoco.mj_forward(model,data)
    pa=np.zeros(14,np.float32)
    for i in range(100): z=step()   # 企穩 2s
    # 推力 magnitude 0.8 m/s
    import math
    vx=0.8*math.cos(math.radians(ang)); vy=0.8*math.sin(math.radians(ang))
    data.qvel[trunk_qvel+0]=vx; data.qvel[trunk_qvel+1]=vy
    fell=False; recovertick=None
    # 睇 3s 有冇撻低 / maintain
    for i in range(150):
        z=step()
        if z<0.04:
            fell=True; break
    status = f"💥 撻低 @{label}" if fell else f"✅ 頂住 @{label}"
    print(f"  {status}  (push v={vx:.2f},{vy:.2f}, final z={z:.3f})")

print("\n總結: roughwalk 抗擾動能力")
