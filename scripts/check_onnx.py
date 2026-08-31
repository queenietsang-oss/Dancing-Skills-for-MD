import sys, os, glob
sys.path.insert(0, r'C:/tmp/md_env/Lib/site-packages')
import onnxruntime as ort

ONNX_DIR = os.environ.get("ONNX_DIR", "models")
print("ORT:", ort.__version__)
for path in sorted(glob.glob(os.path.join(ONNX_DIR, "*.onnx"))):
    try:
        sess = ort.InferenceSession(path)
        name = os.path.basename(path)
        print(f"\n=== {name} ===")
        for i in sess.get_inputs():
            print(f"  INPUT  {i.name}: shape={i.shape} type={i.type}")
        for o in sess.get_outputs():
            print(f"  OUTPUT {o.name}: shape={o.shape} type={o.type}")
        md = sess.get_modelmeta()
        if md.custom_metadata_map:
            print("  METADATA:")
            for k, v in md.custom_metadata_map.items():
                sv = str(v)
                print(f"    {k} = {sv[:80]}{'...' if len(sv)>80 else ''}")
    except Exception as e:
        print(f"  ERROR {path}: {e}")
