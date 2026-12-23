# Packs FlexGlue (cvg/FlexGlue, MIT code; DINOv3 weights under the DINOv3 license) for offline use.
import os, subprocess, urllib.request, time
OUT = "/kaggle/working/flexglue"
os.makedirs(OUT, exist_ok=True)
subprocess.run(f"pip wheel --no-deps -w {OUT} git+https://github.com/cvg/FlexGlue.git", shell=True, check=True)
t = time.time()
urllib.request.urlretrieve("https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue.pth", f"{OUT}/flexglue.pth")
for u in ["https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt",
          "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth"]:
    urllib.request.urlretrieve(u, f"{OUT}/{u.split('/')[-1]}")
    print(u.split('/')[-1], os.path.getsize(f"{OUT}/{u.split('/')[-1]}"), flush=True)
print("weights", os.path.getsize(f"{OUT}/flexglue.pth"), "bytes", f"{time.time()-t:.0f}s", flush=True)
subprocess.run(f"pip install --no-deps {OUT}/*.whl", shell=True, check=True)
import torch
if torch.cuda.is_available():
    from flexglue import FlexGlue
    from flexglue.utils import pack_matches
    m = FlexGlue(weights=f"{OUT}/flexglue.pth", describe_resize=(640, 640)).eval().cuda()
    img = torch.rand(1, 3, 480, 640, device="cuda")
    kp = torch.rand(1, 500, 2, device="cuda") * torch.tensor([640, 480], device="cuda")
    with torch.inference_mode():
        f = m.descriptor({"image": img}, resize=(640, 640))
        print("descriptor keys", {k: tuple(v.shape) for k, v in f.items() if hasattr(v, "shape")})
        t = time.time()
        for _ in range(10):
            p = m.match({**f, "keypoints": kp}, {**f, "keypoints": kp}, sparse=True)
        torch.cuda.synchronize()
        print("pair ms", (time.time() - t) * 100, "covis", p["covisibility_score"], "matches", int((p["matches0"] > -1).sum()))
    os.makedirs("/root/.cache/torch/hub/checkpoints", exist_ok=True)
    import shutil; shutil.copy(f"{OUT}/romav2.0.1.pt", "/root/.cache/torch/hub/checkpoints/romav2.0.1.pt")
    mr = FlexGlue(weights=f"{OUT}/flexglue.pth", refine=True).eval().cuda()
    with torch.inference_mode():
        fr = mr.descriptor({"image": img}, resize=(512, 512))
        p = mr.match({**fr, "image": img, "keypoints": kp}, {**fr, "image": img, "keypoints": kp}, sparse=True)
    print("refine OK matches", int((p["matches0"] > -1).sum()))
print("torch", torch.__version__, "OK")
