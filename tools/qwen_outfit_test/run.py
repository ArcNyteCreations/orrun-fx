"""One-off test (not part of the app): can Qwen3-VL, ready-made, fill Orrun's outfit settings from a picture?
Run on a graphics card through slang-render's cmd input. Writes slang-out/qwen.json and prints QWEN_RESULT lines."""
import io, json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "qwen-test"
os.environ["HF_HOME"] = str(TMP / "hf")
pip = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run(pip + ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
subprocess.run(pip + ["transformers>=4.57,<6", "accelerate", "pillow"], check=True)

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = """You are filling in the clothing settings of a garment program from a picture.
Look at the main person in the picture (the standing one if there are several) and answer with JSON only:
{"pieces": [...]}
Use only the pieces the person wears, at most one of each kind, and not both skirt and pants:
- {"kind":"top","length":"waist|hip|thigh|knee|calf|ankle","sleeves":"none|short|elbow|long","neckline":"round|v|boat","fit":"fitted|regular|loose","collar":"none|stand","hood":true|false,"material":"cotton|linen|wool|silk|leather|denim|canvas"}
  (a dress, gown, robe, coat or tunic is a top; its length is where its hem is)
- {"kind":"skirt","length":"thigh|knee|calf|ankle","fit":"fitted|regular|loose","material":"..."}
- {"kind":"pants","length":"thigh|knee|calf|ankle","fit":"fitted|regular|loose","material":"..."}
  (trousers, breeches, hose or leggings)
- {"kind":"cape","length":"waist|hip|thigh|knee|calf|ankle"}  (a cape or cloak hanging from the shoulders)
- {"kind":"belt","buckle":"brass|steel|null","items":[{"kind":"pouch|sheath|canteen","side":"left|right|front|back"}]}
  (a belt, sash or girdle worn round the waist)
If part of the body is out of the picture, give your best guess."""

pictures = json.loads((HERE / "pictures.json").read_text(encoding="utf-8"))
images = {}
for p in pictures:
    for attempt in range(4):
        try:
            req = urllib.request.Request(p["url"], headers={"User-Agent": "outfit-test-script/1.0 (generic research client)"})
            im = Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=60).read())).convert("RGB")
            images[p["id"]] = im.rotate(p["rotate"], expand=True) if p["rotate"] else im
            break
        except Exception as e:  # the picture site rate-limits
            print(p["id"], "download", e, flush=True)
            time.sleep(30 * (attempt + 1))
    time.sleep(3)
print("pictures", len(images), "of", len(pictures), flush=True)

out = Path("slang-out")
out.mkdir(exist_ok=True)
results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "prompt": PROMPT, "models": {}}
try:
    for name in ("Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"):
        t = time.time()
        proc = AutoProcessor.from_pretrained(name)
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
        load = time.time() - t
        torch.cuda.reset_peak_memory_stats()
        answers = {}
        for pid, im in images.items():
            msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
            x = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                         return_tensors="pt").to("cuda")
            t = time.time()
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=500, do_sample=False)
            text = proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            answers[pid] = {"text": text, "seconds": round(time.time() - t, 2)}
            print("QWEN_RESULT", json.dumps({"model": name, "id": pid, **answers[pid]}), flush=True)
        results["models"][name] = {"load_s": round(load, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                   "answers": answers}
        print("QWEN_MODEL", name, results["models"][name]["load_s"], results["models"][name]["peak_gb"], flush=True)
        (out / "qwen.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
finally:
    shutil.rmtree(TMP, ignore_errors=True)
