import json, os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"; os.environ["KERAS_BACKEND"]="tensorflow"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[3]))
from PIL import Image
from latex_ocr.inference import Predictor
demo = Path(__file__).parent
truth = json.loads((demo/"truth.json").read_text(encoding="utf-8"))
p = Predictor(demo.parents[0])
for name, ref in truth.items():
    t=time.time()
    with Image.open(demo/"images"/name) as im: out = p.latex(im)
    print(f"{name}  [{time.time()-t:.2f}s]\n   truth: {ref}\n   model: {out}", flush=True)
