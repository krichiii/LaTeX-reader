"""Same test images, single-scale vs multi-scale, scored identically."""
import io, json, os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"; os.environ["KERAS_BACKEND"]="tensorflow"
from pathlib import Path
root = Path(__file__).parents[3]
sys.path.insert(0, str(root))
import numpy as np, pyarrow.parquet as pq
from PIL import Image
from latex_ocr.data import image_to_ink, pad_images
from latex_ocr.inference import Predictor
from latex_ocr.metrics import score
from latex_ocr.normalize import normalize
N = int(sys.argv[1])
p = Predictor(root/"runs"/"default")
t = pq.read_table(root/"data"/"test.parquet").slice(0, N).to_pylist()
single, multi, refs, changed = [], [], [], 0
started = time.time()
for r in t:
    if not r["text"].strip(): continue
    try: im = Image.open(io.BytesIO(r["image"]["bytes"])); ink = image_to_ink(im)
    except ValueError: continue
    ref = r["text"].split()
    a = normalize(p.tokenizer.decode(p.decoder.decode(pad_images([ink]))[0][0]))
    b = p.ink_tokens(ink)
    refs.append(ref); single.append(a); multi.append(b); changed += a != b
print("samples", len(refs), f"{(time.time()-started)/len(refs):.2f}s each")
print("single", score(single, refs)); print("multi ", score(multi, refs)); print("changed", changed)
