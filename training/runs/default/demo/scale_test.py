import json, os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"; os.environ["KERAS_BACKEND"]="tensorflow"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[3]))
from PIL import Image
from latex_ocr.data import image_to_ink, pad_images, rescale
from latex_ocr.inference import Predictor
from latex_ocr.markdown import tokens_to_latex
demo = Path(__file__).parent
truth = json.loads((demo/"truth.json").read_text(encoding="utf-8"))
p = Predictor(demo.parents[0])
names = ["quadratic_cm_100.png","quadratic_cm_300.png","euler_cm_300.png","gauss_cm_100.png","einstein_cm_100.png","quadratic_stix_100.png","gauss_dejavusans_100.png"]
for n in names:
    with Image.open(demo/"images"/n) as im: ink = image_to_ink(im)
    print(f"\n{n} crop={ink.shape}\n  truth   : {truth[n]}")
    for s in (1.0, 0.75, 0.55, 0.4, 0.3, 0.2):
        small = rescale(ink, s)
        out = tokens_to_latex(p.tokenizer.decode(p.decoder.decode(pad_images([small]))[0][0]))
        print(f"  x{s:<4} {str(small.shape):11s}: {out[:110]}", flush=True)
