# LaTeX formula OCR

Reads a printed formula from an image and outputs it as Markdown math. Built with
TensorFlow and Keras, trained on the `full` config of
[linxy/LaTeX_OCR](https://huggingface.co/datasets/linxy/LaTeX_OCR).

```
> python main.py predict formula.png
$$
\frac{a}{b}
$$
```

## Setup

Use the Python 3.12 environment: TensorFlow is not installed for the system Python 3.14.

```
C:/Users/krichi/lab-space-win/py3.12/Scripts/python.exe -m pip install -r requirements.txt
```

The commands below use `python` to mean that interpreter.

### Training on the GPU (Linux)

TensorFlow has no GPU support on native Windows, so GPU training runs on Linux (native or
WSL2). `requirements.txt` installs `tensorflow[and-cuda]`, which brings its own CUDA
libraries as pip packages; point the loader at them, then check that the GPU is visible:

```
export LD_LIBRARY_PATH=$(ls -d $(python -c "import site;print(site.getsitepackages()[0])")/nvidia/*/lib | tr '\n' ':')
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

`main.py` switches TensorFlow to the `cuda_malloc_async` GPU allocator. Batch shapes change
every step, and the default allocator fragmented the 4 GB card until a run crashed with
out-of-memory 48 epochs in.

## Usage

| Command | What it does |
|---|---|
| `python main.py download` | Fetch the dataset into `data/` (474 MB) |
| `python main.py train` | Train into `runs/default/` |
| `python main.py evaluate` | Score the best model on the test split |
| `python main.py evaluate --multi-scale` | Score exactly what `predict` does (about 1 s per image on the GPU, 2.5 hours for the full split) |
| `python main.py predict a.png b.png` | Print Markdown for each image |
| `python main.py predict a.png --output a.md` | Write the Markdown to a file |
| `python main.py predict a.png --inline` | Use `$...$` instead of a `$$` block |
| `--beam N` (`evaluate`, `predict`) | Beam-search width, default 4; `--beam 1` is greedy decoding |

Run the tests with `python -m unittest tests.test_project`.

The model in `runs/default` was trained with this command, then copied there from `runs/nova2`:

```
python main.py train --run-dir runs/nova2 --epochs 60 --patience 0 --d-model 256 --encoder-layers 1 --decoder-layers 4
```

Set `--epochs` to the length you actually mean to train. The learning rate follows a cosine
curve over all `--epochs`, and most of the last gains come from its low end, so a run
stopped early by `--patience` never gets them. The architecture options only apply when a
run starts; a continued run reads them from its `config.json`.

### Interrupted training

Run the same `train` command again. It continues from the last finished epoch, so
an interruption (Ctrl+C, a crash, a GPU out-of-memory error) only loses the epoch in
progress. Keep `--epochs` and `--batch-size` the same, because the learning-rate schedule
depends on both.

### Early stopping

Training stops once `val_loss` has not improved for `--patience` epochs (default 4;
`--patience 0` turns it off). `best.weights.h5` always holds the best epoch, so
stopping late never loses it. The patience counter restarts when an interrupted run
is continued.

## How it works

1. **Label normalization** (`latex_ocr/normalize.py`): the dataset writes many formulas in
   several ways that render the same: `\to` or `\rightarrow`, `\frac 1 2` or
   `\frac { 1 } { 2 }`, `= { \frac { a } { b } }` with or without the outer braces. An image
   cannot show which spelling was used, so labels are rewritten into one form when they
   are loaded: the more frequent synonym, `{ \cal X }` for `\mathcal { X }`, braces on
   every argument and script, and no braces around a lone atom that is not an argument.
   About 29% of labels change. Formulas with unbalanced braces or layout commands such as
   `\put` or `\kern` (about 0.5%) only get the synonym mapping. Train a new run (new
   `--run-dir`) to benefit: a run started before this keeps the vocabulary it was built with.
2. **Preprocessing** (`latex_ocr/data.py`): the image becomes an ink map, whichever
   colour the background is, and is cropped to the formula. Images too large for the
   model are scaled down; small ones are never scaled up.
3. **Encoder** (`latex_ocr/model.py`): a 5-layer CNN reduces the image 8× and adds 2D
   position encodings, giving a sequence of image features. Optional Transformer layers
   (`--encoder-layers`, 1 in `runs/default`) then let every image position attend to every
   other, so a symbol can be read in the context of the whole formula.
4. **Decoder**: a Transformer (`--decoder-layers`, 4 in `runs/default`) attends to those
   features and predicts one LaTeX token at a time. Beam search (width 4) keeps the four
   likeliest partial readings instead of committing to the single likeliest token at each
   step.
5. **Multi-scale prediction** (`latex_ocr/inference.py`): the model only reads glyphs close
   to the dataset's size, and an image does not say what size its glyphs are. `predict` reads
   each image at 10 scales (×1.25 down to ×0.17) and keeps the most confident reading. A
   reading that never ends, which is typical of runaway repetition, is rejected.
6. **Output** (`latex_ocr/markdown.py`): tokens are joined into compact LaTeX and wrapped
   as Markdown math.

Training uses random scale, stroke strength, placement and noise, so the model is less
tied to the exact look of the dataset images.

### Model size

The defaults (`d_model` 192, no encoder layers, 3 decoder layers, 2.05M parameters) were
chosen for training on a laptop CPU, where measured train-step time drove these choices:

- Blank canvas is cropped away and batches group similar widths, so little time goes on
  padding.
- The CNN is narrow (24 to 192 filters). This was about 25% faster than the first design.
- Self-attention over the image is off by default. On the CPU it cost more than it was
  likely to return.
- Depthwise separable convolutions were tried and were slower here, so they are not used.

On the GPU the larger configuration in `runs/default` (`d_model` 256, 1 encoder layer,
4 decoder layers, 4.30M parameters) trains at about 9 minutes per epoch on an RTX 3050
Laptop GPU (4 GB). The smaller model had stopped improving: its training loss was no lower
than its validation loss, a sign it lacked capacity rather than data.

### Reading the loss

The loss never gets near 0, and that is expected. Training uses label smoothing 0.1: the
target puts 90% on the right token and spreads 10% over the rest of the vocabulary, so even
a perfect model scores about **0.944** (496 tokens). `runs/default` reaches a validation
loss of 0.985, only 0.04 above that floor, at 99.1% teacher-forced token accuracy. Judge a
run by exact match and edit similarity rather than by the loss.

## Results

The model in `runs/default` has 4.30M parameters (`d_model` 256, 1 encoder layer, 4 decoder
layers). It trained for 60 epochs on an RTX 3050 Laptop GPU (4 GB) under native Linux,
batch 16, which took about 9 hours. The best epoch by validation loss was the 56th.

**Test split** (9,440 images, single-scale, beam 4, `runs/default/test_metrics.json`):

| Metric | Value |
|---|---|
| Exact match | **76.0%** |
| Edit similarity (token level) | **0.977** |
| Output with balanced braces | 99.7% |

| Formula length (tokens) | Images | Exact match | Edit similarity |
|---|---|---|---|
| up to 30 | 1,657 | 85.8% | 0.982 |
| 31 to 60 | 4,437 | 80.1% | 0.983 |
| 61 to 100 | 2,693 | 69.3% | 0.977 |
| over 100 | 653 | 51.1% | 0.960 |

Both the prediction and the reference are normalized before comparing (see *Label
normalization*), so spellings that render the same, such as `\to` and `\rightarrow`, are
not counted as errors. Exact match is still strict about everything else: one wrong token
makes the whole formula wrong.

### Earlier runs

All scored the same way (normalized, single-scale, beam 4) on the same 9,440 test images:

| Run | Model | Training | Exact match | Edit similarity |
|---|---|---|---|---|
| `runs/default` (= `runs/nova2`) | 4.30M, normalized labels | 60 epochs, batch 16, GPU (Linux) | **76.0%** | **0.977** |
| `runs/nova1.5` | 2.05M, normalized labels | 60 epochs, batch 16, GPU (Linux), `--patience 0` | 72.6% | 0.974 |
| `runs/nova` | 2.05M | 58 epochs, batch 16, GPU (Linux), stopped early (`--patience 4`, best epoch 54) | 67.0% | 0.965 |
| `runs/proxima` | 2.05M | 10 epochs, batch 16, GPU (WSL2, ~1.7 GB of VRAM usable) | 59.6% | 0.956 |
| `runs/sigma/default` | 2.05M | 10 epochs, batch 32, CPU (native Windows) | 52.4% | 0.940 |

Under the original scoring (strict comparison, greedy decoding) `runs/sigma/default` scored
40.1%, `runs/proxima` 45.4% and `runs/nova` 51.6%.

Each step down the table changes mainly one thing, which splits the gain:

| From → to | What changed | Exact match |
|---|---|---|
| `sigma` → `proxima` | batch 32 → 16: twice the optimizer steps in the same 10 epochs | +7.2 points |
| `proxima` → `nova` | 10 → 58 epochs | +7.4 points |
| `nova` → `nova1.5` | normalized labels (and the full schedule, no early stop) | +5.6 points |
| `nova1.5` → `nova2` | larger model: encoder self-attention, 4 decoder layers, `d_model` 256 | +3.4 points |

The computing environment itself does not change the result, only how fast an epoch goes:
about 53 minutes on the CPU, 24 minutes in WSL2 and 5 minutes (9 for the larger model) under
native Linux. The larger model's lead over `nova1.5` grows with formula length, from 2.0
points up to 30 tokens to 7.0 points over 100 tokens, where context from the whole image
matters most.

**Beam search vs greedy** for `runs/default`: exact match 75.7% → 76.0%, edit similarity
0.9765 → 0.9773. Small, since the model is rarely unsure between readings; for `runs/nova`
it was 66.4% → 67.0%.

**Multi-scale vs single-scale** for `runs/default` on the first 400 test images: exact match
78.8% → 76.8%. Dataset images are already at the training scale, so trying other scales can
only pick a wrong but confident reading. Multi-scale is for images of unknown size such as
screenshots, which is why `predict` and the backend use it. (For the older 2.05M model it
helped even on dataset images: 36.3% → 42.3%.)

**Images rendered outside the dataset**: 5 formulas drawn with matplotlib in 4 renderings
(`runs/default/demo`, ground truth in `truth.json`), beam 4. Each cell gives exact matches
and edit similarity; "near" counts readings at most 2 tokens off.

| Rendering | Single-scale | Multi-scale |
|---|---|---|
| Computer Modern, 100 dpi | 0 of 5, 0.69 | 2 of 5 (3 near), 0.84 |
| Computer Modern, 300 dpi | 0 of 5, 0.08 | 0 of 5 (1 near), 0.33 |
| STIX and DejaVu Sans, 100 dpi | 0 of 10, 0.69 | 0 of 10, 0.73 |

These read far worse than the test split, and the larger model does no better here than
`runs/proxima` (multi-scale: 1 of 5 at 100 dpi, 1 of 5 at 300 dpi, 0 of 10 in other fonts,
edit similarity 0.91 / 0.35 / 0.76). Its gains are on images like the training data.
Exact matches on the 10 Computer Modern renders, multi-scale, beam 4, at 100 / 300 dpi:

| Run | Test exact match | 100 dpi | 300 dpi |
|---|---|---|---|
| `runs/default` | 76.0% | 2 of 5 | 0 of 5 |
| `runs/nova1.5` | 72.6% | 0 of 5 | 2 of 5 |
| `runs/proxima` | 59.6% | 1 of 5 | 1 of 5 |
| `runs/sigma/default` | 52.4% | 2 of 5 | 2 of 5 |

The CPU-trained model, the weakest on the test split, reads the most of them. Five formulas
are too few to rank the runs, but they do show that a better test score does not carry over
to other renderers. No run reads any STIX or DejaVu Sans image exactly. Typical failures:

- matplotlib places and sizes superscripts differently from LaTeX, so `2` often comes out
  as `1` (`n^{1}`, `x^{1}`, `c^{1}`), and `\pi` is read as `\tau`.
- At 300 dpi the glyphs are about 3× the training size. Single-scale readings are nonsense,
  and some wrong scales produce a confident, empty `\begin{array}` that multi-scale picks.
- In STIX and DejaVu Sans letters are confused (`\chi` for `x`, `\Theta` for `e`), though the
  formula structure is usually right.

Training with formulas rendered in other fonts and by other renderers would be the way to
close this gap; the current augmentation only varies scale, stroke strength, placement and
noise.

## Limitations

- It was trained on printed formulas in the dataset's LaTeX style (Computer Modern) only.
  Handwriting is out of scope, and other fonts read clearly worse: letters get confused,
  though the formula structure is usually right.
- Prediction reads every image at 10 scales. On a laptop CPU that takes about 2 s per image
  (median; up to 11 s for long formulas), on the GPU about 1 s.
- It expects one formula per image, not a page of text.
- Decoding can produce invalid LaTeX, such as unbalanced braces, which will not render.
