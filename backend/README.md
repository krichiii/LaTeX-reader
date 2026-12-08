# LaTeX OCR backend

A Flask API that serves the trained formula reader: an image of a printed formula goes
in, and LaTeX and Markdown come out. It is meant to be called by the frontend.

The model code is not copied here. The backend imports `latex_ocr` from `../training`
and loads the GPU-trained run `training/runs/default`.

## Run

Use the Python 3.12 environment, which already has Flask and TensorFlow:

```
cd backend
C:/Users/krichi/lab-space-win/py3.12/Scripts/python.exe app.py
```

The server listens on `http://127.0.0.1:5000` and loads the model at startup, which
takes about 10 seconds. Options:

| Option | Default | |
|---|---|---|
| `--host` | `127.0.0.1` | `0.0.0.0` makes it reachable from other devices |
| `--port` | `5000` | |
| `--run-dir` | `training/runs/default` | serve another training run |
| `--debug` | off | Flask debug mode |

`flask --app app run` works too.

**The GPU is not needed to serve the model.** "GPU-trained" only describes how the
weights were made. On native Windows TensorFlow runs on the CPU, and a prediction takes
about 2 s (median; up to 11 s for long formulas, because every image is read at 10 scales
with beam search). `multi_scale: false` is about 10× faster. To predict on the GPU (about
1 s per image), run the backend under Linux or inside WSL with the venv activated
(`source ~/venvs/data/bin/activate`). Flask is not installed in that venv yet
(`pip install flask`). `GET /api/model` reports which device is in use.

### Docker

`compose.yaml` in `kurs/` runs the backend and the frontend together:

```
cd kurs
docker compose up --build        # then open http://localhost:8080
```

- `backend/Dockerfile` builds from `kurs/`, because it needs `training/latex_ocr`. It copies
  only the model code and `training/runs/default`, never the dataset
  (`backend/Dockerfile.dockerignore`). The image is about 3.4 GB, mostly TensorFlow.
- The backend runs on the CPU under gunicorn, with one worker so the model is loaded once.
  It reports healthy once `/api/health` answers, about 10 s after start. The CUDA warnings
  in its log are expected.
- The frontend container is nginx. It serves the page on port 8080 and forwards `/api` to
  the backend, so the page and the API share one origin.
- The API is also published at `http://127.0.0.1:5000` for direct calls.
- To serve another run, mount it and set `LATEX_OCR_RUN_DIR` (commented example in
  `compose.yaml`). The settings below work as environment variables there too.

### Settings

These environment variables override the defaults in `config.py`:

| Variable | Default | |
|---|---|---|
| `LATEX_OCR_RUN_DIR` | `training/runs/default` | model folder |
| `LATEX_OCR_CORS_ORIGINS` | `*` | allowed frontend origins, comma separated, e.g. `http://localhost:5173` |
| `LATEX_OCR_MAX_UPLOAD_MB` | `10` | larger requests get 413 |
| `LATEX_OCR_MAX_IMAGE_PIXELS` | `25000000` | larger images get 413 |
| `LATEX_OCR_MAX_BATCH` | `16` | images per batch request |

## API

Every response is JSON, including errors. All endpoints are under `/api`.

### `POST /api/predict`

Reads one image. Send it either way:

- **multipart/form-data**: a file field `image`, plus an optional field `multi_scale`.
- **JSON**: `{"image": "<base64>", "multi_scale": true}`. The base64 string may be a data
  URL (`data:image/png;base64,...`), as returned by `FileReader.readAsDataURL` or
  `canvas.toDataURL`, which is handy for pasted screenshots.

`multi_scale` defaults to `true`, which reads the image at 10 scales and keeps the most
confident result. This handles formulas of any size. `false` is faster but only suits
images whose glyphs are at the dataset's size.

```json
{
  "latex": "e^{i\\pi}+1=0",
  "markdown": "$$\ne^{i\\pi}+1=0\n$$",
  "markdown_inline": "$e^{i\\pi}+1=0$",
  "confidence": 0.8887,
  "complete": true,
  "balanced": true,
  "multi_scale": true,
  "elapsed_ms": 209
}
```

| Field | Meaning |
|---|---|
| `latex` | the formula, without delimiters |
| `markdown` / `markdown_inline` | the same formula wrapped as `$$...$$` or `$...$` |
| `confidence` | 0 to 1, the geometric mean of the probabilities of the chosen tokens; `null` when `complete` is false |
| `complete` | `false` when the model never ended the formula (usually runaway repetition), so the result is unreliable |
| `balanced` | `false` when `{` and `}` do not pair up; such LaTeX will not render |

Confidence is a rough signal, not a calibrated probability. With the older 2.05M model, on
the 27 demo images, every reading below 0.75 was wrong, but so were many above it.

Predictions are decoded with beam search (width 4) and normalized to the same LaTeX spelling
the model was trained on (see `training/README.md`), for example `\rightarrow` rather than
`\to`, and `{\cal L}` rather than `\mathcal{L}`.

### `POST /api/predict/batch`

Reads up to 16 images. Send the multipart file fields `images` (repeated), or JSON
`{"images": ["<base64>", ...], "multi_scale": true}`. One bad image does not fail the
request; its entry has `ok: false` and an `error`:

```json
{
  "results": [
    {"index": 0, "filename": "a.png", "ok": true, "latex": "E=mc^{2}", "...": "..."},
    {"index": 1, "filename": "b.png", "ok": false,
     "error": {"code": "no_content", "message": "the image is blank, there is no formula to read"}}
  ]
}
```

`filename` is `null` for JSON requests.

### `GET /api/model`

Describes the loaded model: run name, parameter count, architecture, test metrics,
device and load time.

### `GET /api/health`

`{"status": "ok", "model_loaded": true}`. The server only starts listening once the
model is loaded.

### Errors

```json
{"error": {"code": "no_content", "message": "the image is blank, there is no formula to read"}}
```

| Status | `code` | When |
|---|---|---|
| 400 | `no_image` | no `image` field or key, or an empty batch |
| 400 | `invalid_image` | not a readable image, or invalid base64 |
| 400 | `invalid_json` | the JSON body is not an object |
| 400 | `invalid_option` | `multi_scale` is not true or false |
| 400 | `too_many_images` | the batch is over the limit |
| 413 | `upload_too_large` | the request is over 10 MB |
| 413 | `image_too_large` | the image is over 25 megapixels |
| 422 | `no_content` | the image is blank |
| 404 / 405 | `not_found` / `method_not_allowed` | wrong URL or method |
| 500 | `internal_error` | anything else; the server log has the traceback |

### Example calls

```
curl -F "image=@formula.png" http://127.0.0.1:5000/api/predict
curl -F "images=@a.png" -F "images=@b.png" http://127.0.0.1:5000/api/predict/batch
```

```js
const form = new FormData();
form.append("image", file);  // a File from <input type="file"> or a drop event
const response = await fetch("http://127.0.0.1:5000/api/predict", { method: "POST", body: form });
const result = await response.json();
if (!response.ok) throw new Error(result.error.message);
console.log(result.latex);
```

## Tests

```
C:/Users/krichi/lab-space-win/py3.12/Scripts/python.exe -m unittest tests.test_api
```

There are 28 tests. Most use a stand-in for the model and take under a second. Five
load the real model and read demo images from `training/runs/default/demo/images`. Set
`LATEX_OCR_SKIP_MODEL_TESTS=1` to skip those five.

## Files

| File | |
|---|---|
| `app.py` | app factory, JSON error handling, CORS, command line |
| `routes.py` | the `/api` endpoints and upload parsing |
| `ocr_service.py` | loads the run and reads images; the only part that touches TensorFlow |
| `config.py` | settings and their environment variables |

## Which model

`training/runs/default` holds the current model. Scores are on the 9,440-image test split,
normalized, single-scale, beam 4:

| Run | Model | Test exact match | Test edit similarity |
|---|---|---|---|
| `training/runs/default` (served) | 4.30M, 60 epochs on the GPU (copy of `nova2`) | **76.0%** | **0.977** |
| `training/runs/nova1.5` | 2.05M, normalized labels, 60 epochs on the GPU | 72.6% | 0.974 |
| `training/runs/nova` | 2.05M, 58 epochs on the GPU | 67.0% | 0.965 |
| `training/runs/proxima` | 2.05M, 10 epochs on the GPU in WSL2 (the previous `default`) | 59.6% | 0.956 |
| `training/runs/sigma/default` | 2.05M, 10 epochs on the CPU | 52.4% | 0.940 |

Any of them can be served with `--run-dir` or `LATEX_OCR_RUN_DIR`.

The new model is about twice the size, so CPU predictions are slightly slower (median 1.9 s
against 1.6 s for `proxima`). Its lead is on images like the dataset's: on the 20 formulas
rendered with matplotlib in `training/runs/default/demo` both read about equally badly
(2 exact for the new model, 2 for `proxima`; see `training/README.md`), so for real
screenshots the two are closer than the table suggests.
