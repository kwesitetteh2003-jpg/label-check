# Label Check

Label Check helps a neighborhood pharmacist or family caregiver in Accra check a medicine box or prescription label before handing it out or taking a dose. It photographs the label, reads it with **QVAC VisionPsy2 running entirely on the device**, and puts each extracted field next to the exact crop it came from so a person can confirm or correct it. When the expiry date is too blurred to read, Label Check refuses to guess and asks for a retake.

Built for the **VisionPsy Hackathon: Build Agents That See** (QVAC / Tether), Everyday Apps track.  
**Demo Video:** _[YouTube link — to be added before DoraHacks submission]_  
**Reproduce tests:** `pytest -m "not model"` (11 fast unit/API tests) or `pytest` (all 13 tests including live CPU VisionPsy2-490M inference).

> Prototype only. All labels in this repo are fictional samples with no personal data. Not for clinical use.

## What VisionPsy2 does

- Model: [`qvac/VisionPsy2-490M`](https://huggingface.co/qvac/VisionPsy2-490M) (Apache 2.0), loaded with Hugging Face Transformers as `Qwen3_5ForConditionalGeneration`.
- It transcribes every printed line of the label. The prompt asks it to write `[unreadable]` where text is too blurred to read.
- Prompt (image first, `enable_thinking=False`, greedy decoding):

  > Transcribe every line of text printed on this medicine label, one line per line, exactly as printed. If any text is too blurred to read, write [unreadable] in its place.

- A deterministic parser turns that transcription into drug name, strength, expiry date, dosage and batch. It never adds text the model did not write.

Supporting tools, which do not supply any field values:

- **OpenCV / Pillow**: contrast-normalised sharpness (edge strength), glare-streak detection and lighting check, overall and per crop.
- **Tesseract** word boxes: used only to locate where the EXP / Expiry, Dosage / Directions and strength lines are, so the app can draw region boxes and cut the crops shown beside each field.

A field is marked **Unreadable — Retake Photo** when VisionPsy2 says it is unreadable, or when its crop is too blurred (edge strength below the calibrated threshold) even if the model returned a guess. Sign-off stays blocked until every field is confirmed or corrected by a person.

## Setup

Tested on Linux, CPU only (8 vCPU Intel Xeon, 15 GB RAM), Python 3.13.

```bash
# Tesseract is a system package used only for locating regions
sudo apt-get install -y tesseract-ocr

python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The first run downloads `qvac/VisionPsy2-490M` (about 1 GB) from Hugging Face.

## Run

```bash
uvicorn labelcheck.server:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. Click one of the three sample labels or upload a photo. The model is preloaded at startup. On this CPU, VisionPsy2 takes about 5–8 seconds per label.

## Reproduce the results

```bash
python scripts/run_samples.py     # writes results/sample_runs.json with the raw model output
python -m pytest -q               # includes real-model tests
```

See [RESULTS.md](RESULTS.md) for the expected answer, the raw VisionPsy2 answer and the final app result for each sample.

## Project layout

```
labelcheck/model.py      VisionPsy2 loading and transcription
labelcheck/quality.py    sharpness / glare checks and region crops
labelcheck/extract.py    transcription parser and per-field decisions
labelcheck/pipeline.py   end-to-end analysis
labelcheck/review.py     confirm / correct / sign-off rules
labelcheck/server.py     FastAPI app and API
static/                  web UI
samples/                 three fictional sample photos
tools/make_samples.py    regenerates the sample photos
scripts/run_samples.py   runs all samples and saves raw outputs
results/sample_runs.json saved outputs from the real model
tests/                   pytest suite
```

## API

- `GET /api/health`
- `GET /api/samples`
- `POST /api/analyze` with form field `sample` (`amoxicillin`, `metformin`, `tricky`) or an uploaded `file`
- `POST /api/review/confirm`, `POST /api/review/correct`, `POST /api/review/signoff`

## Created by

**Rufus Worlanyo Gagakuma** — web developer and IT student at Ghana Communication Technology University (GCTU) in Accra, Ghana, and founder of [Trade Jotter](https://tradejotter.app), a trading journal for MetaTrader 5. Rufus designed and built Label Check as a solo entrant, focusing on practical tools for real people in Ghana and beyond.

## License

MIT. VisionPsy2 weights are Apache 2.0 and are downloaded separately, not bundled.
