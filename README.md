# Retail Shelf Analytics (YOLOv11n)

Detect products on shelf images and generate shelf analytics using YOLOv11n.

## Project Structure

```text
Retail-shelf-analytics/
├── backend/
│   ├── api/
│   │   └── app.py
│   └── cli/
│       ├── train.py
│       ├── predict.py
│       └── convert_to_yolo.py
├── src/
├── configs/
│   └── config.yaml
├── data/
│   └── retail_shelf/
├── ui/
│   └── shelf_analytics.html
├── runs/
├── outputs/
└── requirements.txt
```

## Quick Start

1. Create and activate a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Train model.

```bash
python backend/cli/train.py --epochs 20 --batch 4 --device cpu
```

4. Start web app.

```bash
python backend/api/app.py
```

Open: http://127.0.0.1:8000

## CLI Prediction

```bash
python backend/cli/predict.py --source shelf.jpg
python backend/cli/predict.py --source images/
python backend/cli/predict.py --source shelf.jpg --weights runs/train/weights/best.pt
```

## Dataset Conversion (Optional)

```bash
python backend/cli/convert_to_yolo.py \
  --coco_dir path/to/your_coco_dataset \
  --out_dir data/retail_shelf
```

## Config

Main settings are in `configs/config.yaml`.

## License

MIT
