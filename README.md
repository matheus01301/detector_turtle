# Tatu Bot (FSM + YOLO)

Bot em Python para detectar target (tatu), aproximar, atacar e confirmar kill com FSM robusta.

## Estrutura
- `main.py`: loop principal, hotkeys, FPS estável.
- `config.py`: configurações.
- `vision.py`: backends de visão (`yolo` e `hybrid`) + captura `mss`.
- `actions.py`: teclado/mouse (PyAutoGUI).
- `fsm.py`: estados `SEARCH`, `CONFIRM_TARGET`, `APPROACH`, `ENGAGE`, `CONFIRM_KILL`, `RECOVER`.
- `logs/`: `bot.log` e dumps de debug.

## Instalação
```bash
pip install pyautogui opencv-python numpy mss
```

## YOLO (recomendado)
1. Coloque o modelo ONNX em `assets/models/tatu_yolo.onnx`.
2. Rode:
```bash
python main.py
```

Se você só tiver `.pt` (Ultralytics), exporte para ONNX:
```bash
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('tatu.pt').export(format='onnx', imgsz=640)"
```
Depois mova o `.onnx` para `assets/models/tatu_yolo.onnx`.

## Hotkeys
- `F8`: pausa/retoma
- `F9`: overlay on/off
- `F10`: encerrar

## Calibração principal (`local_config.py`)
- `cfg.vision.backend = 'yolo'`
- `cfg.vision.yolo_model`
- `cfg.vision.yolo_conf_threshold`
- `cfg.vision.yolo_nms_threshold`
- `cfg.capture.monitor_index`
- `cfg.capture.region`

## Diagnóstico rápido
- Sem detecção: veja `logs/bot.log` (campo `det=0`) e ajuste `monitor_index`/modelo.
- Se detectar mas não matar: ajuste timeouts/retries da FSM em `cfg.fsm`.

## Pipeline de dataset (automatizado)
1. Capture imagens em `dataset_capture` com `capture_dataset.py`.
2. Anote apenas as imagens de `dataset_capture/images/tatu` e exporte os `.txt` YOLO para `dataset_capture/labels/tatu`.
3. Monte o dataset final:
```bash
python prepare_yolo_dataset.py --copy-empty
```
4. Treine e exporte ONNX:
```bash
pip install ultralytics
python train_export_yolo.py --data dataset/data.yaml --epochs 80 --imgsz 640 --batch 16
```
5. O modelo final será copiado para `assets/models/tatu_yolo.onnx`.
