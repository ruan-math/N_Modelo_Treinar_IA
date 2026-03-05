# Notebook — Treinamento + Validação (mAP@0.5) + Inferência em Vídeo (PyTorch + Faster R-CNN)

Abaixo está uma versão **100% executável** (sem *placeholders*) do seu notebook, mantendo a ideia original:
- Dataset no formato **YOLO** (`class x_center y_center w h`, normalizado)
- **Augmentations** com Albumentations
- Treino/Validação com **mAP@0.5**
- Inferência em **vídeo** com desenho das *bounding boxes*

> ✅ **Grande mudança**: em vez de `YourCustomModel` + `custom_loss` (que estavam faltando), usamos um detector pronto e robusto do `torchvision`: **Faster R-CNN**.  
> Ele já traz a *loss* completa (classificação + regressão), então o treino fica correto e bem mais simples.

---

## 0) Pré-requisitos do dataset

Estrutura esperada:

```
dataset/
  Train/
    imagem/
      *.jpg
    label/
      *.txt
  Val/
    imagem/
      *.jpg
    label/
      *.txt
  Test/
    imagem/
      *.jpg
    label/
      *.txt
```

Cada `label/*.txt` no formato YOLO:

```
<class_id> <x_center> <y_center> <width> <height>
```

- Todos os valores (exceto class_id) são **normalizados** em 0–1.

---

## 1) [CÉLULA] Instalação de dependências

```bash
pip install -U torch torchvision
pip install -U albumentations opencv-python pillow numpy
```

---

## 2) [CÉLULA] Imports + utilidades

```python
import os
import glob
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

import cv2
```

---

## 3) [CÉLULA] Configuração

```python
@dataclass
class Config:
    # Dataset
    train_dir: str = "dataset/Train"
    val_dir: str = "dataset/Val"
    test_dir: str = "dataset/Test"

    # Imagem
    img_size: int = 512   # resize para treino/val/infer
    batch_size: int = 4

    # Classes (NÃO inclui background)
    # Ex.: se você tem 5 classes (0..4), coloque num_classes=5
    num_classes: int = 5

    # Treino
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_epochs: int = 20

    # Avaliação / inferência
    iou_threshold: float = 0.5
    score_threshold: float = 0.4

cfg = Config()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
```

---

## 4) [CÉLULA] Dataset YOLO → Faster R-CNN (boxes em pixels)

Este dataset:
- Pareia imagem/label pelo **mesmo nome base** (evita bug de ordering do `glob`)
- Faz resize para `img_size x img_size`
- Converte YOLO (normalizado) → `pascal_voc` em pixels (`x_min, y_min, x_max, y_max`)
- Retorna no formato esperado pelo `torchvision detection`

```python
def _list_samples(root_dir: str) -> List[Tuple[str, str]]:
    img_dir = os.path.join(root_dir, "imagem")
    lbl_dir = os.path.join(root_dir, "label")

    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    samples = []
    for img_path in img_paths:
        base = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(lbl_dir, base + ".txt")
        if os.path.exists(label_path):
            samples.append((img_path, label_path))
    return samples


class YOLODetectionDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        img_size: int,
        transforms: Optional[A.Compose] = None
    ):
        self.root_dir = root_dir
        self.img_size = img_size
        self.transforms = transforms
        self.samples = _list_samples(root_dir)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_yolo_label(self, label_path: str) -> Tuple[np.ndarray, np.ndarray]:
        # Retorna:
        #   - boxes_xyxy (N,4) em pixels na imagem RESIZED (img_size x img_size)
        #   - labels (N,) int64 (classe do dataset: 0..K-1)
        boxes = []
        labels = []
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                class_id, x_c, y_c, w, h = map(float, line.split())
                class_id = int(class_id)

                # YOLO normalizado -> pixels no tamanho final (img_size)
                x_c *= self.img_size
                y_c *= self.img_size
                w   *= self.img_size
                h   *= self.img_size

                x1 = x_c - w / 2
                y1 = y_c - h / 2
                x2 = x_c + w / 2
                y2 = y_c + h / 2

                # Clamp
                x1 = max(0.0, min(float(self.img_size - 1), x1))
                y1 = max(0.0, min(float(self.img_size - 1), y1))
                x2 = max(0.0, min(float(self.img_size - 1), x2))
                y2 = max(0.0, min(float(self.img_size - 1), y2))

                # Ignora bbox degenerada
                if (x2 - x1) < 1 or (y2 - y1) < 1:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(class_id)

        if len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)

    def __getitem__(self, idx: int):
        img_path, label_path = self.samples[idx]

        # PIL -> numpy (RGB)
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.img_size, self.img_size))
        image = np.array(img)

        boxes, labels = self._read_yolo_label(label_path)

        if self.transforms is not None:
            augmented = self.transforms(image=image, bboxes=boxes, class_labels=labels)
            image = augmented["image"]
            boxes = np.array(augmented["bboxes"], dtype=np.float32)
            labels = np.array(augmented["class_labels"], dtype=np.int64)
        else:
            image = ToTensorV2()(image=image)["image"]

        # Target no formato do torchvision detection
        target = {}
        target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)

        # IMPORTANTE: no FasterRCNN, label 0 é background.
        # Então somamos +1 nas classes do dataset (0..K-1) -> (1..K)
        target["labels"] = torch.as_tensor(labels + 1, dtype=torch.int64)

        target["image_id"] = torch.tensor([idx], dtype=torch.int64)
        target["iscrowd"] = torch.zeros((len(labels),), dtype=torch.int64)

        if len(boxes) > 0:
            area = (target["boxes"][:, 3] - target["boxes"][:, 1]) * (target["boxes"][:, 2] - target["boxes"][:, 0])
            target["area"] = area
        else:
            target["area"] = torch.zeros((0,), dtype=torch.float32)

        return image, target
```

---

## 5) [CÉLULA] Augmentations + Dataloaders (com collate_fn)

```python
def get_train_transforms(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.ShiftScaleRotate(
                shift_limit=0.02, scale_limit=0.1, rotate_limit=15,
                p=0.6, border_mode=cv2.BORDER_CONSTANT
            ),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.MotionBlur(p=0.15),
            A.Resize(img_size, img_size),
            A.Normalize(),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"])
    )

def get_eval_transforms(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"])
    )

def collate_fn(batch):
    return tuple(zip(*batch))

train_ds = YOLODetectionDataset(cfg.train_dir, cfg.img_size, transforms=get_train_transforms(cfg.img_size))
val_ds   = YOLODetectionDataset(cfg.val_dir,   cfg.img_size, transforms=get_eval_transforms(cfg.img_size))
test_ds  = YOLODetectionDataset(cfg.test_dir,  cfg.img_size, transforms=get_eval_transforms(cfg.img_size))

train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

print("Train:", len(train_ds), "Val:", len(val_ds), "Test:", len(test_ds))
```

---

## 6) [CÉLULA] Modelo (Faster R-CNN) — offline (sem baixar pesos)

> Se você estiver num ambiente com internet e quiser usar pesos pré-treinados, troque `weights=None` por `weights="DEFAULT"`.

```python
def build_model(num_classes: int) -> torch.nn.Module:
    # num_classes: número de classes do seu dataset (sem background)
    # O FasterRCNN precisa de (K + 1) incluindo background.
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)  # + background

    return model

model = build_model(cfg.num_classes).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
```

---

## 7) [CÉLULA] Métricas: IoU + mAP@0.5 (por classe, com matching 1–1)

A saída do Faster R-CNN é:
- `boxes` em **pixels** (xyxy)
- `labels` (inclui background=0; o modelo geralmente não retorna 0)
- `scores`

Aqui implementamos mAP VOC-like a IoU 0.5:
- ordena previsões por score
- faz matching 1–1 com as GTs
- calcula AP por classe e faz média

```python
def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter = inter_w * inter_h

    area_a = max(0.0, (a[2] - a[0])) * max(0.0, (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))

    union = area_a + area_b - inter + 1e-9
    return float(inter / union)

def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    precisions = np.maximum.accumulate(precisions[::-1])[::-1]
    return float(np.trapz(precisions, recalls))

@torch.no_grad()
def evaluate_map50(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    iou_thr: float = 0.5,
    score_thr: float = 0.0
) -> float:
    model.eval()

    dets_by_class = {c: [] for c in range(1, num_classes + 1)}
    gts_by_class  = {c: {} for c in range(1, num_classes + 1)}

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            image_id = int(tgt["image_id"].item())

            gt_boxes = tgt["boxes"].cpu().numpy()
            gt_labels = tgt["labels"].cpu().numpy()  # 1..K

            for c in range(1, num_classes + 1):
                mask = (gt_labels == c)
                boxes_c = gt_boxes[mask]
                gts_by_class[c][image_id] = {
                    "boxes": boxes_c,
                    "matched": np.zeros((len(boxes_c),), dtype=bool)
                }

            pred_boxes = out["boxes"].cpu().numpy()
            pred_labels = out["labels"].cpu().numpy()
            pred_scores = out["scores"].cpu().numpy()

            keep = pred_scores >= score_thr
            pred_boxes = pred_boxes[keep]
            pred_labels = pred_labels[keep]
            pred_scores = pred_scores[keep]

            for box, lab, sc in zip(pred_boxes, pred_labels, pred_scores):
                lab = int(lab)
                if 1 <= lab <= num_classes:
                    dets_by_class[lab].append((float(sc), image_id, box))

    aps = []
    for c in range(1, num_classes + 1):
        if len(gts_by_class[c]) == 0:
            continue

        detections = dets_by_class[c]
        detections.sort(key=lambda x: x[0], reverse=True)

        tp = np.zeros((len(detections),), dtype=np.float32)
        fp = np.zeros((len(detections),), dtype=np.float32)

        total_gts = sum(len(v["boxes"]) for v in gts_by_class[c].values())

        for i, (_, image_id, box) in enumerate(detections):
            if image_id not in gts_by_class[c]:
                fp[i] = 1.0
                continue

            gt_entry = gts_by_class[c][image_id]
            gt_boxes = gt_entry["boxes"]
            matched = gt_entry["matched"]

            best_iou = 0.0
            best_j = -1
            for j, gt_box in enumerate(gt_boxes):
                if matched[j]:
                    continue
                iou = box_iou_xyxy(box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j

            if best_iou >= iou_thr and best_j >= 0:
                tp[i] = 1.0
                matched[best_j] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)

        recalls = tp_cum / (total_gts + 1e-9)
        precisions = tp_cum / (tp_cum + fp_cum + 1e-9)

        aps.append(average_precision(recalls, precisions))

    return float(np.mean(aps)) if len(aps) else 0.0
```

---

## 8) [CÉLULA] Treinamento + Validação + Checkpoint (melhor mAP)

```python
def save_checkpoint(model: torch.nn.Module, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[OK] Salvo: {path}")

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad(set_to_none=True)
        losses.backward()
        optimizer.step()

        total_loss += float(losses.item())

    return total_loss / max(1, len(loader))

best_map = -1.0
best_path = "checkpoints/best_fasterrcnn_map50.pth"

for epoch in range(cfg.num_epochs):
    loss_epoch = train_one_epoch(model, train_loader, optimizer, device)
    map50 = evaluate_map50(
        model, val_loader, device,
        num_classes=cfg.num_classes,
        iou_thr=cfg.iou_threshold,
        score_thr=0.05
    )

    print(f"Epoch {epoch+1}/{cfg.num_epochs} | loss={loss_epoch:.4f} | mAP@0.5={map50:.4f}")

    if map50 > best_map:
        best_map = map50
        save_checkpoint(model, best_path)

print("Melhor mAP@0.5:", best_map)
```

---

## 9) [CÉLULA] Avaliar no Teste (mAP@0.5)

```python
model_test = build_model(cfg.num_classes).to(device)
model_test.load_state_dict(torch.load(best_path, map_location=device))
model_test.eval()

test_map50 = evaluate_map50(
    model_test, test_loader, device,
    num_classes=cfg.num_classes,
    iou_thr=cfg.iou_threshold,
    score_thr=0.05
)

print("TEST mAP@0.5:", test_map50)
```

---

## 10) [CÉLULA] Inferência em vídeo (desenhar caixas)

```python
def preprocess_frame_bgr(frame_bgr: np.ndarray, img_size: int) -> torch.Tensor:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    transform = A.Compose([A.Resize(img_size, img_size), A.Normalize(), ToTensorV2()])
    x = transform(image=frame_rgb)["image"]
    return x  # (C,H,W)

def draw_detections(frame_bgr: np.ndarray, detections: Dict[str, torch.Tensor], score_thr: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    boxes = detections["boxes"].cpu().numpy()
    labels = detections["labels"].cpu().numpy()
    scores = detections["scores"].cpu().numpy()

    for box, lab, sc in zip(boxes, labels, scores):
        if sc < score_thr:
            continue

        x1, y1, x2, y2 = box.astype(int).tolist()
        x1 = max(0, min(w-1, x1))
        y1 = max(0, min(h-1, y1))
        x2 = max(0, min(w-1, x2))
        y2 = max(0, min(h-1, y2))

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"class={int(lab-1)} conf={sc:.2f}"  # volta para id original do dataset (0..K-1)
        cv2.putText(frame_bgr, text, (x1, max(0, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return frame_bgr

def run_video_inference(
    weights_path: str,
    input_video_path: str,
    output_video_path: str,
    img_size: int,
    num_classes: int,
    score_thr: float,
    device: torch.device,
):
    model = build_model(num_classes).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não consegui abrir o vídeo: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_w, out_h = img_size, img_size

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (out_w, out_h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.resize(frame, (img_size, img_size))
        x = preprocess_frame_bgr(frame, img_size).to(device)

        with torch.no_grad():
            pred = model([x])[0]

        frame_out = draw_detections(frame, pred, score_thr)
        writer.write(frame_out)

    cap.release()
    writer.release()
    print(f"[OK] Vídeo salvo em: {output_video_path}")

# Exemplo:
# run_video_inference(
#     weights_path=best_path,
#     input_video_path="seu_video.mp4",
#     output_video_path="output_video.mp4",
#     img_size=cfg.img_size,
#     num_classes=cfg.num_classes,
#     score_thr=cfg.score_threshold,
#     device=device
# )
```

---

## Checklist (se algo der erro)

- **`len(train_ds) == 0`**: verifique caminhos `dataset/Train/imagem` e `dataset/Train/label`
- **Classes**: confira se seus `class_id` no label vão de `0` a `num_classes-1`
- **OOM na GPU**: reduza `batch_size` para 2 ou 1, ou `img_size` para 416/320
- **OpenCV**: `pip install opencv-python`

