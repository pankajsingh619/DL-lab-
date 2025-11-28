# ------------------------------------------------------------
# Experiment: Object Detection (R-CNN, Fast R-CNN, Faster R-CNN)
# Author: Avaneesh Kumar Verma | UPES Dehradun
# ------------------------------------------------------------

import os, sys, time, random, math, json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torchvision
import selectivesearch
import matplotlib.pyplot as plt
from torchvision import transforms, models
from torchvision.ops import roi_pool, nms
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

# ===========================
# 🔧 USER CONFIGURATION
# ===========================
# 🔹 Change this path only to your dataset folder (where df.csv and images/ exist)
DATASET_PATH = r"C:\Users\avane\Downloads\archive"

# You don’t need to change anything else below.
# ===========================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
print(f"\n✅ Device Detected: {DEVICE}")

CSV_PATH = Path(DATASET_PATH) / "df.csv"
IMAGES_DIR = Path(DATASET_PATH) / "images"

if not CSV_PATH.exists() or not IMAGES_DIR.exists():
    raise FileNotFoundError("❌ Dataset structure invalid. Make sure 'df.csv' and 'images/' exist.")

# ===========================
# Dataset Preparation
# ===========================
df = pd.read_csv(CSV_PATH)
required_cols = ['ImageID','LabelName','XMin','YMin','XMax','YMax']
for c in required_cols:
    if c not in df.columns:
        raise ValueError(f"CSV missing required column: {c}")

image_ids = df['ImageID'].unique().tolist()
print(f"📊 Total images in dataset: {len(image_ids)}")

# Mapping of images to annotations
image_to_ann = {
    img_id: {
        'boxes': df[df['ImageID']==img_id][['XMin','YMin','XMax','YMax']].values.astype(float),
        'labels': df[df['ImageID']==img_id]['LabelName'].values.tolist()
    }
    for img_id in image_ids
}

# Label mapping
all_labels = sorted(df['LabelName'].unique().tolist())
label2idx = {l:i for i,l in enumerate(all_labels)}
if 'background' not in label2idx:
    label2idx['background'] = len(label2idx)
idx2label = {v:k for k,v in label2idx.items()}
print(f"🧩 Class Mapping: {label2idx}")

# ===========================
# Utility Functions
# ===========================
def show_image_with_boxes(img, boxes, labels=None, title=None):
    img_disp = img.copy()
    for i, box in enumerate(boxes):
        x1,y1,x2,y2 = map(int, box)
        cv2.rectangle(img_disp, (x1,y1),(x2,y2),(0,255,0),2)
        if labels:
            cv2.putText(img_disp, str(labels[i]), (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)
    plt.figure(figsize=(8,6))
    plt.imshow(cv2.cvtColor(img_disp, cv2.COLOR_BGR2RGB))
    if title: plt.title(title)
    plt.axis("off")
    plt.show()

def iou(boxA, boxB, eps=1e-9):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0,xB-xA)*max(0,yB-yA)
    areaA = max(0,(boxA[2]-boxA[0])*(boxA[3]-boxA[1]))
    areaB = max(0,(boxB[2]-boxB[0])*(boxB[3]-boxB[1]))
    return inter / (areaA + areaB - inter + eps)

def extract_candidates(img, max_proposals=200):
    try:
        _, regions = selectivesearch.selective_search(img, scale=200, sigma=0.8, min_size=100)
    except Exception as e:
        regions = []
    candidates = []
    seen = set()
    for r in regions:
        if 'rect' not in r: continue
        x,y,w,h = r['rect']
        if w<=0 or h<=0: continue
        key = (x,y,w,h)
        if key in seen: continue
        seen.add(key)
        candidates.append([x,y,w,h])
        if len(candidates) >= max_proposals:
            break
    return candidates

# ===========================
# Step 1: R-CNN Implementation
# ===========================
print("\n🧠 Building R-CNN Dataset (Selective Search + IoU)...")
FPATHS, CLSS, ROIS, DELTAS = [], [], [], []
MAX_IMAGES = min(100, len(image_ids))  # adjust sample size for demo speed

for img_id in tqdm(image_ids[:MAX_IMAGES]):
    img_path = None
    for ext in ['.jpg','.jpeg','.png']:
        p = IMAGES_DIR / f"{img_id}{ext}"
        if p.exists(): img_path = str(p); break
    if img_path is None: continue

    img = cv2.imread(img_path)[..., ::-1]
    H,W,_ = img.shape
    ann = image_to_ann[img_id]
    gtbbs = (ann['boxes'] * np.array([W,H,W,H])).astype(int).tolist()
    labels = ann['labels']

    proposals = extract_candidates(img)
    if not proposals: continue
    rois, deltas, clss = [], [], []
    for (x,y,w,h) in proposals:
        cand = [x,y,x+w,y+h]
        ious = [iou(cand, gt) for gt in gtbbs]
        best = np.argmax(ious)
        best_iou = ious[best]
        _x,_y,_X,_Y = gtbbs[best]
        if best_iou > 0.3:
            cls_label = labels[best]
        else:
            cls_label = 'background'
        delta = np.array([_x-x, _y-y, _X-(x+w), _Y-(y+h)]) / np.array([W,H,W,H])
        rois.append(cand)
        deltas.append(delta)
        clss.append(cls_label)
    FPATHS.append(img_path)
    ROIS.append(rois)
    DELTAS.append(deltas)
    CLSS.append(clss)

print(f"✅ Prepared {len(FPATHS)} images for R-CNN training.")

# ===========================
# Step 2: R-CNN Model (VGG16 backbone)
# ===========================
print("\n⚙️ Training R-CNN Model...")
normalize = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

def preprocess_image(img):
    t = torch.tensor(img/255., dtype=torch.float32).permute(2,0,1)
    return normalize(t)

class RCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        vgg = models.vgg16(pretrained=True)
        vgg.classifier = nn.Sequential()
        for p in vgg.parameters(): p.requires_grad=False
        self.backbone = vgg
        self.cls = nn.Linear(25088, n_classes)
        self.reg = nn.Sequential(nn.Linear(25088,512), nn.ReLU(), nn.Linear(512,4), nn.Tanh())
        self.ce = nn.CrossEntropyLoss(); self.l1 = nn.L1Loss()
    def forward(self, x):
        feat = self.backbone(x)
        return self.cls(feat), self.reg(feat)

n_classes = len(label2idx)
rcnn = RCNN(n_classes).to(DEVICE)
optimizer = optim.SGD(rcnn.parameters(), lr=1e-3, momentum=0.9)

print("🧩 Training small R-CNN for demo (1 epoch)...")
for img_path, rois, clss, deltas in tqdm(zip(FPATHS, ROIS, CLSS, DELTAS), total=len(FPATHS)):
    img = cv2.imread(img_path)[..., ::-1]
    crops, labs, delt = [], [], []
    for (x1,y1,x2,y2), l, d in zip(rois[:10], clss[:10], deltas[:10]):
        crop = cv2.resize(img[y1:y2, x1:x2], (224,224))
        crops.append(preprocess_image(crop)[None])
        labs.append(label2idx.get(l, label2idx['background']))
        delt.append(d)
    if not crops: continue
    inputs = torch.cat(crops).to(DEVICE)
    labs = torch.tensor(labs).long().to(DEVICE)
    delt = torch.tensor(delt).float().to(DEVICE)
    optimizer.zero_grad()
    pred_cls, pred_d = rcnn(inputs)
    loss = rcnn.ce(pred_cls, labs) + 10 * rcnn.l1(pred_d, delt)
    loss.backward(); optimizer.step()
print("✅ R-CNN Training Complete.")
# ✅ Save R-CNN model
torch.save(rcnn.state_dict(), RESULTS_DIR / "rcnn_model.pth")
print("✅ Saved R-CNN model → results/rcnn_model.pth")

# ===========================
# Step 3: Fast R-CNN Concept
# ===========================
print("\n💡 Demonstrating Fast R-CNN (ROI Pooling)...")
img_demo = cv2.imread(FPATHS[0])[..., ::-1]
props = extract_candidates(img_demo)
fmap = torch.randn((1,512,math.ceil(img_demo.shape[0]/16),math.ceil(img_demo.shape[1]/16)))
rois = torch.tensor([[0,*[x,y,x+w,y+h]] for x,y,w,h in props[:5]]).float()
pooled = roi_pool(fmap, rois, output_size=(7,7), spatial_scale=1.0/16)
print("ROI pooled shape:", pooled.shape)
show_image_with_boxes(img_demo, [(x,y,x+w,y+h) for x,y,w,h in props[:5]], title="Fast R-CNN Region Proposals")

# ===========================
# Step 4: Faster R-CNN Fine-Tuning
# ===========================
print("\n🚀 Fine-tuning Faster R-CNN (torchvision)...")
torch_dataset = []
for img_id in image_ids[:100]:
    img_path = None
    for ext in ['.jpg','.jpeg','.png']:
        p = IMAGES_DIR / f"{img_id}{ext}"
        if p.exists(): img_path = str(p); break
    if img_path is None: continue
    ann = image_to_ann.get(img_id)
    if not ann: continue
    img_cv = cv2.imread(img_path)
    H,W = img_cv.shape[:2]
    boxes = (ann['boxes'] * np.array([W,H,W,H])).astype(np.float32).tolist()
    labels = [label2idx.get(l, label2idx['background']) for l in ann['labels']]
    target = {"boxes": torch.tensor(boxes), "labels": torch.tensor(labels)}
    torch_dataset.append((img_path, target))

class FRCNNDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        path, target = self.data[i]
        img = Image.open(path).convert("RGB")
        return transforms.ToTensor()(img), target

train_loader = DataLoader(FRCNNDataset(torch_dataset), batch_size=2, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
in_feat = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_feat, len(label2idx))
model.to(DEVICE)

optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0025, momentum=0.9)
model.train()
for epoch in range(1):
    total_loss=0
    for imgs, targets in tqdm(train_loader, desc=f"Faster R-CNN Training"):
        imgs = [i.to(DEVICE) for i in imgs]
        tgts = [{k:v.to(DEVICE) for k,v in t.items()} for t in targets]
        loss_dict = model(imgs, tgts)
        loss = sum(loss_dict.values())
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} | Avg Loss: {total_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), RESULTS_DIR/"fasterrcnn_final.pth")
print("✅ Saved Faster R-CNN model → results/fasterrcnn_final.pth")

# ===========================
# Step 5: Demo Detection
# ===========================
sample_img = FPATHS[0]
img = Image.open(sample_img).convert("RGB")
model.eval()
with torch.no_grad():
    preds = model([transforms.ToTensor()(img).to(DEVICE)])[0]
boxes, scores, labels = preds['boxes'].cpu().numpy(), preds['scores'].cpu().numpy(), preds['labels'].cpu().numpy()
keep = scores>0.5
show_image_with_boxes(np.array(img)[...,::-1], boxes[keep], [idx2label[int(l)] for l in labels[keep]], title="Faster R-CNN Detections")

print("\n🎉 Experiment complete! Models & results saved in 'results/' folder.")
