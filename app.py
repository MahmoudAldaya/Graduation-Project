"""
app.py — Skin Cancer Classification Backend
Flask API that serves predictions from all 4 trained models.
"""

import io, os, base64, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import transforms, models
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from huggingface_hub import hf_hub_download

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_LABELS = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
CLASS_FULL   = [
    'Melanoma', 'Melanocytic Nevus', 'Basal Cell Carcinoma',
    'Actinic Keratosis', 'Benign Keratosis', 'Dermatofibroma', 'Vascular Lesion'
]
CLASS_DESC = [
    'A serious form of skin cancer that begins in melanocytes.',
    'A common benign mole, usually harmless.',
    'A common skin cancer that rarely spreads.',
    'A rough, scaly patch caused by years of sun exposure.',
    'A noncancerous skin growth similar to a wart.',
    'A common benign fibrous nodule of the skin.',
    'A rare benign tumor of blood or lymph vessels.',
]
NUM_CLASSES   = 7
DEVICE        = torch.device('cpu')
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
HF_REPO_ID    = "mahmouddaya/skin-cancer-models"

# ── Model definitions ─────────────────────────────────────────────────────────
def build_head(in_f):
    return nn.Sequential(
        nn.Linear(in_f,256), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(256,128),  nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(128, NUM_CLASSES),
    )

class SkinCancerModel(nn.Module):
    def __init__(self, backbone, classifier, name):
        super().__init__()
        self.backbone = backbone; self.classifier = classifier; self.name = name
    def forward(self, x): return self.classifier(self.backbone(x))

def build_resnet50():
    b = models.resnet50(weights=None); b.fc = nn.Identity()
    return SkinCancerModel(b, build_head(2048), 'ResNet50')

def build_vgg16():
    b = models.vgg16(weights=None)
    b.avgpool = nn.AdaptiveAvgPool2d((1,1)); b.classifier = nn.Flatten()
    return SkinCancerModel(b, build_head(512), 'VGG16')

def build_mobilenet_v2():
    b = models.mobilenet_v2(weights=None)
    in_f = b.classifier[1].in_features; b.classifier = nn.Identity()
    return SkinCancerModel(b, build_head(in_f), 'MobileNetV2')

def build_efficientnet_b0():
    b = models.efficientnet_b0(weights=None)
    in_f = b.classifier[1].in_features; b.classifier = nn.Identity()
    return SkinCancerModel(b, build_head(in_f), 'EfficientNetB0')

MODEL_REGISTRY = {
    'ResNet50':       ('ResNet50_best.pth',      build_resnet50),
    'VGG16':          ('VGG16_best.pth',          build_vgg16),
    'MobileNetV2':    ('MobileNetV2_best.pth',    build_mobilenet_v2),
    'EfficientNetB0': ('EfficientNetB0_best.pth', build_efficientnet_b0),
}

# ── Load models ───────────────────────────────────────────────────────────────
def load_models():
    loaded = {}
    for name, (weight_file, builder) in MODEL_REGISTRY.items():
        try:
            path  = hf_hub_download(repo_id=HF_REPO_ID, filename=weight_file, cache_dir='./model_cache')
            model = builder()
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model.eval()
            loaded[name] = model
            print(f'Loaded: {name}')
        except Exception as e:
            print(f'Skipping {name}: {e}')
    return loaded

print('Loading models...')
MODELS = load_models()

GRAD_CAM_LAYERS = {}
for name, model in MODELS.items():
    if name == 'ResNet50':
        GRAD_CAM_LAYERS[name] = model.backbone.layer4[-1]
    else:
        GRAD_CAM_LAYERS[name] = model.backbone.features[-1]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ── Grad-CAM ──────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, layer):
        self.model = model; self.grads = None; self.acts = None
        layer.register_forward_hook(lambda m,i,o: setattr(self,'acts',o.detach()))
        layer.register_full_backward_hook(lambda m,gi,go: setattr(self,'grads',go[0].detach()))

    def generate(self, tensor, cls_idx):
        out = self.model(tensor)
        self.model.zero_grad(); out[0, cls_idx].backward()
        w   = self.grads.mean(dim=(2,3), keepdim=True)
        cam = F.relu((w*self.acts).sum(dim=1).squeeze())
        cam = (cam-cam.min())/(cam.max()+1e-8)
        return cam.cpu().numpy()

def make_gradcam_b64(model, layer, tensor, orig_img, cls_idx):
    try:
        hmap = GradCAM(model, layer).generate(tensor, cls_idx)
        orig = np.array(orig_img.resize((224,224))) / 255.0
        over = np.clip(0.55*orig + 0.45*plt.cm.jet(hmap)[:,:,:3], 0, 1)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(orig); axes[0].set_title('Original', fontsize=10); axes[0].axis('off')
        axes[1].imshow(over); axes[1].set_title('Grad-CAM', fontsize=10); axes[1].axis('off')
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        plt.close(fig)
        return b64
    except Exception as e:
        print(f'GradCAM error: {e}')
        return None

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('../frontend', path)

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file  = request.files['image']
    image = Image.open(file.stream).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    results = []
    for name, model in MODELS.items():
        with torch.no_grad():
            probs = F.softmax(model(tensor), dim=1).squeeze().numpy()

        pi   = int(np.argmax(probs))
        pi2  = int(np.argsort(probs)[-2])
        conf = float(probs[pi]) * 100

        gradcam_b64 = make_gradcam_b64(
            model, GRAD_CAM_LAYERS[name], tensor, image, pi
        )

        results.append({
            'model':         name,
            'prediction':    CLASS_LABELS[pi],
            'full_name':     CLASS_FULL[pi],
            'description':   CLASS_DESC[pi],
            'confidence':    round(conf, 2),
            'second_guess':  CLASS_LABELS[pi2],
            'second_conf':   round(float(probs[pi2]) * 100, 2),
            'probabilities': {
                CLASS_LABELS[i]: round(float(probs[i]) * 100, 2)
                for i in range(NUM_CLASSES)
            },
            'gradcam': gradcam_b64,
        })

    # Consensus: most common prediction across models
    predictions = [r['prediction'] for r in results]
    consensus   = max(set(predictions), key=predictions.count)
    consensus_idx = CLASS_LABELS.index(consensus)

    return jsonify({
        'results':          results,
        'consensus':        consensus,
        'consensus_full':   CLASS_FULL[consensus_idx],
        'consensus_desc':   CLASS_DESC[consensus_idx],
        'models_loaded':    list(MODELS.keys()),
    })

@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({
        'status':        'running',
        'models_loaded': list(MODELS.keys()),
        'total_models':  len(MODELS),
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
