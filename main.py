import torch
import torch.nn as nn
from torchvision import models, transforms
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io
import torch.nn.functional as F

app = FastAPI(title="Liver Fibrosis AI API")

# 1. تعريف بناء الموديل (لازم يكون نفس اللي دربنا عليه)
def get_model():
    model = models.densenet121(weights=None)
    num_ftrs = model.classifier.in_features
    
    # ده التعديل اللي يطابق الملفات اللي معاك (Linear -> ReLU -> Dropout -> Linear)
    model.classifier = nn.Sequential(
        nn.Linear(num_ftrs, 512), # الطبقة رقم 0
        nn.ReLU(),                # الطبقة رقم 1
        nn.Dropout(0.2),          # الطبقة رقم 2
        nn.Linear(512, 5)         # الطبقة رقم 3
    )
    return model

# 2. تحميل الـ 5 موديلات عند بدء التشغيل
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ensemble_models = []
model_paths = [f"weights/best_model_fold_{i}.pth" for i in range(1, 6)]

print("⏳ Loading Ensemble Models...")
for path in model_paths:
    m = get_model()
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    ensemble_models.append(m.to(device))
print("✅ Models Loaded Successfully!")

# 3. تجهيز الـ Transforms (نفس بتاعة الـ Validation)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # قراءة الصورة
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert('RGB')
    
    # تحويل الصورة لـ Tensor
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    
    # قائمة لتخزين احتمالات كل الموديلات مع الـ TTA
    final_probs = []

    with torch.no_grad():
        for model in ensemble_models:
            # تطبيق TTA (أصلية + مقلوبة أفقي + مقلوبة رأسي)
            out_orig = model(img_tensor)
            out_flip_h = model(torch.flip(img_tensor, [3]))
            out_flip_v = model(torch.flip(img_tensor, [2]))
            
            # حساب متوسط الـ Softmax للـ 3 زوايا للموديل الواحد
            m_probs = (F.softmax(out_orig, dim=1) + 
                       F.softmax(out_flip_h, dim=1) + 
                       F.softmax(out_flip_v, dim=1)) / 3.0
            final_probs.append(m_probs)

        # حساب المتوسط النهائي للـ 5 موديلات (Ensemble)
        ensemble_avg = torch.stack(final_probs).mean(dim=0)
        confidence, predicted = torch.max(ensemble_avg, 1)

    classes = ["F0 (Normal)", "F1", "F2", "F3", "F4 (Cirrhosis)"]
    
    return {
        "prediction": classes[predicted.item()],
        "confidence": f"{confidence.item() * 100:.2f}%",
        "status": "Success"
    }