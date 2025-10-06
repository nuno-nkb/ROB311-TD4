import gradio as gr
import random
import time
from PIL import Image
import pickle
from skimage.feature import local_binary_pattern, hog
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

class miniXception(nn.Module):
    def __init__(self):
        super(miniXception, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        
        self.conv2 = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(8)

        self.block1 = self._make_residual_xception_block(8, 16)
        self.block2 = self._make_residual_xception_block(16, 32)
        self.block3 = self._make_residual_xception_block(32, 64)
        self.block4 = self._make_residual_xception_block(64, 128)

        self.conv3 = nn.Conv2d(128, 7, kernel_size=3, stride=1, padding=1)

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

    def _make_residual_xception_block(self, in_channels, out_channels):
        """Builds one Residual Xception-style block (depthwise separable convolutions)."""
        depthwise1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1,
                               groups=in_channels, bias=False)
        pointwise1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)

        depthwise2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1,
                               groups=out_channels, bias=False)
        pointwise2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, bias=False)

        block = nn.Sequential(
            depthwise1,
            pointwise1,
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            depthwise2,
            pointwise2,
            nn.BatchNorm2d(out_channels),

            nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        )

        shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        return nn.ModuleDict({'block': block, 'shortcut': shortcut})

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        for residual_block in [self.block1, self.block2, self.block3, self.block4]:
            residual = residual_block['shortcut'](x)
            out = residual_block['block'](x)
            x = out + residual

        x = self.conv3(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1) 
        return x  
    
cnn_model = miniXception()
cnn_model.load_state_dict(torch.load("cnn_model_weights.pth", map_location='cpu'))

def process_image(image):
    if hasattr(image, "name"):
        image = get_img_from_path(image)

    with open("knn_model.pkl", "rb") as f:
        knn_model = pickle.load(f)

    with open("svm_model.pkl", "rb") as f:
        svm_model = pickle.load(f)

    img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    face = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(face) > 0:
        (x, y, w, h) = face[0]

        face_crop = img[y:y+h, x:x+w]

        face_resized = cv2.resize(face_crop, (48, 48))

        radius = 3
        n_points = 8 * radius

        lbps = local_binary_pattern(face_resized, n_points, radius, 'default').ravel().reshape(1, -1)
        knn_pred = knn_model.predict(lbps)
        print(knn_pred)
  
        hog_out = hog(face_resized, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(1, 1), feature_vector=True).reshape(1, -1)
        svm_pred = svm_model.predict(hog_out)
        print(svm_pred)

        face_tensor = torch.tensor(face_resized, dtype=torch.float32)
        face_tensor = face_tensor.unsqueeze(0).unsqueeze(0)
        emotion_labels = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
        with torch.no_grad():
            cnn_pred = cnn_model(face_tensor)
            pred_index = torch.argmax(cnn_pred, dim=1).item()
            pred_label = emotion_labels[pred_index]

        return face_resized, f"KNN: {knn_pred}", f"SVM: {svm_pred}", f"CNN: {pred_label}"
    
    return None, "No face detected", "No face detected"

def get_img_from_path(file):
    img_path = file.name
    img = cv2.imread(img_path)
    return img


with gr.Blocks() as demo:
    with gr.Row():
        upload_btn = gr.UploadButton("📁 Upload Image", file_types=["image"])
        out_img = gr.Image(label="Cropped Face")
    with gr.Row():
        knn_out = gr.Textbox(label="KNN Prediction")
        svm_out = gr.Textbox(label="SVM Prediction")
        cnn_out = gr.Textbox(label="CNN Prediction")


    upload_btn.upload(process_image, upload_btn, [out_img, knn_out, svm_out, cnn_out])

with demo.route("Camera"):
    camera = gr.Image(sources="webcam", type="numpy", label="Take a photo")
    cam_out_img = gr.Image(label="Cropped Face")
    cam_knn_out = gr.Textbox(label="KNN Prediction")
    cam_svm_out = gr.Textbox(label="SVM Prediction")
    cam_cnn_out = gr.Textbox(label="CNN Prediction")

    camera.change(process_image, camera, [cam_out_img, cam_knn_out, cam_svm_out, cam_cnn_out])
    

demo.launch()
