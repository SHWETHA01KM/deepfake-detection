from flask import Flask, render_template, request
import torch
import torchvision
from torchvision import transforms, models
from torch.utils.data.dataset import Dataset
from torch import nn
import os
import cv2
import face_recognition
import numpy as np
from PIL import Image

app = Flask(__name__)
app.secret_key = 'my_key'

# ================= Model Definition =================
class Model(nn.Module):
    def __init__(self, num_classes, latent_dim=2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        # Load pretrained ResNeXt50_32x4d
        from torchvision.models import ResNeXt50_32X4D_Weights
        model = models.resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.IMAGENET1K_V1)
        self.model = nn.Sequential(*list(model.children())[:-2])
        # LSTM layer
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional=bidirectional, bias=True)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(hidden_dim*(2 if bidirectional else 1), num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))

# ================= Global Model Load =================
device = torch.device('cpu')
model = Model(2).to(device)
path_to_model = './models/model_90_acc_60_frames_final_data.pt'
# Fix: ignore missing keys in LSTM
model.load_state_dict(torch.load(path_to_model, map_location=device), strict=False)
model.eval()

# Load model
#model = models.resnext50_32x4d(pretrained=False)
#num_features = model.fc.in_features
#model.fc = nn.Linear(num_features, 2)
#model.load_state_dict(torch.load('models/deepfake_model.pth', map_location='cpu'))
#model.eval()

# ================= Global Settings =================
im_size = 112
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
sm = nn.Softmax(dim=1)
inv_normalize = transforms.Normalize(mean=-1*np.divide(mean,std), std=np.divide([1,1,1],std))

def im_convert(tensor):
    image = tensor.to("cpu").clone().detach()
    image = image.squeeze()
    image = inv_normalize(image)
    image = image.numpy()
    image = image.transpose(1,2,0)
    image = image.clip(0,1)
    return image

# Ensure static folders exist
os.makedirs("./static/video/", exist_ok=True)
os.makedirs("./static/images/", exist_ok=True)

# ================= Prediction Function =================
def predict(model, img, path='./'):
    fmap, logits = model(img.to(device))
    weight_softmax = model.linear1.weight.detach().cpu().numpy()
    logits = sm(logits)
    _, prediction = torch.max(logits, 1)
    confidence = round(logits[:, int(prediction.item())].item() * 100, 2)
    
    # Generate heatmap
    idx = np.argmax(logits.detach().cpu().numpy())
    bz, nc, h, w = fmap.shape
    out = np.dot(fmap[-1].detach().cpu().numpy().reshape((nc,h*w)).T, weight_softmax[idx,:].T)
    predict_map = out.reshape(h,w)
    predict_map = predict_map - np.min(predict_map)
    predict_img = np.uint8(255 * predict_map / np.max(predict_map))
    out = cv2.resize(predict_img, (im_size, im_size))
    heatmap = cv2.applyColorMap(out, cv2.COLORMAP_JET)
    img_disp = im_convert(img[:,-1,:,:,:])
    result = heatmap * 0.5 + img_disp*0.8*255
    result_path = './static/images/result_heatmap.png'
    cv2.imwrite(result_path, result)
    
    return [int(prediction.item()), confidence]

# ================= Dataset for Video =================
class validation_dataset(Dataset):
    def __init__(self, video_names, sequence_length, transform=None):
        self.video_names = video_names
        self.transform = transform
        self.count = sequence_length

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        video_path = self.video_names[idx]
        frames = []
        for frame in self.frame_extract(video_path):
            faces = face_recognition.face_locations(frame)
            try:
                top, right, bottom, left = faces[0]
                frame = frame[top:bottom, left:right, :]
            except:
                pass
            frames.append(self.transform(frame))
            if len(frames) == self.count:
                break
        frames = torch.stack(frames)[:self.count].unsqueeze(0)
        return frames

    def frame_extract(self, path):
        vidObj = cv2.VideoCapture(path)
        success = True
        while success:
            success, image = vidObj.read()
            if success:
                yield image

# ================= Routes =================
@app.route('/')
@app.route('/first')
def first():
    return render_template('first.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/chart')
def chart():
    return render_template('chart.html')

@app.route('/index1')
def index1():
    return render_template('LandingPage.html')

@app.route('/index')
def second():
    scrollValueText = 10
    return render_template('uploader.html', scrollValueText=scrollValueText)

# -------- Video Upload --------
@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return "No video uploaded"
    file = request.files['video']
    scroll_value = int(request.form.get('scrollValue', 10))
    video_path = './static/video/' + file.filename
    file.save(video_path)

    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    dataset = validation_dataset([video_path], sequence_length=scroll_value, transform=train_transforms)
    frames_tensor = dataset[0]

    # Run prediction
    prediction = predict(model, frames_tensor)
    result = "REAL" if prediction[0] == 1 else "FAKE"

    # --- Save Extracted Frames ---
    frames_list = []
    faces_list = []
    vidObj = cv2.VideoCapture(video_path)
    count = 0
    while count < scroll_value:
        success, frame = vidObj.read()
        if not success:
            break
        frame_path = f"./static/images/frame_{count}.jpg"
        cv2.imwrite(frame_path, frame)
        frames_list.append(frame_path.replace("./static/", ""))  # relative path for HTML

        # --- Extract Faces ---
        face_locations = face_recognition.face_locations(frame)
        for i, (top, right, bottom, left) in enumerate(face_locations):
            face_img = frame[top:bottom, left:right]
            face_path = f"./static/images/face_{count}_{i}.jpg"
            cv2.imwrite(face_path, face_img)
            faces_list.append(face_path.replace("./static/", ""))
        count += 1

    return render_template(
        'results.html',
        prediction=result,
        accuracy=prediction[1],
        video_path=video_path.replace("./static/", ""),
        frames=frames_list,
        faces=faces_list
    )

# -------- Image Upload --------
@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return "No image uploaded"
    file = request.files['image']
    file_path = './static/images/' + file.filename
    file.save(file_path)

    frame = cv2.imread(file_path)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(frame_rgb)

    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    frames = []
    if len(face_locations) > 0:
        for (top, right, bottom, left) in face_locations:
            face_img = frame[top:bottom, left:right]
            frames.append(train_transforms(face_img))
    else:
        frames.append(train_transforms(frame))

    frames = torch.stack(frames).unsqueeze(0)
    prediction = predict(model, frames)
    result = "REAL" if prediction[0] == 1 else "FAKE"

    for (top, right, bottom, left) in face_locations:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0) if result=="REAL" else (0,0,255), 2)
        cv2.putText(frame, result, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0) if result=="REAL" else (0,0,255), 2)

    output_image_path = './static/images/result_' + file.filename
    cv2.imwrite(output_image_path, frame)
    return render_template('results_image.html', prediction=result, accuracy=prediction[1], image_path=output_image_path)

# ================= Run =================
if __name__ == "__main__":
    app.run(debug=True)


