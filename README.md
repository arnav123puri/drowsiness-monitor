# 😴 AI Drowsiness Detection System

A real-time driver drowsiness detection system built using **Python**, **OpenCV**, **MediaPipe Face Mesh**, and **Deep Learning**. The application continuously monitors eye movements using a webcam and alerts the user with an alarm when prolonged eye closure is detected.

---

## 🚀 Features

* 👁️ Real-time eye tracking using MediaPipe Face Mesh
* 🧠 Drowsiness detection based on Eye Aspect Ratio (EAR)
* 🔊 Audible alarm when drowsiness is detected
* 🎥 Live webcam monitoring
* ⚡ Fast inference suitable for real-time applications
* 🖥️ Easy-to-use Python implementation

---

## 📸 Demo

> Add screenshots or a GIF of the application here.

Example:

```
screenshots/
├── demo.png
├── detection.png
└── alert.png
```

---

## 🛠 Tech Stack

* Python
* OpenCV
* MediaPipe
* NumPy
* TensorFlow / PyTorch (if used)
* Scikit-learn

---

## 📂 Project Structure

```text
drowsiness-monitor/
│
├── alarm.wav
├── dataset.py
├── prepare_dataset.py
├── train.py
├── model.py
├── detect.py
├── debug_eyes.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/arnav123puri/drowsiness-monitor.git
cd drowsiness-monitor
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

Prepare the dataset

```bash
python prepare_dataset.py
```

Train the model

```bash
python train.py
```

---

## ▶️ Run the Detection System

```bash
python detect.py
```

The application will:

* Open the webcam
* Detect facial landmarks
* Calculate the Eye Aspect Ratio (EAR)
* Monitor eye closure duration
* Trigger an alarm when drowsiness is detected

---

## 🧠 How It Works

1. Capture live video from the webcam.
2. Detect facial landmarks using MediaPipe Face Mesh.
3. Extract eye landmarks.
4. Calculate the Eye Aspect Ratio (EAR).
5. Monitor consecutive frames where the eyes remain closed.
6. Trigger an audio alarm when the threshold is exceeded.

---

## 📊 Future Improvements

* Head pose estimation
* Yawn detection
* Mobile application
* Night vision support
* Driver attention monitoring
* Cloud logging and analytics
* Multiple driver support

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

**Arnav Puri**

GitHub: https://github.com/arnav123puri
