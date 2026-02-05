# SmartVision: Real-Time Retail Occupancy Tracker

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green) ![Status](https://img.shields.io/badge/Status-Completed-success)

**SmartVision** is a high-performance computer vision pipeline designed to automate customer footfall counting and analyze zone occupancy in retail environments. Built with **Python** and **OpenCV**, it utilizes **Background Subtraction (MOG2)** and custom **Centroid Tracking** algorithms to achieve accurate real-time tracking on standard hardware without the need for heavy deep learning GPUs.

---

## 📌 Project Overview & Resume Highlights

This project was engineered to solve the challenge of accurately counting moving entities in dynamic environments.
* **High-Performance Pipeline:** Optimized frame processing logic allows for real-time analytics on standard CPU hardware.
* **Robust Detection:** Implemented **MOG2 Background Subtraction** with morphological operations to filter environmental noise (shadows, lighting changes).
* **Smart Tracking:** Features a custom **Centroid Tracker** (System Design) that correlates object IDs across frames, preventing double-counting—a common issue in simple contour detection.
* **Analytics Dashboard:** Simulates enterprise decision-support systems by calculating live zone occupancy density.

---

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Core Vision Library:** OpenCV (`cv2`)
* **Math & Data:** NumPy, SciPy (for Euclidean distance tracking)

---

## 🚀 Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/Nithun7023/SmartVision.git](https://github.com/Nithun7023/SmartVision.git)
    cd SmartVision
    ```

2.  **Create a Virtual Environment (Optional but Recommended):**
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 💻 Usage

1.  **Prepare Video Source:**
    * Place your test video in the project folder and rename it to `sample.mp4`.
    * *Alternatively, change `VIDEO_SOURCE = 0` in `main.py` to use your webcam.*

2.  **Run the Tracker:**
    ```bash
    python main.py
    ```

3.  **Controls:**
    * Press **`q`** to exit the application.

---

## ⚙️ Technical Implementation Details

### 1. Dynamic Contour Thresholding
Instead of simple motion detection, this system employs a multi-stage filter to isolate humans from noise:
* **Area Filtering:** Ignores contours smaller than `MIN_AREA` (noise) or larger than `MAX_AREA` (lighting glitches).
* **Aspect Ratio Filtering:** Filters out objects that do not match the vertical profile of a human (e.g., shopping carts or sliding doors).

### 2. The Centroid Tracker (Object Tracking)
To ensure **O(N)** performance (Linear Time Complexity), I implemented a correlation tracker rather than a heavy CNN (Convolutional Neural Network).
* **Step 1:** Calculate the centroid (center point) of every detected contour.
* **Step 2:** Compute the **Euclidean distance** between existing object centroids and new input centroids using `scipy.spatial`.
* **Step 3:** Assign IDs to the closest matches. If an object "disappears" (occlusion), the system remembers its ID for `MAX_DISAPPEARED` frames before deregistering it.

### 3. Background Subtraction (MOG2)
Uses Gaussian Mixture-based Background/Foreground Segmentation to learn the static environment over time.
* `history=100`: The model adapts to lighting changes over the last 100 frames.
* `detectShadows=True`: explicitly removes shadows to prevent false positives.

---