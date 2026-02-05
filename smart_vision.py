import cv2
import numpy as np
from collections import OrderedDict
from scipy.spatial import distance as dist

# --- CONFIGURATION ---
VIDEO_SOURCE = "sample.mp4"
RESIZE_WIDTH = 800
# "Dynamic Thresholding": Min area to be a person, Max area to ignore lighting glitches
MIN_AREA = 800
MAX_AREA = 15000
# MOG2 Parameters
HISTORY = 100
VAR_THRESHOLD = 50
MAX_DISAPPEARED = 40  # How many frames to keep an ID alive if tracking is lost momentarily


class CentroidTracker:
    """
    System Design Implementation:
    Tracks objects across frames to ensure unique counting (High Accuracy).
    """

    def __init__(self, maxDisappeared=50):
        self.nextObjectID = 0
        self.objects = OrderedDict()  # ID -> Centroid (x, y)
        self.disappeared = OrderedDict()  # ID -> Frames lost
        self.crossed_line = {}  # ID -> Boolean (Has this person been counted?)
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.crossed_line[self.nextObjectID] = False
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.crossed_line[objectID]

    def update(self, rects):
        # If no detections, mark existing objects as disappeared
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # Calculate centroids from rects
        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids[i] = (cX, cY)

        # If we have no objects, register all inputs
        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)):
                self.register(inputCentroids[i])
        else:
            # Match existing IDs to new centroids using Euclidean distance
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            D = dist.cdist(np.array(objectCentroids), inputCentroids)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols: continue
                if D[row, col] > 100: continue  # Distance threshold

                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

            # Register new objects
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(inputCentroids[col])

            # Deregister lost objects
            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

        return self.objects


class SmartVisionAnalytics:
    def __init__(self):
        self.cap = cv2.VideoCapture(VIDEO_SOURCE)
        # [cite_start]Using MOG2 as cited in resume
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=HISTORY, varThreshold=VAR_THRESHOLD, detectShadows=True)
        self.tracker = CentroidTracker(maxDisappeared=MAX_DISAPPEARED)
        self.total_footfall = 0

    def preprocess_frame(self, frame):
        """Optimized frame processing logic """
        height, width = frame.shape[:2]
        aspect_ratio = height / width
        new_height = int(RESIZE_WIDTH * aspect_ratio)
        resized = cv2.resize(frame, (RESIZE_WIDTH, new_height))
        return resized

    def get_mask(self, frame):
        """Filters environmental noise [cite: 31]"""
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = self.subtractor.apply(blur)
        _, mask = cv2.threshold(mask, 250, 255, cv2.THRESH_BINARY)  # Remove shadows (grey values)

        # Morphological Ops to close gaps in human bodies
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cv2.dilate(mask, kernel_close, iterations=2)
        return mask

    def run(self):
        print("SmartVision Analytics Started...")
        while True:
            ret, frame = self.cap.read()
            if not ret: break

            frame = self.preprocess_frame(frame)
            mask = self.get_mask(frame)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rects = []

            height, width = frame.shape[:2]
            # Counting Line: 55% down the screen
            line_pos = int(height * 0.55)

            # [cite_start]--- Dynamic Contour Thresholding [cite: 31] ---
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA or area > MAX_AREA: continue

                x, y, w, h = cv2.boundingRect(cnt)

                # Aspect Ratio Filter: Humans are generally taller than wide
                aspect_ratio = float(w) / h
                if aspect_ratio > 2.0: continue  # Likely a car or noise artifact

                rects.append((x, y, x + w, y + h))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)

            # --- Update Tracker ---
            objects = self.tracker.update(rects)

            # --- Analytics Logic ---
            live_occupancy = len(objects)
            cv2.line(frame, (0, line_pos), (width, line_pos), (0, 255, 255), 2)

            for (objectID, centroid) in objects.items():
                # Draw ID
                text = f"ID {objectID}"
                cv2.putText(frame, text, (centroid[0] - 10, centroid[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 255, 0), -1)

                # Counting Logic: Check if they cross the line buffer
                # Using a buffer zone of 20 pixels to account for speed
                if not self.tracker.crossed_line[objectID]:
                    # Assuming top-down flow. If y coordinate passes line_pos
                    if line_pos < centroid[1] < line_pos + 20:
                        self.total_footfall += 1
                        self.tracker.crossed_line[objectID] = True  # Mark as counted
                        cv2.line(frame, (0, line_pos), (width, line_pos), (0, 0, 255), 4)  # Visual feedback

            # [cite_start]--- Dashboard Overlay [cite: 36] ---
            cv2.rectangle(frame, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.putText(frame, f"TOTAL VISITORS: {self.total_footfall}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"LIVE OCCUPANCY: {live_occupancy}", (width - 350, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("SmartVision Analytics", frame)
            # cv2.imshow("Mask", mask) # Uncomment for debug

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = SmartVisionAnalytics()
    app.run()