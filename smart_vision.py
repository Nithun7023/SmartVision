import cv2
import numpy as np
from collections import OrderedDict
from scipy.spatial import distance as dist

# ----------------------------
# Configuration parameters
# ----------------------------
VIDEO_SOURCE = "sample.mp4"
RESIZE_WIDTH = 800

# Minimum and maximum contour area to filter noise
MIN_AREA = 800
MAX_AREA = 15000

# Background subtractor settings
HISTORY = 100
VAR_THRESHOLD = 50

# Number of frames an object can disappear before being removed
MAX_DISAPPEARED = 40


class CentroidTracker:
    """
    Tracks objects using their centroids and assigns a unique ID to each one.
    """

    def __init__(self, maxDisappeared=50):
        self.nextObjectID = 0
        self.objects = OrderedDict()        # objectID -> centroid
        self.disappeared = OrderedDict()    # objectID -> disappeared frames
        self.crossed_line = {}              # objectID -> counted or not
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        # Add a new object with a unique ID
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.crossed_line[self.nextObjectID] = False
        self.nextObjectID += 1

    def deregister(self, objectID):
        # Remove an object that is lost for too long
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.crossed_line[objectID]

    def update(self, rects):
        # If no detections, mark all existing objects as disappeared
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # Compute centroids from bounding boxes
        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids[i] = (cX, cY)

        # If no objects are being tracked, register all centroids
        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                self.register(inputCentroids[i])
        else:
            # Match existing objects to new centroids using distance
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            D = dist.cdist(np.array(objectCentroids), inputCentroids)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > 100:
                    continue

                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

            # Register new objects
            unusedCols = set(range(D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(inputCentroids[col])

            # Increase disappeared count for unmatched objects
            unusedRows = set(range(D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

        return self.objects


class SmartVisionAnalytics:
    """
    Handles video processing, object detection, tracking, and counting.
    """

    def __init__(self):
        self.cap = cv2.VideoCapture(VIDEO_SOURCE)

        # Background subtraction model
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=HISTORY,
            varThreshold=VAR_THRESHOLD,
            detectShadows=True
        )

        self.tracker = CentroidTracker(maxDisappeared=MAX_DISAPPEARED)
        self.total_footfall = 0

    def preprocess_frame(self, frame):
        # Resize frame while keeping aspect ratio
        height, width = frame.shape[:2]
        aspect_ratio = height / width
        new_height = int(RESIZE_WIDTH * aspect_ratio)
        return cv2.resize(frame, (RESIZE_WIDTH, new_height))

    def get_mask(self, frame):
        # Apply blur to reduce noise
        blur = cv2.GaussianBlur(frame, (5, 5), 0)

        # Generate foreground mask
        mask = self.subtractor.apply(blur)

        # Remove shadows and low-intensity pixels
        _, mask = cv2.threshold(mask, 250, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up the mask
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
            if not ret:
                break

            frame = self.preprocess_frame(frame)
            mask = self.get_mask(frame)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            rects = []
            height, width = frame.shape[:2]

            # Horizontal counting line position
            line_pos = int(height * 0.55)

            # Process detected contours
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA or area > MAX_AREA:
                    continue

                x, y, w, h = cv2.boundingRect(cnt)

                # Filter objects that are too wide to be a person
                aspect_ratio = float(w) / h
                if aspect_ratio > 2.0:
                    continue

                rects.append((x, y, x + w, y + h))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)

            # Update tracker with current detections
            objects = self.tracker.update(rects)

            # Draw counting line
            cv2.line(frame, (0, line_pos), (width, line_pos), (0, 255, 255), 2)

            # Draw tracked objects and count crossings
            for (objectID, centroid) in objects.items():
                cv2.putText(
                    frame,
                    f"ID {objectID}",
                    (centroid[0] - 10, centroid[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
                cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 255, 0), -1)

                # Count object if it crosses the line for the first time
                if not self.tracker.crossed_line[objectID]:
                    if line_pos < centroid[1] < line_pos + 20:
                        self.total_footfall += 1
                        self.tracker.crossed_line[objectID] = True
                        cv2.line(frame, (0, line_pos), (width, line_pos), (0, 0, 255), 4)

            # Draw dashboard overlay
            live_occupancy = len(objects)
            cv2.rectangle(frame, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"TOTAL VISITORS: {self.total_footfall}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
            cv2.putText(
                frame,
                f"LIVE OCCUPANCY: {live_occupancy}",
                (width - 350, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("SmartVision Analytics", frame)

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = SmartVisionAnalytics()
    app.run()
