"""
Detection engine using face_recognition for known/unknown classification.

Known faces are loaded from dataset/pavan (case-insensitive).
Draws green boxes for known and red for unknown.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Dict, Any

import cv2
import face_recognition
import numpy as np


@dataclass
class DetectionResult:
    frame: np.ndarray
    detections: List[Dict[str, Any]]


class FaceDetectionEngine:
    def __init__(self, dataset_path: str = "dataset/"):
        self.dataset_path = dataset_path
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.confidence_threshold = 0.6  # tolerance for compare_faces
        self._load_known_faces()

    def _load_known_faces(self):
        """Load faces from dataset/pavan (case-insensitive)."""
        target_folder = None
        for candidate in ("pavan", "Pavan"):
            path = os.path.join(self.dataset_path, candidate)
            if os.path.exists(path):
                target_folder = path
                break
        if not target_folder:
            print("Warning: dataset/pavan not found.")
            return

        for image_name in os.listdir(target_folder):
            if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image_path = os.path.join(target_folder, image_name)
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                self.known_encodings.append(encodings[0])
                self.known_names.append("Pavan")

        print(f"Loaded {len(self.known_encodings)} face encodings for Pavan")

    def detect_and_recognize_faces(self, frame: np.ndarray) -> DetectionResult:
        detections: List[Dict[str, Any]] = []
        if frame is None:
            return DetectionResult(frame, detections)

        # Downscale for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Scale locations back to original frame size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            matches = face_recognition.compare_faces(
                self.known_encodings, face_encoding, tolerance=self.confidence_threshold
            )
            face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)

            name = "UNKNOWN"
            confidence = 0.0
            is_known = False

            if len(face_distances) > 0:
                best_match_index = int(np.argmin(face_distances))
                if matches[best_match_index]:
                    name = self.known_names[best_match_index]
                    confidence = (1 - face_distances[best_match_index]) * 100
                    is_known = True

            box_color = (0, 255, 0) if is_known else (0, 0, 255)
            label_text = name if is_known else "UNKNOWN PERSON"

            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), box_color, cv2.FILLED)
            cv2.putText(frame, label_text, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if is_known:
                cv2.putText(
                    frame,
                    f"Confidence: {confidence:.1f}%",
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    1,
                )

            face_crop = frame[top:bottom, left:right].copy()
            detections.append(
                {
                    "name": name,
                    "is_known": is_known,
                    "confidence": confidence,
                    "bbox": (left, top, right, bottom),
                    "face_crop": face_crop,
                    "timestamp": None,
                }
            )

        return DetectionResult(frame, detections)
