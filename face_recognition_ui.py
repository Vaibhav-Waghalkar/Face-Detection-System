"""
Modern UI for face recognition system using CustomTkinter.

Implements camera dropdown with descriptive names, DroidCam entry,
green/red boxes for known/unknown, and Telegram alerts with clip + crops.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import customtkinter as ctk
import cv2
from PIL import Image

from camera_manager import CameraManager
from detection_engine import FaceDetectionEngine
from telegram_notifier import EnhancedTelegramNotifier
from config import Config


class FaceRecognitionApp:
    def __init__(self):
        Config.load()
        ctk.set_appearance_mode(Config.THEME)
        self.root = ctk.CTk()
        w, h = Config.WINDOW_SIZE
        self.root.geometry(f"{w}x{h}")
        self.root.title("Face Recognition System")

        self.camera_manager = CameraManager(default_droidcam_ip=Config.DROIDCAM_IP)
        self.detection_engine = FaceDetectionEngine(dataset_path="dataset/")
        self.telegram_notifier = EnhancedTelegramNotifier(
            bot_token=Config.TELEGRAM_BOT_TOKEN, chat_id=Config.TELEGRAM_CHAT_ID
        )
        # 5-second buffer at 30 fps (150 frames)
        self.buffer_fps = 30
        self.frame_buffer = deque(maxlen=self.buffer_fps * 5)

        self.video_label = None
        self.camera_dropdown = None
        self.droidcam_frame = None
        self.droidcam_ip_entry = None
        self.status_label = None
        self.control_panel = None

        self.available_cameras = []
        self.is_detecting = False
        self.detection_thread = None

        self._build_ui()
        self.load_cameras()

    # UI setup
    def _build_ui(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=7)
        self.root.grid_columnconfigure(1, weight=3)

        preview_frame = ctk.CTkFrame(self.root)
        preview_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        preview_frame.grid_rowconfigure(0, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)
        self.video_label = ctk.CTkLabel(preview_frame, text="Camera preview", anchor="center")
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        self.control_panel = ctk.CTkFrame(self.root)
        self.control_panel.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.control_panel.grid_columnconfigure(0, weight=1)

        # Camera section
        camera_frame = ctk.CTkFrame(self.control_panel)
        camera_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkLabel(camera_frame, text="Camera Source:").pack()
        self.camera_var = ctk.StringVar()
        self.camera_dropdown = ctk.CTkComboBox(camera_frame, variable=self.camera_var, command=self.on_camera_selected, width=250)
        self.camera_dropdown.pack(pady=5)

        self.droidcam_frame = ctk.CTkFrame(camera_frame)
        ctk.CTkLabel(self.droidcam_frame, text="DroidCam IP:").pack()
        self.droidcam_ip_entry = ctk.CTkEntry(
            self.droidcam_frame, placeholder_text="192.168.x.x:4747", width=200
        )
        self.droidcam_ip_entry.pack(pady=5)
        ctk.CTkButton(self.droidcam_frame, text="Connect DroidCam", command=self.connect_droidcam).pack(pady=5)

        ctk.CTkButton(camera_frame, text="🔄 Refresh Cameras", command=self.load_cameras).pack(pady=5)

        ctk.CTkButton(camera_frame, text="▶️ Start Detection", command=self.start_detection_loop).pack(pady=5)
        ctk.CTkButton(camera_frame, text="⏹ Stop Detection", command=self.stop_detection).pack(pady=5)

        # Status indicators
        status_frame = ctk.CTkFrame(self.control_panel)
        status_frame.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        status_frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(status_frame, text="Status").grid(row=0, column=0, padx=6, pady=4, sticky="w")
        self.status_label = ctk.CTkLabel(status_frame, text="Idle")
        self.status_label.grid(row=0, column=1, padx=6, pady=4, sticky="e")

    def load_cameras(self):
        cameras = self.camera_manager.enumerate_cameras()
        self.available_cameras = cameras
        names = [cam["name"] for cam in cameras]
        if not names:
            names = ["Camera 0"]
        self.camera_dropdown.configure(values=names)
        self.camera_dropdown.set(names[0])
        self.on_camera_selected(names[0])

    def on_camera_selected(self, choice):
        for cam in self.available_cameras:
            if cam["name"] == choice:
                cam_type = cam.get("type")
                if cam_type == "droidcam_manual":
                    # Show IP entry for manual connection
                    self.droidcam_frame.pack(pady=5)
                    if Config.DROIDCAM_IP:
                        self.droidcam_ip_entry.delete(0, "end")
                        self.droidcam_ip_entry.insert(0, Config.DROIDCAM_IP)
                        # Auto-connect when IP is already known
                        cam["source"] = Config.DROIDCAM_IP
                        self.connect_to_camera(cam)
                elif cam_type == "droidcam":
                    # Auto detected DroidCam
                    self.droidcam_frame.pack_forget()
                    if cam.get("source"):
                        self.connect_to_camera(cam)
                else:
                    self.droidcam_frame.pack_forget()
                    self.connect_to_camera(cam)
                break

    def connect_droidcam(self):
        ip = self.droidcam_ip_entry.get()
        if not ip:
            return
        source = self.camera_manager.set_droidcam_ip(ip)
        Config.DROIDCAM_IP = source
        Config.save()
        for cam in self.available_cameras:
            if cam["type"] in ("droidcam", "droidcam_manual"):
                cam["source"] = source
                self.connect_to_camera(cam)
                break

    def connect_to_camera(self, camera_info):
        # Stop ongoing detection loop when switching cameras
        self.is_detecting = False
        success, message = self.camera_manager.connect_to_camera(camera_info)
        if success:
            self.status_label.configure(text=f"✅ {message}", text_color="green")
        else:
            self.status_label.configure(text=f"❌ {message}", text_color="red")
            self.is_detecting = False
            return

        # start preview idle frame check
        self.update_camera_preview_placeholder()

    # Detection loop
    def start_detection_loop(self):
        if self.is_detecting:
            return
        self.is_detecting = True
        self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        self.detection_thread.start()
        self.status_label.configure(text="Detecting...", text_color="green")

    def stop_detection(self):
        self.is_detecting = False
        self.status_label.configure(text="Stopped", text_color="yellow")

    def detection_loop(self):
        frame_count = 0
        last_buffer_time = time.time()
        while self.is_detecting:
            if self.camera_manager.current_camera is None:
                time.sleep(0.1)
                continue
            ret, frame = self.camera_manager.current_camera.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_count += 1
            now = time.time()

            # Add frames to buffer at ~30fps for a 5s clip
            if now - last_buffer_time >= (1.0 / self.buffer_fps):
                self.frame_buffer.append(frame.copy())
                last_buffer_time = now

            # Run detection every frame for responsiveness
            result = self.detection_engine.detect_and_recognize_faces(frame)

            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for detection in result.detections:
                detection["timestamp"] = timestamp

            self.update_camera_preview(result.frame)

            unknown_count = sum(1 for d in result.detections if not d["is_known"])
            if unknown_count > 0 and len(self.frame_buffer) >= 90:  # at least ~3s buffered
                threading.Thread(
                    target=self.telegram_notifier.send_unknown_person_alert,
                    args=(result.detections, list(self.frame_buffer)),
                    daemon=True,
                ).start()
            time.sleep(0.03)

    def update_camera_preview(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        img_width = max(320, self.video_label.winfo_width() or 640)
        img_height = max(240, self.video_label.winfo_height() or 480)
        pil_img = pil_img.resize((img_width, img_height))
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(img_width, img_height))
        self.video_label.configure(image=ctk_img, text="")
        self.video_label.image = ctk_img

    def update_camera_preview_placeholder(self):
        """Show placeholder text while waiting for frames."""
        self.video_label.configure(text="Waiting for camera frames...")

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.run()

