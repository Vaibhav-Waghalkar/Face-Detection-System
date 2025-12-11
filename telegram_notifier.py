import os
import tempfile
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import cv2
import requests

try:
    from config import Config
except Exception:
    Config = None  # type: ignore

# Load configuration from environment variables or config.py
try:
    from config import TELEGRAM_BOT_TOKEN, TELEGRAM_ADMIN_CHAT_ID
except Exception:
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    TELEGRAM_ADMIN_CHAT_ID = os.getenv("TELEGRAM_ADMIN_CHAT_ID")

API_BASE = "https://api.telegram.org/bot{token}/{method}"


def _get_token_and_chat():
    token = TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = TELEGRAM_ADMIN_CHAT_ID or os.getenv("TELEGRAM_ADMIN_CHAT_ID")
    if Config:
        token = Config.TELEGRAM_BOT_TOKEN or token
        chat_id = Config.TELEGRAM_CHAT_ID or chat_id
    if not token or not chat_id:
        raise RuntimeError(
            "Telegram configuration missing. Set TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_CHAT_ID in config.py or as environment variables.")
    return token, chat_id


def send_text_message(text: str, parse_mode: Optional[str] = None) -> bool:
    if Config and not Config.ENABLE_NOTIFICATIONS:
        return False
    token, chat_id = _get_token_and_chat()
    url = API_BASE.format(token=token, method="sendMessage")
    data = {"chat_id": chat_id, "text": text}
    if parse_mode:
        data["parse_mode"] = parse_mode
    try:
        resp = requests.post(url, data=data, timeout=20)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"[Telegram] Failed to send message: {e}")
        return False


def send_photo(image_path: str, caption: Optional[str] = None) -> bool:
    if Config and not Config.ENABLE_NOTIFICATIONS:
        return False
    token, chat_id = _get_token_and_chat()
    url = API_BASE.format(token=token, method="sendPhoto")
    files = {"photo": open(image_path, "rb")}
    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption
    try:
        resp = requests.post(url, data=data, files=files, timeout=20)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"[Telegram] Failed to send photo: {e}")
        return False
    finally:
        try:
            files["photo"].close()
        except Exception:
            pass


def send_video(video_path: str, caption: Optional[str] = None) -> bool:
    if Config and not Config.ENABLE_NOTIFICATIONS:
        return False
    token, chat_id = _get_token_and_chat()
    url = API_BASE.format(token=token, method="sendVideo")
    files = {"video": open(video_path, "rb")}
    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption
    try:
        resp = requests.post(url, data=data, files=files, timeout=60)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"[Telegram] Failed to send video: {e}")
        return False
    finally:
        try:
            files["video"].close()
        except Exception:
            pass


def send_unknown_person_alert(image, timestamp: str, location: Optional[str] = None, confidence: Optional[float] = None):
    """
    Backward-compatible simple alert for unknown person.
    """
    if Config and not Config.ENABLE_NOTIFICATIONS:
        return False

    message = "⚠️ UNKNOWN PERSON DETECTED\n"
    message += f"Time: {timestamp}\n"
    if location:
        message += f"Location: {location}\n"
    if confidence is not None:
        message += f"Confidence: {confidence:.2f}\n"

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        path = tmp.name
    cv2.imwrite(path, image)
    try:
        send_text_message(message)
        return send_photo(path, caption="Unknown person")
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass


class EnhancedTelegramNotifier:
    """Sends formatted alerts with 5s clip and face crops."""

    def __init__(self, bot_token: str, chat_id: str, fps: int = 30, cooldown_seconds: int = 30):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{bot_token}"
        self.fps = fps
        self.video_buffer: deque = deque(maxlen=self.fps * 5)  # 5s buffer (150 frames at 30fps)
        self.last_notification_time: dict = {}
        self.cooldown_seconds = cooldown_seconds

    def add_frame_to_buffer(self, frame):
        self.video_buffer.append(frame.copy())

    def send_unknown_person_alert(self, detections: List[dict], frames_buffer: Optional[List] = None):
        unknown_detections = [d for d in detections if not d.get("is_known")]
        if not unknown_detections:
            return

        current_time = time.time()
        if "last_unknown" in self.last_notification_time:
            if current_time - self.last_notification_time["last_unknown"] < self.cooldown_seconds:
                return
        self.last_notification_time["last_unknown"] = current_time

        video_path = None
        if frames_buffer:
            video_path = self.create_video_clip(frames_buffer)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            "🚨 UNKNOWN PERSON DETECTED 🚨\n\n"
            f"📅 Date & Time: {timestamp}\n"
            "👤 Status: UNKNOWN PERSON\n"
            f"📊 Total Faces Detected: {len(detections)}\n"
            f"⚠️ Unknown Faces: {len(unknown_detections)}\n"
        )
        self.send_message(message)

        if video_path:
            self.send_video(video_path, caption="5-Second Alert Clip")
            try:
                os.remove(video_path)
            except Exception:
                pass

        for idx, detection in enumerate(unknown_detections, 1):
            face_crop = detection.get("face_crop")
            if face_crop is None:
                continue
            face_path = f"temp_face_{idx}.jpg"
            cv2.imwrite(face_path, face_crop)

            caption = (
                f"👤 Face #{idx}\n"
                f"Status: {'KNOWN - ' + detection.get('name', '') if detection.get('is_known') else 'UNKNOWN'}\n"
                f"Confidence: {detection.get('confidence', 0):.1f}%\n"
                f"Time: {timestamp}"
            )
            self.send_photo(face_path, caption)
            try:
                os.remove(face_path)
            except Exception:
                pass

    def create_video_clip(self, frames_buffer: List) -> Optional[str]:
        if not frames_buffer or len(frames_buffer) < 30:
            print("[Telegram] Not enough frames for clip")
            return None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = f"alert_clip_{timestamp}.mp4"
        height, width = frames_buffer[0].shape[:2]
        # Keep duration ~5s based on buffer size
        target_duration = 5.0
        actual_fps = max(len(frames_buffer) / target_duration, 20)
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(video_path, fourcc, actual_fps, (width, height))
        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(video_path, fourcc, actual_fps, (width, height))
        for frame in frames_buffer:
            out.write(frame)
        out.release()
        return video_path

    def send_message(self, text):
        url = f"{self.base_url}/sendMessage"
        data = {"chat_id": self.chat_id, "text": text, "parse_mode": "HTML"}
        try:
            requests.post(url, data=data, timeout=10)
        except Exception as e:
            print(f"Error sending message: {e}")

    def send_photo(self, photo_path, caption=""):
        url = f"{self.base_url}/sendPhoto"
        try:
            with open(photo_path, "rb") as photo:
                files = {"photo": photo}
                data = {"chat_id": self.chat_id, "caption": caption}
                requests.post(url, files=files, data=data, timeout=30)
        except Exception as e:
            print(f"Error sending photo: {e}")

    def send_video(self, video_path, caption=""):
        url = f"{self.base_url}/sendVideo"
        try:
            with open(video_path, "rb") as video:
                files = {"video": video}
                data = {"chat_id": self.chat_id, "caption": caption}
                requests.post(url, files=files, data=data, timeout=60)
        except Exception as e:
            print(f"Error sending video: {e}")
