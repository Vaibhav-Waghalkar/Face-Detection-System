"""
Camera management: enumeration with friendly names, DroidCam support,
and connect/switch helpers.

Adds auto-detection for DroidCam (virtual camera or IP stream) and
keeps a manual IP fallback entry.
"""
from __future__ import annotations

import platform
import socket
from typing import List, Dict, Any, Optional

import cv2


class CameraManager:
    def __init__(self, default_droidcam_ip: Optional[str] = None):
        self.cameras: List[Dict[str, Any]] = []
        self.current_camera = None
        self.droidcam_ip = default_droidcam_ip or ""

    def enumerate_cameras(self) -> List[Dict[str, Any]]:
        """Detect all available cameras with descriptive names, incl. DroidCam."""
        cameras: List[Dict[str, Any]] = []
        detected_sources: List[Any] = []

        api_candidates = [cv2.CAP_ANY]
        if platform.system() == "Windows":
            api_candidates = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

        # Scan a wider range to catch virtual cameras (e.g., DroidCam)
        for i in range(11):
            for api_pref in api_candidates:
                cap = cv2.VideoCapture(i, api_pref)
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000)
                ok, frame = cap.read()
                if cap.isOpened() and ok:
                    name = self.identify_camera_type(i, cap)
                    cameras.append(
                        {
                            "id": i,
                            "name": name,
                            "type": self.get_camera_type(name),
                            "source": i,
                            "api": api_pref,
                        }
                    )
                    detected_sources.append(i)
                    cap.release()
                    break
                cap.release()

        # Auto-detect DroidCam virtual/IP if possible
        droidcam_auto = self.auto_detect_droidcam(detected_sources)
        if droidcam_auto:
            cameras.append(
                {
                    "id": "droidcam_auto",
                    "name": "DroidCam (Auto-detected)",
                    "type": "droidcam",
                    "source": droidcam_auto["source"],
                    "backend": droidcam_auto.get("backend", "Unknown"),
                }
            )

        # Manual DroidCam option as fallback
        cameras.append(
            {
                "id": "droidcam_manual",
                "name": "DroidCam (Manual IP Entry)",
                "type": "droidcam_manual",
                "source": self.droidcam_ip or None,
            }
        )

        self.cameras = cameras
        return cameras

    def identify_camera_type(self, index: int, cap) -> str:
        """Return descriptive camera name for Windows/macOS/Linux."""
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        backend = ""
        try:
            backend = cap.getBackendName()
        except Exception:
            pass

        if index == 0:
            return "PC Webcam (Built-in)"
        if index == 1:
            return "USB Camera / Secondary Webcam"
        if "droidcam" in backend.lower():
            return "DroidCam (Virtual)"
        return f"Camera {index} ({int(width)}x{int(height)})"

    def get_camera_type(self, camera_name: str) -> str:
        """Infer camera type from its name."""
        name_lower = camera_name.lower()
        if "droidcam" in name_lower:
            return "droidcam"
        if "usb" in name_lower:
            return "usb"
        if "built-in" in name_lower or "pc webcam" in name_lower:
            return "builtin"
        return "external"

    def auto_detect_droidcam(self, detected_sources: List[Any]) -> Optional[Dict[str, Any]]:
        """Try to find DroidCam either as virtual cam or local IP stream."""
        # Check higher indices which often map to virtual cams
        for source in detected_sources:
            if source >= 2:
                test_cap = cv2.VideoCapture(source)
                if test_cap.isOpened():
                    ok, _ = test_cap.read()
                    test_cap.release()
                    if ok:
                        return {"source": source, "backend": "DroidCam Virtual Camera"}

        # Check common local DroidCam ports
        for port in (4747, 4748):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            try:
                result = sock.connect_ex(("127.0.0.1", port))
            finally:
                sock.close()
            if result == 0:
                test_url = f"http://127.0.0.1:{port}/video"
                test_cap = cv2.VideoCapture(test_url)
                if test_cap.isOpened():
                    ok, _ = test_cap.read()
                    test_cap.release()
                    if ok:
                        return {"source": test_url, "backend": f"DroidCam Localhost:{port}"}
        return None

    def connect_to_camera(self, camera_info: Dict[str, Any]):
        """Connect to selected camera."""
        if self.current_camera is not None:
            try:
                self.current_camera.release()
            except Exception:
                pass

        api_candidates = [cv2.CAP_ANY]
        if platform.system() == "Windows":
            api_candidates = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

        cam_type = camera_info.get("type")
        if cam_type in ("droidcam", "droidcam_manual"):
            if not camera_info.get("source"):
                return False, "Please enter DroidCam IP address"
            source = camera_info["source"]
            # Try FFMPEG first for IP streams, fallback to default
            self.current_camera = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if not self.current_camera.isOpened():
                self.current_camera = cv2.VideoCapture(source)
        else:
            tried = []
            for api_pref in api_candidates:
                tried.append(api_pref)
                self.current_camera = cv2.VideoCapture(camera_info["source"], api_pref)
                ok, _ = self.current_camera.read()
                if self.current_camera.isOpened() and ok:
                    break
                try:
                    self.current_camera.release()
                except Exception:
                    pass
                self.current_camera = None

        # quick read test to ensure frames arrive
        ok, _ = (self.current_camera.read() if self.current_camera is not None else (False, None))
        if self.current_camera is not None and self.current_camera.isOpened() and ok:
            try:
                self.current_camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return True, f"Connected to {camera_info['name']}"

        try:
            self.current_camera.release()
        except Exception:
            pass
        self.current_camera = None
        return False, f"Failed to connect to {camera_info['name']} (no frames)"

    def set_droidcam_ip(self, ip_address: str) -> str:
        """Normalize and store DroidCam IP."""
        if not ip_address.startswith("http"):
            ip_address = f"http://{ip_address}:4747/video"
        self.droidcam_ip = ip_address
        return ip_address

