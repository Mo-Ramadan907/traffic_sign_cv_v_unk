"""
Traffic Sign AI Studio — Desktop Application
============================================
Modern PySide6 GUI with:
  Tab 1: Detection & Recognition (color-based detection + XGBoost classification)
  Tab 2: SIFT Feature Matching (object existence verification via FLANN + RANSAC)

Requires: PySide6, OpenCV-contrib, scikit-image, scikit-learn, xgboost, joblib, numpy
"""

import sys, os, time, traceback, warnings
import numpy as np
import cv2

warnings.filterwarnings("ignore")

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QPushButton, QFileDialog, QProgressBar,
    QTextEdit, QSplitter, QFrame, QScrollArea, QGridLayout,
    QSlider, QSpinBox, QSizePolicy, QStatusBar, QMessageBox,
    QGraphicsOpacityEffect, QFormLayout, QGraphicsDropShadowEffect,
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QTimer, QSize, QRect, QPropertyAnimation,
    QEasingCurve
)
from PySide6.QtGui import (
    QPixmap, QImage, QColor, QCursor, QPainter, QPen, QBrush, QFont
)

# ═══════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════

GTSRB_CLASSES = {
     0: "Speed limit 20",       1: "Speed limit 30",
     2: "Speed limit 50",       3: "Speed limit 60",
     4: "Speed limit 70",       5: "Speed limit 80",
     6: "End speed limit 80",   7: "Speed limit 100",
     8: "Speed limit 120",      9: "No passing",
    10: "No passing >3.5t",    11: "Right of way",
    12: "Priority road",       13: "Yield",
    14: "Stop",                15: "No vehicles",
    16: "No vehicles >3.5t",   17: "No entry",
    18: "General caution",     19: "Curve left",
    20: "Curve right",         21: "Double curve",
    22: "Bumpy road",          23: "Slippery road",
    24: "Road narrows",        25: "Road work",
    26: "Traffic signals",     27: "Pedestrians",
    28: "Children crossing",   29: "Bicycles",
    30: "Ice/Snow",            31: "Wild animals",
    32: "End restrictions",    33: "Turn right ahead",
    34: "Turn left ahead",     35: "Ahead only",
    36: "Straight or right",   37: "Straight or left",
    38: "Keep right",          39: "Keep left",
    40: "Roundabout",          41: "End no passing",
    42: "End no passing >3.5t",
}

APP_NAME = "Traffic Sign AI Studio"
APP_VERSION = "2.0.0"

SHAPE_LABELS = ["circle", "triangle", "rectangle", "octagon"]

# ═══════════════════════════════════════════════════════════════════
#  STYLESHEET
# ═══════════════════════════════════════════════════════════════════

STYLE_SHEET = """
QMainWindow, QWidget {
    background-color: #0f1117;
    color: #e2e8f0;
    font-family: 'Segoe UI', 'SF Pro Display', sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 12px;
    background: #111827;
    padding: 8px;
}
QTabBar::tab {
    background: #1e293b;
    color: #94a3b8;
    border: none;
    padding: 12px 24px;
    margin: 4px 2px 0 2px;
    border-radius: 8px 8px 0 0;
    font-weight: 600;
}
QTabBar::tab:hover { background: #334155; color: #cbd5e1; }
QTabBar::tab:selected { background: #3b82f6; color: #ffffff; }

QPushButton {
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
    min-height: 36px;
}
QPushButton:hover { background: #334155; border-color: #475569; }
QPushButton:pressed { background: #0f172a; }
QPushButton:disabled { background: #1e293b; color: #475569; border-color: #1e293b; }

QPushButton#primary {
    background: #3b82f6; border-color: #3b82f6; color: #ffffff;
}
QPushButton#primary:hover { background: #2563eb; border-color: #2563eb; }

QPushButton#success {
    background: #10b981; border-color: #10b981; color: #ffffff;
}
QPushButton#success:hover { background: #059669; }

QPushButton#danger {
    background: #ef4444; border-color: #ef4444; color: #ffffff;
}
QPushButton#danger:hover { background: #dc2626; }

QFrame#card {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 12px;
}

QFrame#dropArea {
    background: #0f172a;
    border: 2px dashed #334155;
    border-radius: 12px;
}

QProgressBar {
    border: none;
    border-radius: 6px;
    background: #1e293b;
    height: 8px;
    color: transparent;
}
QProgressBar::chunk {
    border-radius: 6px;
    background: #3b82f6;
}

QTextEdit {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    color: #e2e8f0;
    padding: 8px;
    font-family: 'Consolas', monospace;
    font-size: 12px;
}
QTextEdit:focus { border-color: #3b82f6; }

QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 18px; height: 18px; margin: -6px 0;
    background: #3b82f6;
    border-radius: 9px;
}
QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 3px;
}

QSpinBox {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px;
    color: #e2e8f0;
}

QScrollBar:vertical {
    background: #0f172a;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
"""


# ═══════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════

def cv2_to_qpixmap(img_bgr, max_size=None):
    """Convert OpenCV BGR/Grayscale image to QPixmap."""
    if img_bgr is None:
        return QPixmap()
    if len(img_bgr.shape) == 2:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    ch = 3
    bytes_per_line = ch * w
    qi = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    pix = QPixmap.fromImage(qi)
    if max_size:
        pix = pix.scaled(max_size, max_size, Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    return pix


def detect_traffic_signs(full_image_bgr, min_area=400, max_aspect_ratio=2.0):
    """HSV colour-based traffic-sign detector with morphological cleanup."""
    hsv = cv2.cvtColor(full_image_bgr, cv2.COLOR_BGR2HSV)
    m_r1 = cv2.inRange(hsv, np.array([0,   70,  50]),   np.array([10,  255, 255]))
    m_r2 = cv2.inRange(hsv, np.array([160, 70,  50]),   np.array([180, 255, 255]))
    m_b  = cv2.inRange(hsv, np.array([90,  50,  50]),   np.array([130, 255, 255]))
    mask = cv2.bitwise_or(cv2.bitwise_or(m_r1, m_r2), m_b)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / min(w, h) if min(w, h) > 0 else 999
        if aspect <= max_aspect_ratio:
            margin = int(0.1 * max(w, h))
            H, W = full_image_bgr.shape[:2]
            x1, y1 = max(0, x - margin), max(0, y - margin)
            x2, y2 = min(W, x + w + margin), min(H, y + h + margin)
            detections.append({
                "crop": full_image_bgr[y1:y2, x1:x2],
                "bbox": (x1, y1, x2, y2),
                "area": area,
            })
    detections.sort(key=lambda d: d["area"], reverse=True)
    return detections


# ═══════════════════════════════════════════════════════════════════
#  CARD HELPER (returns card + inner content layout)
# ═══════════════════════════════════════════════════════════════════

def make_card(title: str, content_layout=None):
    """Create a styled card frame with a title.  Returns (card_widget, content_layout)."""
    card = QFrame()
    card.setObjectName("card")
    outer = QVBoxLayout(card)
    outer.setContentsMargins(16, 16, 16, 16)
    outer.setSpacing(10)

    title_lbl = QLabel(title)
    font = QFont()
    font.setPointSize(11)
    font.setBold(True)
    title_lbl.setFont(font)
    title_lbl.setStyleSheet("color: #f1f5f9; background: transparent; border: none;")
    outer.addWidget(title_lbl)

    sep = QFrame()
    sep.setFrameShape(QFrame.Shape.HLine)
    sep.setStyleSheet("background: #1e293b; max-height: 1px; border: none;")
    outer.addWidget(sep)

    if content_layout is None:
        content_layout = QVBoxLayout()
        content_layout.setSpacing(10)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

    outer.addLayout(content_layout, 1)
    return card, content_layout


# ═══════════════════════════════════════════════════════════════════
#  DROP AREA
# ═══════════════════════════════════════════════════════════════════

class DropArea(QFrame):
    """Image drop zone with click-to-browse and drag-and-drop."""
    imageDropped = Signal(str)
    imageCleared = Signal()

    def __init__(self, placeholder="Drop image here", parent=None, accept_drop=True):
        super().__init__(parent)
        self._placeholder = placeholder
        self._path = None
        self._pixmap = None
        self._accept_drop = accept_drop
        self.setAcceptDrops(accept_drop)
        self.setObjectName("dropArea")
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._icon_lbl = QLabel("[Image]")
        self._icon_lbl.setStyleSheet("font-size: 14px; color: #475569; background: transparent; border: none;")
        self._icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._text_lbl = QLabel(placeholder)
        self._text_lbl.setStyleSheet("font-size: 13px; color: #94a3b8; background: transparent; border: none;")
        self._text_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._text_lbl.setWordWrap(True)

        self._hint_lbl = QLabel("Click to browse or drag & drop")
        self._hint_lbl.setStyleSheet("font-size: 11px; color: #64748b; background: transparent; border: none;")
        self._hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._img_lbl.setScaledContents(False)
        self._img_lbl.hide()

        # Opacity effect for fade-in
        self._opacity = QGraphicsOpacityEffect(self._img_lbl)
        self._opacity.setOpacity(1.0)
        self._img_lbl.setGraphicsEffect(self._opacity)

        layout.addStretch()
        layout.addWidget(self._icon_lbl)
        layout.addWidget(self._text_lbl)
        layout.addWidget(self._hint_lbl)
        layout.addWidget(self._img_lbl)
        layout.addStretch()

    # ── drag & drop ──
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and self._accept_drop:
            self.setStyleSheet("""
                QFrame#dropArea {
                    background: #1e3a5f;
                    border: 2px dashed #3b82f6;
                    border-radius: 12px;
                }
            """)
            e.accept()
        else:
            e.ignore()

    def dragLeaveEvent(self, e):
        self.setStyleSheet("")  # revert to stylesheet default

    def dropEvent(self, e):
        self.setStyleSheet("")
        if e.mimeData().hasUrls():
            path = e.mimeData().urls()[0].toLocalFile()
            if path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
                self.set_image(path)
                self.imageDropped.emit(path)
            else:
                QMessageBox.warning(self, "Invalid File", "Please drop an image file (png, jpg, jpeg, bmp, tiff, webp).")

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._accept_drop:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Image", "",
                "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;All Files (*)")
            if path:
                self.set_image(path)
                self.imageDropped.emit(path)

    # ── set image ──
    def set_image(self, path):
        self._path = path
        pix = QPixmap(path)
        if pix.isNull():
            return
        self._show_pixmap(pix)

    def set_cv_image(self, img_bgr):
        """Display an OpenCV image (BGR or grayscale)."""
        if img_bgr is None:
            return
        pix = cv2_to_qpixmap(img_bgr)
        if pix.isNull():
            return
        self._show_pixmap(pix)

    def _show_pixmap(self, pix):
        self._pixmap = pix
        self._opacity.setOpacity(0.0)
        self._img_lbl.setPixmap(pix.scaled(
            self._img_lbl.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        self._icon_lbl.hide()
        self._text_lbl.hide()
        self._hint_lbl.hide()
        self._img_lbl.show()
        # animate opacity 0 -> 1
        anim = QPropertyAnimation(self._opacity, b"opacity")
        anim.setDuration(350)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._pixmap and not self._pixmap.isNull():
            self._img_lbl.setPixmap(self._pixmap.scaled(
                self._img_lbl.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def clear(self):
        self._path = None
        self._pixmap = None
        self._img_lbl.clear()
        self._img_lbl.hide()
        self._icon_lbl.show()
        self._text_lbl.show()
        self._hint_lbl.show()
        self.setStyleSheet("")
        self.imageCleared.emit()

    def get_path(self):
        return self._path

    def has_image(self):
        return self._path is not None


# ═══════════════════════════════════════════════════════════════════
#  LOADING SPINNER (paint-based, no geometry conflicts)
# ═══════════════════════════════════════════════════════════════════

class LoadingSpinner(QWidget):
    def __init__(self, size=28, parent=None):
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._rotate)
        self.hide()

    def _rotate(self):
        self._angle = (self._angle + 45) % 360
        self.update()

    def paintEvent(self, e):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self._size // 2, self._size // 2)
        painter.rotate(self._angle)
        for i in range(8):
            painter.save()
            painter.rotate(i * 45)
            alpha = max(30, 255 - i * 28)
            painter.setBrush(QBrush(QColor(59, 130, 246, alpha)))
            painter.setPen(Qt.PenStyle.NoPen)
            r = self._size // 5
            painter.drawEllipse(r, -2, max(4, self._size // 7), max(4, self._size // 7))
            painter.restore()

    def start(self):
        self.show()
        self._timer.start(40)

    def stop(self):
        self.hide()
        self._timer.stop()


# ═══════════════════════════════════════════════════════════════════
#  RESULT CARD (styled with dynamic colour borders)
# ═══════════════════════════════════════════════════════════════════

class ResultCard(QFrame):
    def __init__(self, class_name, confidence, shape_name=None, parent=None):
        super().__init__(parent)
        self.setObjectName("resultCard")
        self.setStyleSheet("""
            ResultCard {
                background: #111827;
                border-left: 4px solid #3b82f6;
                border-radius: 8px;
            }
            QLabel { background: transparent; border: none; }
        """)

        # pick colour based on confidence
        if confidence >= 0.9:
            colour = "#10b981"
        elif confidence >= 0.7:
            colour = "#f59e0b"
        else:
            colour = "#ef4444"

        self.setStyleSheet(f"""
            ResultCard {{
                background: #111827;
                border-left: 4px solid {colour};
                border-radius: 8px;
            }}
            QLabel {{ background: transparent; border: none; }}
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)

        icon = QLabel("[SIGN]")
        icon.setStyleSheet("font-size: 16px; color: #94a3b8;")
        layout.addWidget(icon)

        info = QVBoxLayout()
        info.setSpacing(2)
        name_lbl = QLabel(class_name)
        name_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #f1f5f9;")
        info.addWidget(name_lbl)

        if shape_name:
            shape_lbl = QLabel(f"Shape: {shape_name}")
            shape_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")
            info.addWidget(shape_lbl)

        layout.addLayout(info, 1)

        conf_lbl = QLabel(f"{confidence:.1%}")
        conf_lbl.setStyleSheet(f"""
            background: {colour}; color: white; border-radius: 6px;
            padding: 4px 10px; font-weight: 600; font-size: 11px;
        """)
        conf_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(conf_lbl)


# ═══════════════════════════════════════════════════════════════════
#  WORKER THREADS
# ═══════════════════════════════════════════════════════════════════

class ModelLoadWorker(QThread):
    done = Signal(object, object, object)
    error = Signal(str)

    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def run(self):
        try:
            import joblib
            rm = joblib.load(os.path.join(self.directory, "recog_model.pkl"))
            sm = joblib.load(os.path.join(self.directory, "shape_model.pkl"))
            sc = joblib.load(os.path.join(self.directory, "scaler.pkl"))
            self.done.emit(rm, sm, sc)
        except Exception as e:
            self.error.emit(str(e))


class PredictWorker(QThread):
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, path, rm, sm, sc):
        super().__init__()
        self.path = path
        self.rm = rm
        self.sm = sm
        self.sc = sc

    def run(self):
        try:
            from skimage.feature import hog
            img = cv2.imread(self.path)
            if img is None:
                raise ValueError("Could not read image.")

            t0 = time.time()
            detections = detect_traffic_signs(img)
            if not detections:
                self.error.emit("No traffic signs detected. Try an image with clearer sign visibility.")
                return

            annotated = img.copy()
            results = []

            for det in detections:
                crop = cv2.resize(det["crop"], (40, 40))
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

                feat = hog(gray, orientations=9, pixels_per_cell=(5, 5),
                           cells_per_block=(2, 2), block_norm='L2-Hys')

                sf = self._shape_feature(crop)
                shape_id = int(self.sm.predict([sf])[0])
                shape_name = SHAPE_LABELS[shape_id] if 0 <= shape_id < len(SHAPE_LABELS) else "unknown"

                feat_scaled = self.sc.transform(feat.reshape(1, -1))
                cls_id = int(self.rm.predict(feat_scaled)[0])
                probs = self.rm.predict_proba(feat_scaled)[0]
                conf = float(probs[cls_id])

                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label_text = f"{GTSRB_CLASSES.get(cls_id, f'ID {cls_id}')} ({conf:.0%})"
                cv2.putText(annotated, label_text, (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                results.append({
                    "name": GTSRB_CLASSES.get(cls_id, f"ID {cls_id}"),
                    "conf": conf,
                    "shape": shape_name,
                    "bbox": det["bbox"],
                })

            elapsed = (time.time() - t0) * 1000
            self.done.emit({"results": results, "img": annotated, "time": elapsed})
        except Exception:
            self.error.emit(traceback.format_exc())

    def _shape_feature(self, img_bgr, n=64):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        m_r1 = cv2.inRange(hsv, (0, 25, 30), (12, 250, 200))
        m_r2 = cv2.inRange(hsv, (150, 25, 30), (180, 250, 200))
        m_red = cv2.bitwise_or(m_r1, m_r2)
        m_blue = cv2.inRange(hsv, (95, 70, 56), (130, 250, 128))
        img_f = img_bgr.astype(np.float32)
        R, G, B = img_f[:, :, 2], img_f[:, :, 1], img_f[:, :, 0]
        achromatic = (np.abs(R - G) + np.abs(G - B) + np.abs(B - R)) / 60.0
        m_white = (achromatic < 1).astype(np.uint8) * 255
        mask = cv2.bitwise_or(m_red, cv2.bitwise_or(m_blue, m_white))
        k = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return np.zeros(n, dtype=np.float32)
        cnt = max(cnts, key=cv2.contourArea).squeeze()
        if cnt.ndim == 1:
            cnt = cnt[np.newaxis, :]
        idx = np.linspace(0, len(cnt) - 1, n, dtype=int)
        pts = cnt[idx]
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            return np.zeros(n, dtype=np.float32)
        dx = np.minimum(pts[:, 0] - x, (x + w) - pts[:, 0]) / w
        dy = np.minimum(pts[:, 1] - y, (y + h) - pts[:, 1]) / h
        return np.minimum(dx, dy)


class SIFTWorker(QThread):
    done = Signal(dict)
    error = Signal(str)

    def __init__(self, template_path, query_path, match_ratio=0.75, min_matches=10):
        super().__init__()
        self.template_path = template_path
        self.query_path = query_path
        self.match_ratio = match_ratio
        self.min_matches = min_matches

    def run(self):
        try:
            t0 = time.time()
            template = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
            query = cv2.imread(self.query_path, cv2.IMREAD_GRAYSCALE)

            if template is None or query is None:
                self.error.emit("Could not read one or both images.")
                return

            sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3,
                                   contrastThreshold=0.04,
                                   edgeThreshold=10, sigma=1.6)

            kp1, des1 = sift.detectAndCompute(template, None)
            kp2, des2 = sift.detectAndCompute(query, None)

            if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
                self.error.emit("Not enough SIFT keypoints found in one or both images.")
                return

            # FLANN requires float32 descriptors
            des1 = np.asarray(des1, dtype=np.float32)
            des2 = np.asarray(des2, dtype=np.float32)

            # FLANN matcher
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)

            # Safely call knnMatch - handle case where k > available descriptors
            k = min(2, len(des2))
            if k < 2:
                self.error.emit("Not enough descriptors in query image for matching (need >= 2).")
                return

            matches = flann.knnMatch(des1, des2, k=k)

            good_matches = []
            for m_n in matches:
                if len(m_n) == 2:
                    m, n = m_n
                    if m.distance < self.match_ratio * n.distance:
                        good_matches.append(m)
                elif len(m_n) == 1:
                    good_matches.append(m_n[0])

            exists = len(good_matches) >= self.min_matches

            # Homography + visualization
            homography_img = None
            inliers = 0
            match_mask = None

            if len(good_matches) >= 4:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if M is not None and mask is not None:
                    inliers = int(mask.sum())
                    match_mask = mask.ravel().tolist()
                    h_t, w_t = template.shape
                    pts = np.float32([[0, 0], [0, h_t - 1], [w_t - 1, h_t - 1], [w_t - 1, 0]]).reshape(-1, 1, 2)
                    dst = cv2.perspectiveTransform(pts, M)
                    query_color = cv2.cvtColor(query, cv2.COLOR_GRAY2BGR)
                    homography_img = cv2.polylines(query_color.copy(), [np.int32(dst)], True, (0, 255, 0), 3, cv2.LINE_AA)

            # Build match visualization
            query_color = cv2.cvtColor(query, cv2.COLOR_GRAY2BGR)
            if match_mask is not None:
                draw_params = dict(
                    matchColor=(0, 255, 0),
                    singlePointColor=(255, 0, 0),
                    matchesMask=match_mask,
                    flags=cv2.DrawMatchesFlags_DEFAULT,
                )
                match_vis = cv2.drawMatches(template, kp1, query_color, kp2,
                                            good_matches, None, **draw_params)
            else:
                match_vis = cv2.drawMatches(template, kp1, query_color, kp2,
                                            good_matches, None,
                                            matchColor=(0, 255, 0),
                                            singlePointColor=(255, 0, 0))

            elapsed = (time.time() - t0) * 1000

            self.done.emit({
                "exists": exists,
                "total_kp1": len(kp1),
                "total_kp2": len(kp2),
                "good_matches": len(good_matches),
                "inliers": inliers,
                "match_ratio": (len(good_matches) / len(matches) * 100) if matches else 0,
                "match_visualization": match_vis,
                "homography_img": homography_img,
                "time_ms": elapsed,
            })

        except Exception:
            self.error.emit(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════
#  TAB 1: DETECTION & RECOGNITION
# ═══════════════════════════════════════════════════════════════════

class DetectionTab(QWidget):
    def __init__(self):
        super().__init__()
        self.rm = self.sm = self.sc = None
        self._setup_ui()

    def _setup_ui(self):
        main = QHBoxLayout(self)
        main.setSpacing(16)
        main.setContentsMargins(16, 16, 16, 16)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── LEFT ──
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left.setSpacing(16)
        left.setContentsMargins(0, 0, 8, 0)
        left.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Model card
        model_content = QVBoxLayout()
        model_content.setSpacing(10)
        model_content.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.btn_load = QPushButton("Load Models from Folder")
        self.btn_load.setObjectName("primary")
        self.btn_load.clicked.connect(self._open_model_dir)
        model_content.addWidget(self.btn_load)

        self.lbl_status = QLabel("Status: Models Not Loaded")
        self.lbl_status.setStyleSheet("color: #94a3b8; font-size: 12px;")
        model_content.addWidget(self.lbl_status)

        model_card, _ = make_card("Model Configuration", model_content)
        left.addWidget(model_card)

        # Image card
        img_content = QVBoxLayout()
        img_content.setSpacing(10)
        img_content.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.drop_area = DropArea("Drop traffic sign image here")
        img_content.addWidget(self.drop_area)

        btn_row = QHBoxLayout()
        self.btn_predict = QPushButton("Run Detection & Classification")
        self.btn_predict.setObjectName("success")
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self._start_prediction)
        btn_row.addWidget(self.btn_predict)

        self.spinner = LoadingSpinner(size=24)
        btn_row.addWidget(self.spinner)
        btn_row.addStretch()
        img_content.addLayout(btn_row)

        img_card, _ = make_card("Input Image", img_content)
        left.addWidget(img_card)

        # Settings card
        settings_content = QFormLayout()
        settings_content.setSpacing(10)

        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(100, 5000)
        self.min_area_spin.setValue(400)
        self.min_area_spin.setSingleStep(50)
        settings_content.addRow("Min Area:", self.min_area_spin)

        self.aspect_spin = QSpinBox()
        self.aspect_spin.setRange(10, 50)
        self.aspect_spin.setValue(20)
        self.aspect_spin.setSingleStep(5)
        settings_content.addRow("Max Aspect (x10):", self.aspect_spin)

        settings_widget = QWidget()
        settings_widget.setLayout(settings_content)
        settings_wrapper = QVBoxLayout()
        settings_wrapper.addWidget(settings_widget)
        settings_card, _ = make_card("Detection Settings", settings_wrapper)
        left.addWidget(settings_card)

        left.addStretch()
        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # ── RIGHT ──
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.setSpacing(16)
        right.setContentsMargins(8, 0, 0, 0)
        right.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Results card
        results_content = QVBoxLayout()
        results_content.setSpacing(10)
        results_content.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.result_annotated = DropArea("Annotated result will appear here", accept_drop=False)
        self.result_annotated.setMinimumHeight(280)
        results_content.addWidget(self.result_annotated)

        self.results_container = QVBoxLayout()
        self.results_container.setSpacing(8)
        results_content.addLayout(self.results_container)

        metrics = QHBoxLayout()
        self.lbl_time = QLabel("Time: --")
        self.lbl_time.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_count = QLabel("Detections: --")
        self.lbl_count.setStyleSheet("color: #94a3b8; font-size: 12px;")
        metrics.addWidget(self.lbl_time)
        metrics.addWidget(self.lbl_count)
        metrics.addStretch()
        results_content.addLayout(metrics)

        results_card, _ = make_card("Detection Results", results_content)
        right.addWidget(results_card)

        # Log card
        log_content = QVBoxLayout()
        log_content.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setMaximumHeight(150)
        log_content.addWidget(self.log_txt)
        log_card, _ = make_card("Operation Log", log_content)
        right.addWidget(log_card)

        right.addStretch()
        right_scroll.setWidget(right_widget)
        splitter.addWidget(right_scroll)

        splitter.setSizes([400, 600])
        main.addWidget(splitter)

    def _log(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.log_txt.append(f"[{timestamp}] {msg}")

    def _open_model_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Model Directory")
        if d:
            self._log(f"Loading models from: {d}")
            self._l_worker = ModelLoadWorker(d)
            self._l_worker.done.connect(self._on_loaded)
            self._l_worker.error.connect(self._on_load_error)
            self._l_worker.start()

    def _on_loaded(self, rm, sm, sc):
        self.rm, self.sm, self.sc = rm, sm, sc
        self.lbl_status.setText("Models Loaded Successfully")
        self.lbl_status.setStyleSheet("color: #10b981; font-weight: 600; font-size: 12px;")
        self.btn_predict.setEnabled(True)
        self._log("Models loaded (Recognition + Shape + Scaler)")

    def _on_load_error(self, e):
        self.lbl_status.setText("Load Failed")
        self.lbl_status.setStyleSheet("color: #ef4444; font-weight: 600; font-size: 12px;")
        QMessageBox.critical(self, "Error", f"Failed to load models:\n{e}")
        self._log(f"ERROR: {e}")

    def _start_prediction(self):
        if not self.drop_area.has_image():
            QMessageBox.warning(self, "No Image", "Please load an image first.")
            return

        self.btn_predict.setEnabled(False)
        self.spinner.start()
        self._log("Starting detection & classification...")

        # Clear previous results
        while self.results_container.count() > 0:
            item = self.results_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._p_worker = PredictWorker(self.drop_area.get_path(), self.rm, self.sm, self.sc)
        self._p_worker.done.connect(self._on_prediction_done)
        self._p_worker.error.connect(self._on_prediction_error)
        self._p_worker.start()

    def _on_prediction_done(self, data):
        self.btn_predict.setEnabled(True)
        self.spinner.stop()

        results = data["results"]
        annotated = data["img"]
        elapsed = data["time"]

        self.result_annotated.set_cv_image(annotated)
        self.lbl_time.setText(f"Time: {elapsed:.1f}ms")
        self.lbl_count.setText(f"Detections: {len(results)}")

        for r in results:
            card = ResultCard(r["name"], r["conf"], r.get("shape"))
            self.results_container.addWidget(card)
            self._log(f"Detected: {r['name']} | Conf: {r['conf']:.2%} | Shape: {r.get('shape', 'N/A')}")

        self._log(f"Completed {len(results)} detection(s) in {elapsed:.1f}ms")

    def _on_prediction_error(self, err):
        self.btn_predict.setEnabled(True)
        self.spinner.stop()
        self._log(f"ERROR: {err}")
        QMessageBox.warning(self, "Prediction Failed", err)


# ═══════════════════════════════════════════════════════════════════
#  TAB 2: SIFT FEATURE MATCHING
# ═══════════════════════════════════════════════════════════════════

class SIFTTab(QWidget):
    def __init__(self):
        super().__init__()
        self._setup_ui()

    def _setup_ui(self):
        main = QHBoxLayout(self)
        main.setSpacing(16)
        main.setContentsMargins(16, 16, 16, 16)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── LEFT ──
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left.setSpacing(16)
        left.setContentsMargins(0, 0, 8, 0)
        left.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Template card
        tmpl_content = QVBoxLayout()
        tmpl_content.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.template_drop = DropArea("Drop template / reference image")
        tmpl_content.addWidget(self.template_drop)
        tmpl_card, _ = make_card("Template Image (Object to Find)", tmpl_content)
        left.addWidget(tmpl_card)

        # Query card
        qry_content = QVBoxLayout()
        qry_content.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.query_drop = DropArea("Drop query / scene image")
        qry_content.addWidget(self.query_drop)
        qry_card, _ = make_card("Query Image (Search In)", qry_content)
        left.addWidget(qry_card)

        # Settings card
        settings_form = QFormLayout()
        settings_form.setSpacing(12)

        self.ratio_slider = QSlider(Qt.Orientation.Horizontal)
        self.ratio_slider.setRange(50, 95)
        self.ratio_slider.setValue(75)
        self.ratio_slider.valueChanged.connect(self._update_ratio_label)
        ratio_row = QHBoxLayout()
        ratio_row.addWidget(self.ratio_slider)
        self.lbl_ratio_value = QLabel("0.75")
        self.lbl_ratio_value.setStyleSheet("color: #94a3b8; min-width: 40px;")
        ratio_row.addWidget(self.lbl_ratio_value)
        settings_form.addRow("Match Ratio:", ratio_row)

        self.min_matches_spin = QSpinBox()
        self.min_matches_spin.setRange(4, 100)
        self.min_matches_spin.setValue(10)
        settings_form.addRow("Min Good Matches:", self.min_matches_spin)

        settings_widget = QWidget()
        settings_widget.setLayout(settings_form)
        settings_wrapper = QVBoxLayout()
        settings_wrapper.addWidget(settings_widget)
        settings_card, _ = make_card("SIFT Matching Settings", settings_wrapper)
        left.addWidget(settings_card)

        # Action buttons
        btn_row = QHBoxLayout()
        self.btn_match = QPushButton("Run SIFT Matching")
        self.btn_match.setObjectName("primary")
        self.btn_match.clicked.connect(self._start_matching)
        btn_row.addWidget(self.btn_match)

        self.spinner = LoadingSpinner(size=24)
        btn_row.addWidget(self.spinner)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self._clear_all)
        btn_row.addWidget(self.btn_clear)
        btn_row.addStretch()

        left.addLayout(btn_row)
        left.addStretch()

        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # ── RIGHT ──
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.setSpacing(16)
        right.setContentsMargins(8, 0, 0, 0)
        right.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Verdict card
        verdict_content = QVBoxLayout()
        verdict_content.setSpacing(12)
        verdict_content.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.verdict_lbl = QLabel("Waiting for images...")
        self.verdict_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_lbl.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #94a3b8; background: transparent; border: none; padding: 20px;"
        )
        self.verdict_lbl.setWordWrap(True)
        verdict_content.addWidget(self.verdict_lbl)

        stats_grid = QGridLayout()
        stats_grid.setSpacing(8)

        self.stat_kp1 = QLabel("Template Keypoints: --")
        self.stat_kp2 = QLabel("Query Keypoints: --")
        self.stat_good = QLabel("Good Matches: --")
        self.stat_ratio = QLabel("Match Ratio: --")
        self.stat_inliers = QLabel("Inliers: --")
        self.stat_time = QLabel("Processing Time: --")

        for i, lbl in enumerate([self.stat_kp1, self.stat_kp2, self.stat_good,
                                  self.stat_ratio, self.stat_inliers, self.stat_time]):
            lbl.setStyleSheet("font-size: 12px; color: #94a3b8; background: transparent; border: none;")
            stats_grid.addWidget(lbl, i // 2, i % 2)

        verdict_content.addLayout(stats_grid)
        verdict_card, _ = make_card("Matching Verdict", verdict_content)
        right.addWidget(verdict_card)

        # Visualization card
        vis_content = QVBoxLayout()
        vis_content.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.vis_drop = DropArea("Match visualization will appear here", accept_drop=False)
        self.vis_drop.setMinimumHeight(350)
        vis_content.addWidget(self.vis_drop)
        vis_card, _ = make_card("Match Visualization", vis_content)
        right.addWidget(vis_card)

        right.addStretch()
        right_scroll.setWidget(right_widget)
        splitter.addWidget(right_scroll)

        splitter.setSizes([420, 580])
        main.addWidget(splitter)

    def _update_ratio_label(self, val):
        self.lbl_ratio_value.setText(f"{val / 100:.2f}")

    def _start_matching(self):
        if not self.template_drop.has_image() or not self.query_drop.has_image():
            QMessageBox.warning(self, "Missing Images", "Please load both template and query images.")
            return

        self.btn_match.setEnabled(False)
        self.spinner.start()
        self.verdict_lbl.setText("Processing...")
        self.verdict_lbl.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #3b82f6; background: transparent; border: none; padding: 20px;"
        )

        ratio = self.ratio_slider.value() / 100.0
        min_matches = self.min_matches_spin.value()

        self._worker = SIFTWorker(self.template_drop.get_path(),
                                  self.query_drop.get_path(),
                                  match_ratio=ratio,
                                  min_matches=min_matches)
        self._worker.done.connect(self._on_match_done)
        self._worker.error.connect(self._on_match_error)
        self._worker.start()

    def _on_match_done(self, data):
        self.btn_match.setEnabled(True)
        self.spinner.stop()

        exists = data["exists"]
        total_kp1 = data["total_kp1"]
        total_kp2 = data["total_kp2"]
        good = data["good_matches"]
        ratio_val = data["match_ratio"]
        inliers = data["inliers"]
        time_ms = data["time_ms"]
        match_vis = data["match_visualization"]
        homography = data["homography_img"]

        self.stat_kp1.setText(f"Template Keypoints: {total_kp1}")
        self.stat_kp2.setText(f"Query Keypoints: {total_kp2}")
        self.stat_good.setText(f"Good Matches: {good}")
        self.stat_ratio.setText(f"Match Ratio: {ratio_val:.1f}%")
        self.stat_inliers.setText(f"Inliers: {inliers}")
        self.stat_time.setText(f"Time: {time_ms:.1f}ms")

        if homography is not None:
            self.vis_drop.set_cv_image(homography)
        else:
            self.vis_drop.set_cv_image(match_vis)

        if exists:
            self.verdict_lbl.setText("OBJECT EXISTS IN QUERY IMAGE")
            self.verdict_lbl.setStyleSheet(
                "font-size: 20px; font-weight: 800; color: #10b981; background: transparent; border: none; padding: 20px;"
            )
        else:
            if good < self.min_matches_spin.value():
                self.verdict_lbl.setText(f"OBJECT NOT FOUND\n(Only {good} good matches, need >= {self.min_matches_spin.value()})")
            else:
                self.verdict_lbl.setText("OBJECT NOT FOUND")
            self.verdict_lbl.setStyleSheet(
                "font-size: 20px; font-weight: 800; color: #ef4444; background: transparent; border: none; padding: 20px;"
            )

    def _on_match_error(self, err):
        self.btn_match.setEnabled(True)
        self.spinner.stop()
        self.verdict_lbl.setText("Error during matching")
        self.verdict_lbl.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #ef4444; background: transparent; border: none; padding: 20px;"
        )
        QMessageBox.critical(self, "Matching Error", err)

    def _clear_all(self):
        self.template_drop.clear()
        self.query_drop.clear()
        self.vis_drop.clear()
        self.verdict_lbl.setText("Waiting for images...")
        self.verdict_lbl.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #94a3b8; background: transparent; border: none; padding: 20px;"
        )
        self.stat_kp1.setText("Template Keypoints: --")
        self.stat_kp2.setText("Query Keypoints: --")
        self.stat_good.setText("Good Matches: --")
        self.stat_ratio.setText("Match Ratio: --")
        self.stat_inliers.setText("Inliers: --")
        self.stat_time.setText("Processing Time: --")


# ═══════════════════════════════════════════════════════════════════
#  TAB 3: ABOUT
# ═══════════════════════════════════════════════════════════════════

class AboutTab(QWidget):
    def __init__(self):
        super().__init__()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(20)

        icon = QLabel("TRAFFIC SIGN AI")
        icon.setStyleSheet("font-size: 20px; font-weight: 800; color: #3b82f6; background: transparent; border: none;")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)

        title = QLabel(APP_NAME)
        font = QFont()
        font.setPointSize(18)
        font.setBold(True)
        title.setFont(font)
        title.setStyleSheet("color: #f8fafc; background: transparent; border: none;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        version = QLabel(f"Version {APP_VERSION}")
        version.setStyleSheet("color: #64748b; font-size: 13px; background: transparent; border: none;")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(version)

        desc = QTextEdit()
        desc.setReadOnly(True)
        desc.setMaximumWidth(600)
        desc.setMaximumHeight(300)
        desc.setHtml("""
        <p style="color:#94a3b8; line-height:1.6;">
        <b style="color:#e2e8f0;">Traffic Sign AI Studio</b> is a comprehensive computer vision
        application for traffic sign detection, recognition, and feature matching.<br><br>
        <b style="color:#e2e8f0;">Features:</b><br>
        - Color-based Detection with HSV filtering<br>
        - XGBoost Classification (43 traffic sign classes)<br>
        - Shape Classification (Circle, Triangle, Rectangle, Octagon)<br>
        - SIFT Feature Matching with FLANN + RANSAC<br>
        - Modern dark GUI with drag-and-drop support<br><br>
        <b style="color:#e2e8f0;">Pipeline:</b><br>
        Input Image -> HSV Detection -> ROI Extraction -> HOG/LSS/LBP Features ->
        StandardScaler -> XGBoost -> Class + Confidence
        </p>
        """)
        layout.addWidget(desc, alignment=Qt.AlignmentFlag.AlignCenter)

        credits = QLabel("Built with PySide6 | OpenCV | scikit-image | XGBoost")
        credits.setStyleSheet("color: #475569; font-size: 11px; background: transparent; border: none;")
        credits.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(credits)

        layout.addStretch()


# ═══════════════════════════════════════════════════════════════════
#  SPLASH SCREEN
# ═══════════════════════════════════════════════════════════════════

class SplashScreen(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(500, 300)

        screen = QApplication.primaryScreen().geometry()
        self.move((screen.width() - 500) // 2, (screen.height() - 300) // 2)

        self._setup_ui()
        self._fade_in()

    def _setup_ui(self):
        self.container = QFrame(self)
        self.container.setGeometry(0, 0, 500, 300)
        self.container.setStyleSheet("""
            QFrame { background: #111827; border: 1px solid #1e293b; border-radius: 16px; }
        """)

        layout = QVBoxLayout(self.container)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(16)

        title = QLabel(APP_NAME)
        font = QFont()
        font.setPointSize(18)
        font.setBold(True)
        title.setFont(font)
        title.setStyleSheet("color: #f8fafc; background: transparent; border: none;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel("Detection | Recognition | SIFT Matching")
        subtitle.setStyleSheet("font-size: 13px; color: #94a3b8; background: transparent; border: none;")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(subtitle)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(300)
        self.progress.setStyleSheet("""
            QProgressBar { border: none; border-radius: 4px; background: #1e293b; height: 6px; }
            QProgressBar::chunk { border-radius: 4px; background: #3b82f6; }
        """)
        layout.addWidget(self.progress)

        self.status = QLabel("Initializing...")
        self.status.setStyleSheet("font-size: 11px; color: #64748b; background: transparent; border: none;")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status)

    def _fade_in(self):
        self._opacity_eff = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity_eff)
        self._anim = QPropertyAnimation(self._opacity_eff, b"opacity")
        self._anim.setDuration(500)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.start()

    def fade_out_and_close(self, on_finished):
        self._anim = QPropertyAnimation(self._opacity_eff, b"opacity")
        self._anim.setDuration(400)
        self._anim.setStartValue(1.0)
        self._anim.setEndValue(0.0)
        self._anim.setEasingCurve(QEasingCurve.InCubic)
        self._anim.finished.connect(on_finished)
        self._anim.start()

    def set_progress(self, val, text):
        self.progress.setValue(val)
        self.status.setText(text)
        QApplication.processEvents()


# ═══════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setStyleSheet(STYLE_SHEET)
        self.resize(1400, 900)
        self.setMinimumSize(1000, 700)

        self._setup_ui()
        self._setup_menubar()
        self._setup_statusbar()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header bar
        header = QFrame()
        header.setStyleSheet("background: #111827; border-bottom: 1px solid #1e293b;")
        header.setFixedHeight(52)
        hdr = QHBoxLayout(header)
        hdr.setContentsMargins(20, 0, 20, 0)

        logo = QLabel("Traffic Sign AI Studio")
        logo.setStyleSheet("font-size: 16px; font-weight: 700; color: #f8fafc; background: transparent; border: none;")
        hdr.addWidget(logo)
        hdr.addStretch()

        layout.addWidget(header)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        self.detection_tab = DetectionTab()
        self.sift_tab = SIFTTab()
        self.about_tab = AboutTab()

        self.tabs.addTab(self.detection_tab, "Detection & Recognition")
        self.tabs.addTab(self.sift_tab, "SIFT Feature Matching")
        self.tabs.addTab(self.about_tab, "About")

        layout.addWidget(self.tabs, 1)

    def _setup_menubar(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("""
            QMenuBar { background: #111827; color: #e2e8f0; border-bottom: 1px solid #1e293b; }
            QMenuBar::item:selected { background: #1e293b; border-radius: 4px; }
            QMenu { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 6px; }
            QMenu::item:selected { background: #3b82f6; border-radius: 4px; }
        """)

        file_menu = menubar.addMenu("File")
        file_menu.addAction("Exit", self.close, "Ctrl+Q")

        view_menu = menubar.addMenu("View")
        view_menu.addAction("Detection Tab", lambda: self.tabs.setCurrentIndex(0), "Ctrl+1")
        view_menu.addAction("SIFT Tab", lambda: self.tabs.setCurrentIndex(1), "Ctrl+2")
        view_menu.addAction("About Tab", lambda: self.tabs.setCurrentIndex(2), "Ctrl+3")

        help_menu = menubar.addMenu("Help")
        help_menu.addAction("Keyboard Shortcuts", self._show_shortcuts)

    def _setup_statusbar(self):
        self.status = QStatusBar()
        self.status.setStyleSheet("background: #111827; color: #64748b; border-top: 1px solid #1e293b;")
        self.status.showMessage("Ready")
        self.setStatusBar(self.status)

    def _show_shortcuts(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("Keyboard Shortcuts")
        msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText("""
        <table cellpadding="6">
        <tr><td><b>Ctrl+O</b></td><td>Load models</td></tr>
        <tr><td><b>Ctrl+R</b></td><td>Run detection</td></tr>
        <tr><td><b>Ctrl+M</b></td><td>Run SIFT matching</td></tr>
        <tr><td><b>Ctrl+1</b></td><td>Switch to Detection tab</td></tr>
        <tr><td><b>Ctrl+2</b></td><td>Switch to SIFT tab</td></tr>
        <tr><td><b>Ctrl+Q</b></td><td>Exit application</td></tr>
        </table>
        """)
        msg.exec()

    def keyPressEvent(self, event):
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            key = event.key()
            if key == Qt.Key.Key_O:
                self.detection_tab._open_model_dir()
                return
            elif key == Qt.Key.Key_R:
                self.detection_tab._start_prediction()
                return
            elif key == Qt.Key.Key_M:
                self.sift_tab._start_matching()
                return
            elif key == Qt.Key.Key_1:
                self.tabs.setCurrentIndex(0)
                return
            elif key == Qt.Key.Key_2:
                self.tabs.setCurrentIndex(1)
                return
            elif key == Qt.Key.Key_Q:
                self.close()
                return
        super().keyPressEvent(event)


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═════════════════════════════════════════════════════════════════==

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Splash screen
    splash = SplashScreen()
    splash.show()
    splash.set_progress(10, "Loading libraries...")

    splash.set_progress(40, "Importing OpenCV...")
    import cv2

    splash.set_progress(60, "Importing scikit-image...")
    try:
        from skimage.feature import hog
    except ImportError:
        pass

    splash.set_progress(80, "Importing XGBoost...")
    try:
        import xgboost
    except ImportError:
        pass

    splash.set_progress(95, "Building interface...")
    window = MainWindow()
    splash.set_progress(100, "Ready!")

    def show_main():
        splash.close()
        window.show()

    QTimer.singleShot(300, lambda: splash.fade_out_and_close(show_main))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()