"""Native canvas and lazy thumbnail timeline for the annotation studio."""
from functools import lru_cache

from PyQt6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImageReader, QPainter, QPen, QPixmap, QIcon
from PyQt6.QtWidgets import QWidget


class FrameModel(QAbstractListModel):
    def __init__(self, files, keys):
        super().__init__()
        self.files, self.keys = files, keys
        self.samples, self.marks = set(), set()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.keys)

    @staticmethod
    @lru_cache(maxsize=240)
    def icon(path):
        reader = QImageReader(str(path))
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(QSize(92, 54), Qt.AspectRatioMode.KeepAspectRatio))
        return QIcon(QPixmap.fromImage(reader.read()))

    def data(self, index, role):
        if not index.isValid():
            return None
        key = self.keys[index.row()]
        if role == Qt.ItemDataRole.DecorationRole:
            return self.icon(self.files[key])
        if role == Qt.ItemDataRole.DisplayRole:
            return f"{index.row()+1}" + ("  ●" if key in self.samples else "") + ("  ⚑" if key in self.marks else "")
        if role == Qt.ItemDataRole.ToolTipRole:
            return key


class Canvas(QWidget):
    changed = pyqtSignal(object)
    selectedChanged = pyqtSignal(object)
    zoomChanged = pyqtSignal(float)
    status = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 210)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.picture = QPixmap()
        self.boxes, self.colors = {}, {}
        self.label = None
        self.selected = None
        self.zoom = 1.
        self.offset = QPointF()
        self.corner = self.cursor_point = self.handle = self.pan = None
        self.preview = None
        self.editable = self.overlays = True
        self.setCursor(Qt.CursorShape.CrossCursor)

    def cancel(self):
        self.corner = self.handle = self.preview = self.pan = self.cursor_point = None
        self.update()

    def set_frame(self, path):
        self.cancel()
        self.picture = QPixmap(str(path))
        if self.picture.isNull():
            self.status.emit(f"Could not load {path.name}")
        self.update()

    def scale(self):
        if self.picture.isNull():
            return 1.
        return self.zoom * min(self.width()/self.picture.width(), self.height()/self.picture.height())

    def origin(self):
        scale = self.scale()
        return QPointF((self.width()-self.picture.width()*scale)/2,
                       (self.height()-self.picture.height()*scale)/2) + self.offset

    def image_point(self, screen, clip=False):
        if self.picture.isNull():
            return None
        p = (screen-self.origin())/self.scale()
        w,h = self.picture.width(),self.picture.height()
        if not clip and not (0<=p.x()<=w and 0<=p.y()<=h):
            return None
        return QPointF(max(0,min(w,round(p.x()))),max(0,min(h,round(p.y()))))

    def screen(self, point):
        return self.origin() + point*self.scale()

    def set_zoom(self, value, focus=None):
        focus = focus if focus is not None else QPointF(self.rect().center())
        old = (focus-self.origin())/self.scale()
        self.zoom = max(.5,min(12.,value))
        self.offset += focus-self.screen(old)
        if self.zoom == 1:
            self.offset = QPointF()
        self.zoomChanged.emit(self.zoom)
        self.update()

    def selected_box(self):
        if not self.selected:
            return None
        name, idx = self.selected
        items = self.boxes.get(name) or []
        return items[idx] if 0 <= idx < len(items) else None

    def box_handles(self, box):
        x, y, w, h = box
        return [(i, j, self.screen(QPointF(x + i * w / 2, y + j * h / 2)))
                for i, j in ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1))]

    def handles(self):
        box = self.preview if self.handle is not None else self.selected_box()
        return self.box_handles(box) if box else []

    def hit(self, p):
        candidates = []
        if self.selected:
            candidates.append(self.selected)
        if self.label and self.label in self.boxes:
            for idx in range(len(self.boxes[self.label])):
                if (self.label, idx) != self.selected:
                    candidates.append((self.label, idx))
        for name, items in self.boxes.items():
            if name != self.label:
                for idx in range(len(items)):
                    candidates.append((name, idx))
        best = None
        best_dist = 10
        for name, idx in candidates:
            items = self.boxes.get(name) or []
            if not (0 <= idx < len(items)):
                continue
            for i, j, pos in self.box_handles(items[idx]):
                dist = (pos - p).manhattanLength()
                if dist < best_dist:
                    best_dist = dist
                    best = (name, idx, (i, j))
        return best

    def paintEvent(self, event):
        p=QPainter(self)
        p.fillRect(self.rect(), QColor("#101419"))
        if self.picture.isNull():
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        image=QRectF(self.origin(),self.picture.size().toSizeF()*self.scale())
        p.drawPixmap(image,self.picture,QRectF(self.picture.rect()))
        if not self.overlays:
            return
        for name, color in self.colors.items():
            items = self.boxes.get(name) or []
            ink = QColor(color)
            for idx, item_box in enumerate(items):
                is_sel = self.selected == (name, idx)
                box = self.preview if is_sel and self.handle is not None and self.preview is not None else item_box
                x, y, w, h = box
                rect = QRectF(self.screen(QPointF(x, y)), self.screen(QPointF(x + w, y + h)))
                p.setPen(QPen(ink, 3 if is_sel else 2))
                p.drawRect(rect)
                tag_text = f"{name} #{idx + 1}" if len(items) > 1 else name
                label = QRectF(rect.left(), max(image.top(), rect.top() - 18), p.fontMetrics().horizontalAdvance(tag_text) + 9, 18)
                p.fillRect(label, ink)
                p.setPen(QColor("#111111" if ink.lightnessF() > .57 else "white"))
                p.drawText(label, Qt.AlignmentFlag.AlignCenter, tag_text)
        if self.corner is not None and self.preview is not None and self.label in self.colors:
            x, y, w, h = self.preview
            rect = QRectF(self.screen(QPointF(x, y)), self.screen(QPointF(x + w, y + h)))
            p.setPen(QPen(QColor(self.colors[self.label]), 2, Qt.PenStyle.DashLine))
            p.drawRect(rect)
        if self.editable and self.corner is None:
            for _,_,pos in self.handles():
                p.fillRect(QRectF(pos.x()-3,pos.y()-3,6,6),QColor("white"))
        if self.editable and self.cursor_point is not None:
            pos=self.screen(self.cursor_point)
            p.setPen(QPen(QColor("#dedede"),1,Qt.PenStyle.DashLine))
            p.drawLine(QPointF(image.left(),pos.y()),QPointF(image.right(),pos.y()))
            p.drawLine(QPointF(pos.x(),image.top()),QPointF(pos.x(),image.bottom()))

    def mousePressEvent(self,e):
        self.setFocus()
        if e.button()==Qt.MouseButton.MiddleButton or (e.button()==Qt.MouseButton.LeftButton and e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.pan=(e.position(),QPointF(self.offset))
            return
        if not self.editable or not self.overlays or not self.label or e.button()!=Qt.MouseButton.LeftButton:
            return
        point=self.image_point(e.position(),self.corner is not None)
        if point is None:
            return
        if self.corner is None:
            found=self.hit(e.position())
            if found is None:
                self.corner=point
            else:
                name,idx,handle=found
                if self.selected!=(name,idx):
                    self.selected=(name,idx)
                    self.label=name
                    self.selectedChanged.emit(self.selected)
                self.handle=handle
                self.preview=list(self.boxes[name][idx])
        else:
            rect=QRectF(self.corner,point).normalized()
            if rect.width() and rect.height():
                target=self.label
                self.cancel()
                self.changed.emit((target,None,list(rect.getRect())))
        self.update()

    def update_resize(self,point):
        box=self.selected_box()
        if not box:
            return
        x,y,w,h=box
        i,j=self.handle
        left=min(point.x(),x+w-1) if i==0 else x
        right=max(point.x(),x+1) if i==2 else x+w
        top=min(point.y(),y+h-1) if j==0 else y
        bottom=max(point.y(),y+1) if j==2 else y+h
        self.preview=[left,top,right-left,bottom-top]

    def mouseMoveEvent(self,e):
        if self.pan:
            self.offset=self.pan[1]+e.position()-self.pan[0]
        else:
            self.cursor_point=self.image_point(e.position(),self.corner is not None or self.handle is not None)
            if self.cursor_point is not None:
                if self.handle is not None:
                    self.update_resize(self.cursor_point)
                elif self.corner is not None:
                    self.preview=list(QRectF(self.corner,self.cursor_point).normalized().getRect())
        self.update()

    def mouseReleaseEvent(self,e):
        self.pan=None
        if self.handle is not None and e.button()==Qt.MouseButton.LeftButton:
            self.update_resize(self.image_point(e.position(),True))
            box=self.preview
            sel=self.selected
            self.cancel()
            if sel and box and box!=self.boxes.get(sel[0],[])[sel[1]]:
                self.changed.emit((sel[0],sel[1],box))

    def leaveEvent(self,e):
        self.cursor_point=None
        self.update()

    def wheelEvent(self,e):
        if e.angleDelta().y():
            self.set_zoom(self.zoom*(1.2 if e.angleDelta().y()>0 else 1/1.2),e.position())
        e.accept()
