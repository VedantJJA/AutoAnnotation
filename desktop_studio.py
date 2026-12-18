"""Native Qt annotation studio. Launch with run.ps1."""
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

from PyQt6.QtCore import QEvent, QItemSelectionModel, QSignalBlocker, QSize, Qt, QTimer, QLockFile, QStandardPaths
from PyQt6.QtGui import QAction, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QListView, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
    QProgressBar, QPushButton, QSlider, QSpinBox, QSplitter, QTabBar, QVBoxLayout, QWidget,
)

from annotation_app import ROOT, Workspace, load, normalize_box_list
from qt_canvas import Canvas, FrameModel


STYLE = """
QWidget {background:#20252d;color:#e5e9ef;font:13px 'Segoe UI';}
QMainWindow, #side {background:#242a33;}
QMenuBar,QStatusBar {background:#191e25;}
QPushButton,QComboBox,QSpinBox,QLineEdit {border:1px solid #485261;border-radius:4px;padding:5px 9px;background:#303844;}
QPushButton:hover,QComboBox:hover {border-color:#79a9ee;} QPushButton:disabled {color:#77818f;background:#262c34;}
QPushButton#primary {background:#305f9e;color:white;border:1px solid #618ed1;font-weight:600;}
QPushButton#stop {background:#713c40;}
QLabel#title {font-size:19px;font-weight:650;} QLabel#section {font-weight:650;font-size:14px;}
QLabel#muted {color:#b3becb;} QLabel#file {font:12px Consolas;background:#1c2128;padding:5px;}
QListWidget,QListView {border:1px solid #39434e;background:#191e25;outline:none;}
QListWidget::item {padding:5px;} QListWidget::item:selected,QListView::item:selected {background:#314e72;color:white;}
QTabBar::tab {padding:7px 14px;background:#262c35;} QTabBar::tab:selected {border-bottom:2px solid #88b9ff;color:white;}
QProgressBar {border:1px solid #424c58;border-radius:5px;background:#171c22;min-height:22px;text-align:center;font-weight:600;color:#f0f4f8;}
QProgressBar::chunk {background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #2d6cdf,stop:1 #4ea1ff);border-radius:4px;}
QSlider::groove:horizontal {background:#465363;height:4px;} QSlider::handle:horizontal {background:#8fbaf7;width:11px;margin:-5px 0;border-radius:3px;}
QSplitter::handle {background:#37414c;width:3px;} QToolTip {color:white;background:#253449;}
"""


def row(layout, *widgets):
    line=QHBoxLayout()
    line.setSpacing(6)
    for widget in widgets:
        line.addWidget(widget)
    layout.addLayout(line)
    return line


def button(text, callback, tip=""):
    b=QPushButton(text)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    b.clicked.connect(lambda checked=False: callback())
    b.setToolTip(tip)
    return b


def heading(text, kind="section"):
    label=QLabel(text)
    label.setObjectName(kind)
    return label


def icon(color):
    swatch=QPixmap(14,14)
    swatch.fill(QColor(color))
    return QIcon(swatch)


def format_duration(seconds):
    s=max(0,int(round(seconds)))
    h,rem=divmod(s,3600)
    m,sec=divmod(rem,60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


class Studio(QMainWindow):
    def __init__(self,workspace):
        super().__init__()
        self.work=workspace
        self.setWindowTitle("Annotation Studio")
        self.resize(1420,880)
        self.history=[]
        self.forward=[]
        self.live_boxes=None
        self.live_count=0
        self.model=None
        self.running=False
        self.job_started=None
        self.progress_started=None
        self.progress_base=0
        self.playback=QTimer(self)
        self.playback.timeout.connect(self.play_next)
        self.build()
        self.reload_workspace()
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(100)
        QApplication.instance().installEventFilter(self)

    def build(self):
        root=QWidget()
        self.setCentralWidget(root)
        layout=QVBoxLayout(root)
        layout.setContentsMargins(10,6,10,6)
        layout.setSpacing(7)
        self.groups=QComboBox()
        self.groups.setMinimumContentsLength(13)
        self.groups.currentTextChanged.connect(lambda g:self.goto(g,0) if g else None)
        self.run_btn=button("Auto-annotate all",lambda:self.run(False))
        self.rerun=button("Re-annotate marked",lambda:self.run(True))
        self.continue_btn=button("Continue from frame",self.continue_from_frame,"Save this frame as a sample and re-annotate from here onward")
        self.pause_track_btn=button("Pause",self.pause_tracking)
        self.stop_btn=button("Stop",self.stop)
        self.stop_btn.setObjectName("stop")
        self.scope=QComboBox()
        self.scope.addItems(["All recordings","Current recording"])
        self.export_btn=button("Save COCO",self.export)
        self.export_btn.setObjectName("primary")
        self.folders_btn=button("Folders…",self.folders)
        self.import_btn=QPushButton("Import…")
        self.import_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        import_menu=QMenu(self.import_btn)
        import_menu.addAction("COCO JSON (.json)…",self.import_coco)
        import_menu.addAction("YOLO labels (.txt folder)…",self.import_yolo)
        self.import_btn.setMenu(import_menu)
        self.train_btn=button("Train ONNX…",self.train_model,"Train a detector on annotations and export to .onnx")
        toolbar=row(layout,heading("Annotation Studio","title"),self.folders_btn,self.groups,self.run_btn,self.rerun,self.continue_btn,self.pause_track_btn,self.stop_btn,
                    self.import_btn,self.train_btn,self.scope,self.export_btn)
        toolbar.insertStretch(8)
        self.progress=QProgressBar()
        layout.addWidget(self.progress)
        split=QSplitter()
        layout.addWidget(split,1)
        left=QWidget()
        image_layout=QVBoxLayout(left)
        image_layout.setContentsMargins(0,0,0,0)
        self.filename=heading("","file")
        self.marks=button("Mark frame",self.toggle_mark,"M")
        self.show_boxes=QCheckBox("Boxes")
        self.show_boxes.setChecked(True)
        self.show_boxes.toggled.connect(self.overlay)
        self.fit=button("100%",lambda:self.canvas.set_zoom(1),"Fit image (0)")
        tools=row(image_layout,self.filename,self.marks,self.show_boxes,button("−",lambda:self.canvas.set_zoom(self.canvas.zoom/1.25)),self.fit,
                  button("+",lambda:self.canvas.set_zoom(self.canvas.zoom*1.25)))
        tools.setStretch(0,1)
        self.canvas=Canvas()
        self.canvas.changed.connect(self.box_changed)
        self.canvas.selectedChanged.connect(self.on_canvas_select)
        self.canvas.zoomChanged.connect(lambda z:self.fit.setText(f"{z:.0%}"))
        self.canvas.status.connect(self.notice)
        image_layout.addWidget(self.canvas,1)
        self.play_btn=button("▶ Play",self.play,"Space")
        self.speed=QComboBox()
        self.speed.addItems(["2 fps","5 fps","10 fps","20 fps"])
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(lambda _:self.playback.setInterval(self.interval()))
        self.jump=QSpinBox()
        self.jump.setKeyboardTracking(False)
        self.jump.valueChanged.connect(lambda n:self.goto(self.group,n-1))
        self.slider=QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(lambda n:self.goto(self.group,n-1))
        self.total=QLabel()
        row(image_layout,button("◀",lambda:self.step(-1),"Previous frame (D)"),self.play_btn,
            button("▶",lambda:self.step(1),"Next frame (F)"),self.speed,self.jump,self.total,self.slider)
        split.addWidget(left)
        side=QWidget()
        side.setObjectName("side")
        panel=QVBoxLayout(side)
        self.tabs=QTabBar()
        self.tabs.addTab("Samples")
        self.tabs.addTab("Corrections")
        self.tabs.currentChanged.connect(self.mode_changed)
        panel.addWidget(self.tabs)
        self.manage_btn=button("Manage tags…",self.manage_tags)
        row(panel,heading("Objects"),self.manage_btn)
        self.objects=QListWidget()
        self.objects.currentItemChanged.connect(self.select_tag)
        panel.addWidget(self.objects,1)
        self.box_list=QListWidget()
        self.box_list.setMaximumHeight(110)
        self.box_list.currentRowChanged.connect(self.select_box)
        panel.addWidget(self.box_list)
        self.delete_btn=button("Delete box",self.delete_box,"Delete / Backspace")
        self.undo_btn=button("Undo",lambda:self.undo(False),"Ctrl+Z")
        self.redo_btn=button("Redo",lambda:self.undo(True),"Ctrl+Shift+Z")
        row(panel,self.delete_btn,self.undo_btn,self.redo_btn)
        self.tip=heading("Click two corners to draw. Drag a handle to resize. Changes save automatically.","muted")
        self.tip.setWordWrap(True)
        panel.addWidget(self.tip)
        panel.addWidget(heading("Sample frames"))
        self.samples=QComboBox()
        self.samples.activated.connect(lambda i:self.goto(self.group,self.keys.index(self.samples.itemData(i))) if i>0 else None)
        panel.addWidget(self.samples)
        self.sample_btn=button("Add sample",self.toggle_sample)
        panel.addWidget(self.sample_btn)
        self.follow=QCheckBox("Follow live annotations")
        self.follow.setChecked(True)
        panel.addWidget(self.follow)
        self.qa=heading("","muted")
        self.qa.setWordWrap(True)
        panel.addWidget(self.qa)
        split.addWidget(side)
        split.setStretchFactor(0,5)
        split.setStretchFactor(1,1)
        split.setSizes([1060,300])
        row(layout,heading("Timeline"),heading("● sample    ⚑ marked","muted"))
        self.strip=QListView()
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setUniformItemSizes(True)
        self.strip.setMovement(QListView.Movement.Static)
        self.strip.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.strip.setIconSize(QSize(86,48))
        self.strip.setGridSize(QSize(94,72))
        self.strip.setFixedHeight(94)
        self.strip.clicked.connect(lambda i:self.goto(self.group,i.row()))
        layout.addWidget(self.strip)
        self.menuBar().addMenu("Help").addAction("Keyboard shortcuts",self.shortcuts)
        self.statusBar().showMessage("Ready")

    def reload_workspace(self):
        self.cache()
        self.history.clear()
        self.forward.clear()
        self.group=self.work.primary
        with QSignalBlocker(self.groups):
            self.groups.clear()
            self.groups.addItems(list(self.work.groups))
        self.model=None
        self.goto(self.group,self.work.groups[self.group].index(self.work.base))
        self.statusBar().showMessage("Changes save to the workspace automatically.")

    def cache(self):
        with self.work.lock:
            self.data=self.work.catalog()
        self.events={}
        for e in self.data["events"]:
            self.events.setdefault(e["frame"],[]).append(e["reason"])

    @property
    def keys(self):
        return self.work.groups[self.group]

    @property
    def mode(self):
        return "edit" if self.tabs.currentIndex()==1 else "sample"

    def goto(self,g,index):
        if not g or g not in self.work.groups:
            return
        changed=self.group!=g or self.model is None
        self.group=g
        self.index=max(0,min(index,len(self.keys)-1))
        self.key=self.keys[self.index]
        if changed:
            with QSignalBlocker(self.groups):
                self.groups.setCurrentText(g)
            old=self.model
            self.model=FrameModel(self.work.files,self.keys)
            self.strip.setModel(self.model)
            if old:
                old.deleteLater()
            self.sync_samples()
        with QSignalBlocker(self.slider),QSignalBlocker(self.jump):
            for w in (self.slider,self.jump):
                w.setRange(1,len(self.keys));w.setValue(self.index+1)
        self.total.setText(f"/ {len(self.keys)}")
        self.filename.setText(self.key)
        self.canvas.set_frame(self.work.files[self.key])
        mi=self.model.index(self.index,0)
        self.strip.setCurrentIndex(mi)
        self.strip.scrollTo(mi)
        self.display()

    def sync_samples(self):
        self.model.samples=set(self.work.samples)
        self.model.marks=set(self.work.marks)
        self.model.dataChanged.emit(self.model.index(0,0),self.model.index(len(self.keys)-1,0))
        self.samples.clear()
        self.samples.addItem("Jump to sample…",None)
        for i,k in enumerate(self.keys,1):
            if k in self.work.samples:
                self.samples.addItem(f"{i}   {Path(k).name}",k)

    def mode_changed(self,_):
        if hasattr(self,"key"):
            self.canvas.cancel()
            self.display()

    def display(self):
        raw=(self.work.samples if self.mode=="sample" else self.data["results"]).get(self.key,{})
        if self.running and self.live_boxes and self.live_boxes[0]==self.key:
            raw=self.live_boxes[1]
        self.canvas.boxes={c["name"]:normalize_box_list(raw.get(c["name"])) for c in self.work.categories}
        self.canvas.colors=self.work.colors
        label=self.canvas.label
        with QSignalBlocker(self.objects):
            self.objects.clear()
            for name,boxes in self.canvas.boxes.items():
                status_text=f"({len(boxes)})" if boxes else "Absent"
                item=QListWidgetItem(icon(self.work.colors[name]),f"{name}     {status_text}")
                item.setData(Qt.ItemDataRole.UserRole,name)
                self.objects.addItem(item)
                if name==label:
                    self.objects.setCurrentItem(item)
            if self.objects.currentRow()<0 and self.objects.count():
                self.objects.setCurrentRow(0)
        current_item=self.objects.currentItem()
        current_name=current_item.data(Qt.ItemDataRole.UserRole) if current_item else None
        self.canvas.label=current_name
        if self.canvas.selected and (self.canvas.selected[0]!=current_name or self.canvas.selected[1]>=len(self.canvas.boxes.get(current_name,[]))):
            self.canvas.selected=None
        if self.canvas.selected is None and current_name and self.canvas.boxes.get(current_name):
            self.canvas.selected=(current_name,0)
        self.refresh_box_list()
        self.canvas.update()
        self.qa.setText(" · ".join(self.events.get(self.key,[])) if self.mode=="edit" else "")
        self.controls()

    def refresh_box_list(self):
        name=self.canvas.label
        boxes=self.canvas.boxes.get(name,[]) if name else []
        with QSignalBlocker(self.box_list):
            self.box_list.clear()
            for idx,b in enumerate(boxes):
                self.box_list.addItem(f"#{idx+1}   {int(b[0])}, {int(b[1])}  ({int(b[2])}×{int(b[3])})")
            if self.canvas.selected and self.canvas.selected[0]==name and 0<=self.canvas.selected[1]<len(boxes):
                self.box_list.setCurrentRow(self.canvas.selected[1])

    def select_tag(self,item,*_):
        self.canvas.cancel()
        name=item.data(Qt.ItemDataRole.UserRole) if item else None
        self.canvas.label=name
        boxes=self.canvas.boxes.get(name,[]) if name else []
        self.canvas.selected=(name,0) if boxes else None
        self.refresh_box_list()
        self.canvas.update()
        self.controls()

    def select_box(self,row):
        name=self.canvas.label
        boxes=self.canvas.boxes.get(name,[]) if name else []
        if name and 0<=row<len(boxes):
            self.canvas.selected=(name,row)
            self.canvas.cancel()
            self.controls()

    def on_canvas_select(self,sel):
        if not sel:
            return
        name,_=sel
        with QSignalBlocker(self.objects):
            for i in range(self.objects.count()):
                if self.objects.item(i).data(Qt.ItemDataRole.UserRole)==name:
                    self.objects.setCurrentRow(i)
                    break
        self.refresh_box_list()
        self.controls()

    def controls(self):
        idle=not self.running
        self.canvas.editable=idle and not self.playback.isActive()
        for w in (self.run_btn,self.manage_btn,self.import_btn,self.train_btn,self.folders_btn,self.marks):
            w.setEnabled(idle)
        self.tabs.setTabEnabled(1,self.work.draft is not None)
        self.pause_track_btn.setVisible(self.running and self.work.job.get("stage")=="full")
        self.stop_btn.setVisible(self.running)
        self.continue_btn.setVisible(idle and self.work.draft is not None)
        self.progress.setVisible(self.running)
        self.follow.setVisible(self.running)
        self.play_btn.setEnabled(idle)
        self.rerun.setText(f"Re-annotate marked ({len(self.work.marks)})")
        self.rerun.setEnabled(idle and bool(self.work.marks) and self.work.draft is not None)
        self.export_btn.setEnabled(idle and self.work.draft is not None)
        self.marks.setText("⚑ Unmark" if self.key in self.work.marks else "⚑ Mark")
        self.sample_btn.setVisible(self.mode=="sample")
        self.sample_btn.setText("Remove sample frame" if self.key in self.work.samples else "Add empty sample")
        self.sample_btn.setEnabled(idle)
        self.undo_btn.setEnabled(idle and bool(self.history))
        self.redo_btn.setEnabled(idle and bool(self.forward))
        self.delete_btn.setEnabled(idle and self.canvas.selected_box() is not None)

    def notice(self,text):
        self.statusBar().showMessage(text,7000)

    def command(self,op,**args):
        try:
            self.work.command(op,dict(revision=self.data["revision"],**args))
            self.cache()
            return True
        except (ValueError,OSError,KeyError) as exc:
            QMessageBox.warning(self,"Annotation Studio",str(exc))
            return False

    def stored(self,mode,key):
        if mode=="sample" and key not in self.work.samples:
            return None
        source=(self.work.samples if mode=="sample" else self.data["results"]).get(key,{})
        return {name:deepcopy(normalize_box_list(source.get(name))) for name in self.work.colors}

    def box_changed(self,change):
        if self.running or not change:
            return
        name,idx,box=change
        before=self.stored(self.mode,self.key)
        after=deepcopy(before) if before is not None else {n:[] for n in self.work.colors}
        if idx is None:
            if box is not None:
                after[name].append(box)
                self.canvas.selected=(name,len(after[name])-1)
        elif box is None:
            if 0<=idx<len(after[name]):
                after[name].pop(idx)
                self.canvas.selected=(name,min(idx,len(after[name])-1)) if after[name] else None
        else:
            if 0<=idx<len(after[name]):
                after[name][idx]=box
                self.canvas.selected=(name,idx)
        self.commit(before,after)

    def commit(self,before,after):
        if before==after:
            return
        if self.write_boxes(self.mode,self.key,after):
            self.history.append((self.mode,self.group,self.key,self.canvas.label,before,deepcopy(after)))
            self.forward.clear()
            self.sync_samples();self.display()
            self.notice("Sample saved" if self.mode=="sample" else "Correction saved to draft")

    def write_boxes(self,mode,key,boxes):
        if boxes is None:
            return self.command("remove-sample",frame=key)
        return self.command(mode,frame=key,boxes=boxes)

    def undo(self,redo):
        source,dest=(self.forward,self.history) if redo else (self.history,self.forward)
        if not source or self.running:
            return
        self.pause()
        mode,group,key,label,before,after=source[-1]
        if self.write_boxes(mode,key,after if redo else before):
            dest.append(source.pop())
            self.canvas.label=label
            with QSignalBlocker(self.tabs):self.tabs.setCurrentIndex(int(mode=="edit"))
            self.goto(group,self.work.groups[group].index(key))
            self.sync_samples();self.controls()
            self.notice("Edit restored" if redo else "Edit undone")

    def delete_box(self):
        if self.canvas.selected and not self.running:
            name,idx=self.canvas.selected
            if 0<=idx<len(self.canvas.boxes.get(name,[])):
                self.pause()
                self.box_changed((name,idx,None))

    def toggle_sample(self):
        before=self.stored("sample",self.key)
        after=None if before is not None else {n:[] for n in self.work.colors}
        self.commit(before,after)

    def toggle_mark(self):
        if not self.running and self.command("mark",frame=self.key):
            self.sync_samples();self.controls()

    def overlay(self,value):
        self.canvas.overlays=value
        self.canvas.cancel()

    def interval(self):
        return 1000//int(self.speed.currentText().split()[0])

    def pause(self):
        self.playback.stop();self.play_btn.setText("▶ Play")
        self.controls()

    def play(self):
        if self.running:
            return
        if self.playback.isActive():
            self.pause()
        else:
            if self.group==list(self.work.groups)[-1] and self.index==len(self.keys)-1:
                self.goto(next(iter(self.work.groups)),0)
            self.canvas.cancel()
            self.playback.start(self.interval())
            self.play_btn.setText("Ⅱ Pause");self.controls()

    def step(self,delta):
        self.pause()
        self.goto(self.group,self.index+delta)

    def play_next(self):
        groups=list(self.work.groups)
        if self.index<len(self.keys)-1:self.goto(self.group,self.index+1)
        elif self.group!=groups[-1]:self.goto(groups[groups.index(self.group)+1],0)
        else:self.pause()

    def run(self,marked):
        self.pause()
        if self.work.draft and QMessageBox.question(self,"Run tracking","Replace predictions on marked frames?" if marked else "Replace the editable draft with new predictions?")!=QMessageBox.StandardButton.Yes:
            return
        if self.command("rerun" if marked else "full"):
            self.running=True;self.live_count=0;self.canvas.cancel();self.controls();self.poll()

    def pause_tracking(self):
        if self.running:
            self.command("pause",run_id=self.work.run_id)
            self.notice("Pausing tracking and saving progress…")

    def continue_from_frame(self):
        self.pause()
        if self.running:
            return
        if self.key not in self.work.samples or self.mode=="edit":
            boxes={name:deepcopy(self.canvas.boxes.get(name,[])) for name in self.work.colors}
            if not any(boxes.values()):
                QMessageBox.information(self,"Continue from frame","Draw at least one box on this frame first to use it as a sample.")
                return
            if not self.command("sample",frame=self.key,boxes=boxes):
                return
        if QMessageBox.question(self,"Continue from frame",f"Re-annotate {Path(self.key).name} and all following frames using this sample?")!=QMessageBox.StandardButton.Yes:
            return
        if self.command("continue",frame=self.key):
            self.running=True;self.live_count=0;self.canvas.cancel();self.sync_samples();self.controls();self.poll()

    def stop(self):
        if self.running:
            self.command("stop",run_id=self.work.run_id)
            self.notice("Stopping tracking…")

    def poll(self):
        if not self.running:return
        now=time.monotonic()
        if self.job_started is None:
            self.job_started=now
            self.progress_started=None
            self.progress_base=0
        with self.work.lock:
            job=self.work.job.copy()
            update=self.work.updates[-1].copy() if len(self.work.updates)>self.live_count else None
            self.live_count=len(self.work.updates)
        done,total=job["done"],job["total"]
        self.progress.setRange(0,max(1,total));self.progress.setValue(min(done,max(1,total)))
        unit="epochs" if job["stage"]=="train" else "frames"
        elapsed=now-self.job_started
        pct=(100.0*done/total) if total else 0.0
        if done>0 and total>0:
            if self.progress_started is None:
                self.progress_started=now
                self.progress_base=done
            d_done=done-self.progress_base
            d_t=now-self.progress_started
            rate=(d_done/d_t) if (d_done>=2 and d_t>0.2) else (done/max(0.001,elapsed))
            eta_sec=max(0.0,(total-done)/rate) if rate>0 else 0.0
            speed=f"{rate:.1f} it/s" if rate>=1.0 else f"{1.0/rate:.1f} s/it"
            eta_txt=f"ETA {format_duration(eta_sec)}"
            self.progress.setFormat(f"{pct:.0f}%  •  {done} / {total} {unit}  •  {speed}  •  Elapsed {format_duration(elapsed)}  •  {eta_txt}  •  {job['frame']}")
        else:
            self.progress.setFormat(f"0%  •  0 / {total} {unit}  •  Elapsed {format_duration(elapsed)}  •  ETA calculating…  •  {job['frame']}")
        if update and self.follow.isChecked():
            self.live_boxes=(update["frame"],update["boxes"])
            g=next(g for g,keys in self.work.groups.items() if update["frame"] in keys)
            self.goto(g,self.work.groups[g].index(update["frame"]))
        if job["stage"] not in ("full","train"):
            self.running=False;self.live_boxes=None;self.job_started=None;self.cache()
            if job["stage"]=="complete":
                self.history.clear();self.forward.clear();self.tabs.setCurrentIndex(1)
                self.notice("Tracking complete. Corrections save automatically to the draft.")
            elif job["stage"]=="train_complete":
                self.notice(f"ONNX model saved to {job['frame']}")
                self.sync_samples();self.display()
                QMessageBox.information(self,"Training complete",f"ONNX model exported to:\n{job['frame']}")
                return
            elif job["stage"]=="paused":
                self.history.clear();self.forward.clear()
                self.notice("Tracking paused. Go to any frame, annotate it as a sample, and click 'Continue from frame'.")
            elif job["stage"]=="error":
                self.notice("Job failed; partial progress saved to draft." if self.work.draft else "Job failed")
            else:self.notice(job.get("error") or "Stopped")
            self.sync_samples();self.display()
            if job["stage"]=="error":QMessageBox.warning(self,"Job failed",job["error"])

    def folders(self):
        self.pause()
        dialog=QDialog(self)
        dialog.setWindowTitle("Image folders");dialog.resize(590,320)
        layout=QVBoxLayout(dialog)
        items=QListWidget()
        items.addItems(list(map(str,self.work.sources)));layout.addWidget(items)
        def add():
            path=QFileDialog.getExistingDirectory(dialog,"Add image folder")
            if path and not any(Path(items.item(i).text())==Path(path) for i in range(items.count())):
                items.addItem(path)
        row(layout,button("Add folder…",add),button("Remove selected",lambda:items.takeItem(items.currentRow()) if items.currentRow()>=0 else None))
        actions=QDialogButtonBox(QDialogButtonBox.StandardButton.Open|QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dialog.accept);actions.rejected.connect(dialog.reject);layout.addWidget(actions)
        if dialog.exec() and self.command("folders",folders=[items.item(i).text() for i in range(items.count())]):
            self.reload_workspace()

    def import_coco(self):
        self.pause()
        path,_=QFileDialog.getOpenFileName(self,"Import COCO rectangles","","COCO annotations (*.json)")
        if not path:return
        try:source=json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Import failed",str(exc));return
        scope,ok=QInputDialog.getItem(self,"Match imported filenames","Match images in",["All recordings",self.group],0,False)
        if ok and QMessageBox.question(self,"Import annotations","Replace draft boxes on the images listed in this file?")==QMessageBox.StandardButton.Yes:
            if self.command("import",coco=source,group=None if scope=="All recordings" else self.group):
                self.history.clear();self.forward.clear()
                self.tabs.setTabEnabled(1,True);self.tabs.setCurrentIndex(1);self.display()
                self.notice("Imported boxes into the editable draft")

    def import_yolo(self):
        self.pause()
        folder=QFileDialog.getExistingDirectory(self,"Select YOLO labels folder (.txt)")
        if not folder:return
        scope,ok=QInputDialog.getItem(self,"Match imported filenames","Match images in",["All recordings",self.group],0,False)
        if ok and QMessageBox.question(self,"Import YOLO labels","Replace draft boxes on the matching images in this folder?")==QMessageBox.StandardButton.Yes:
            if self.command("import-yolo",folder=folder,group=None if scope=="All recordings" else self.group):
                self.history.clear();self.forward.clear()
                self.tabs.setTabEnabled(1,True);self.tabs.setCurrentIndex(1);self.display()
                self.notice("Imported YOLO labels into the editable draft")

    def train_model(self):
        self.pause()
        if self.running:return
        dialog=QDialog(self)
        dialog.setWindowTitle("Train Detector & Export ONNX");dialog.resize(520,280)
        form=QFormLayout(dialog)
        source=QComboBox()
        has_ws=bool((self.work.draft and self.work.draft["coco"]["annotations"]) or self.work.samples)
        if has_ws:
            source.addItem("Current workspace annotations","workspace")
        source.addItem("External COCO JSON file…","external")
        coco_edit=QLineEdit()
        coco_browse=button("Browse…",lambda:coco_edit.setText(QFileDialog.getOpenFileName(dialog,"Select COCO JSON","","COCO annotations (*.json)")[0] or coco_edit.text()))
        coco_row=QWidget();cl=QHBoxLayout(coco_row);cl.setContentsMargins(0,0,0,0);cl.addWidget(coco_edit,1);cl.addWidget(coco_browse)
        img_edit=QLineEdit(str(self.work.sources[0]) if self.work.sources else "")
        img_browse=button("Browse…",lambda:img_edit.setText(QFileDialog.getExistingDirectory(dialog,"Select images folder") or img_edit.text()))
        img_row=QWidget();il=QHBoxLayout(img_row);il.setContentsMargins(0,0,0,0);il.addWidget(img_edit,1);il.addWidget(img_browse)
        base_model=QComboBox();base_model.addItems(["yolo26n.pt","yolo26s.pt","yolo26m.pt","yolo26l.pt","yolo26x.pt"])
        epochs=QSpinBox();epochs.setRange(1,500);epochs.setValue(50)
        imgsz=QComboBox();imgsz.addItems(["640","512","416","800","1024"])
        batch=QSpinBox();batch.setRange(0,64);batch.setValue(16);batch.setSpecialValueText("Auto")
        out_edit=QLineEdit(str(self.work.out/"model.onnx"))
        out_browse=button("Browse…",lambda:out_edit.setText(QFileDialog.getSaveFileName(dialog,"Save ONNX model",out_edit.text(),"ONNX model (*.onnx)")[0] or out_edit.text()))
        out_row=QWidget();ol=QHBoxLayout(out_row);ol.setContentsMargins(0,0,0,0);ol.addWidget(out_edit,1);ol.addWidget(out_browse)
        def toggle_ext():
            ext=source.currentData()=="external"
            coco_row.setEnabled(ext);img_row.setEnabled(ext)
        source.currentIndexChanged.connect(lambda _:toggle_ext());toggle_ext()
        form.addRow("Dataset source",source)
        form.addRow("COCO JSON",coco_row)
        form.addRow("Images folder",img_row)
        form.addRow("Base model",base_model)
        form.addRow("Epochs",epochs)
        form.addRow("Image size",imgsz)
        form.addRow("Batch size",batch)
        form.addRow("Output ONNX",out_row)
        actions=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        actions.button(QDialogButtonBox.StandardButton.Ok).setText("Start Training")
        actions.accepted.connect(dialog.accept);actions.rejected.connect(dialog.reject)
        form.addRow(actions)
        if not dialog.exec():return
        out_path=out_edit.text().strip()
        if not out_path:
            QMessageBox.warning(self,"Train ONNX","Choose an output .onnx file path.");return
        if not out_path.lower().endswith(".onnx"):
            out_path+=".onnx"
        args=dict(base_model=base_model.currentText(),epochs=epochs.value(),imgsz=int(imgsz.currentText()),
                  batch=batch.value(),output_onnx=out_path)
        if source.currentData()=="external":
            if not coco_edit.text().strip():
                QMessageBox.warning(self,"Train ONNX","Select a COCO JSON file.");return
            args["coco_path"]=coco_edit.text().strip()
            if img_edit.text().strip():
                args["images_dir"]=img_edit.text().strip()
        if self.command("train",**args):
            self.running=True;self.live_count=0;self.canvas.cancel();self.controls();self.poll()

    def export(self):
        self.pause()
        group=self.group if self.scope.currentIndex()==1 else None
        if self.command("export",group=group):
            path=self.work.recording_export(group) if group else self.work.final
            self.notice(f"COCO saved to {path}")
            QMessageBox.information(self,"COCO dataset saved",str(path))

    def manage_tags(self):
        self.pause()
        dialog=QDialog(self)
        dialog.resize(390,320);dialog.setWindowTitle("Workspace tags")
        layout=QVBoxLayout(dialog)
        items=QListWidget();layout.addWidget(items)
        def refresh(selected=None):
            items.clear()
            for name,color in self.work.colors.items():
                item=QListWidgetItem(icon(color),name);items.addItem(item)
                if name==selected:items.setCurrentItem(item)
            if items.currentRow()<0 and items.count():items.setCurrentRow(0)
            self.display()
        def add():
            name,ok=QInputDialog.getText(dialog,"New tag","Tag name")
            if not ok or not name.strip():return
            color=QColorDialog.getColor(QColor("#48a6db"),dialog,"Box color")
            if color.isValid() and self.command("add-tag",name=name.strip(),color=color.name()):
                self.history.clear();self.forward.clear();refresh(name.strip())
        def recolor():
            item=items.currentItem()
            if not item:return
            name=item.text()
            color=QColorDialog.getColor(QColor(self.work.colors[name]),dialog,"Box color")
            if color.isValid() and self.command("tag-color",name=name,color=color.name()):refresh(name)
        def remove():
            item=items.currentItem()
            if not item:return
            name=item.text()
            if QMessageBox.question(dialog,"Remove tag",f"Remove {name} and its boxes from all samples and the draft?")==QMessageBox.StandardButton.Yes and self.command("delete-tag",name=name):
                self.history.clear();self.forward.clear();refresh()
        refresh(self.canvas.label)
        items.itemDoubleClicked.connect(lambda _:recolor())
        row(layout,button("Add tag…",add),button("Box color…",recolor),button("Remove",remove))
        layout.addWidget(button("Done",dialog.accept))
        dialog.exec()

    def shortcuts(self):
        QMessageBox.information(self,"Keyboard shortcuts",
            "D / F or ← / →    Previous / next frame\nSpace    Play / pause\n1–9    Select tag\n"
            "Delete / Backspace    Delete selected box\nCtrl+Z    Undo\nCtrl+Shift+Z or Ctrl+Y    Redo\n"
            "M    Mark / unmark frame\nB    Toggle boxes\nTab    Switch samples / corrections\n"
            "+ / −    Zoom\n0    Fit image\nShift-drag or middle-drag    Pan\nEsc    Cancel drawing\n"
            "Ctrl+S    Export COCO\nCtrl+O    Image folders\nCtrl+I    Import COCO\nF1    Shortcuts")

    def eventFilter(self,obj,event):
        if event.type()!=QEvent.Type.KeyPress or not self.isActiveWindow() or QApplication.activeModalWidget() or QApplication.activePopupWidget():
            return False
        key=event.key();K=Qt.Key
        if isinstance(QApplication.focusWidget(),(QLineEdit,QSpinBox)) and key!=K.Key_Escape:
            return False
        mods=event.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier:
            if key==K.Key_Z:self.undo(bool(mods & Qt.KeyboardModifier.ShiftModifier))
            elif key==K.Key_Y:self.undo(True)
            elif key==K.Key_S:self.export_btn.click()
            elif key==K.Key_O:self.folders_btn.click()
            elif key==K.Key_I:self.import_btn.click()
            else:return False
        elif mods & (Qt.KeyboardModifier.AltModifier|Qt.KeyboardModifier.MetaModifier):return False
        elif key in (K.Key_Delete,K.Key_Backspace):self.delete_box()
        elif key in (K.Key_D,K.Key_Left):self.step(-1)
        elif key in (K.Key_F,K.Key_Right):self.step(1)
        elif key==K.Key_Space:
            if not event.isAutoRepeat():self.play()
        elif K.Key_1<=key<=K.Key_9 and key-K.Key_1<self.objects.count():self.objects.setCurrentRow(key-K.Key_1)
        elif key==K.Key_M:self.toggle_mark()
        elif key==K.Key_B:self.show_boxes.toggle()
        elif key==K.Key_Tab and self.work.draft:self.tabs.setCurrentIndex(1-self.tabs.currentIndex())
        elif key in (K.Key_Plus,K.Key_Equal):self.canvas.set_zoom(self.canvas.zoom*1.25)
        elif key==K.Key_Minus:self.canvas.set_zoom(self.canvas.zoom/1.25)
        elif key==K.Key_0:self.canvas.set_zoom(1)
        elif key==K.Key_Escape:self.canvas.cancel();self.canvas.setFocus()
        elif key==K.Key_F1:self.shortcuts()
        else:return False
        return True

    def closeEvent(self,e):
        if self.running:
            if QMessageBox.question(self,"Tracking in progress","Stop tracking and close the studio?")!=QMessageBox.StandardButton.Yes:
                e.ignore();return
            self.stop()
            # Let the worker finish its cleanup before the application exits.
            self.setEnabled(False)
            def finish():
                if self.running:QTimer.singleShot(100,finish)
                else:self.close()
            QTimer.singleShot(100,finish);e.ignore();return
        QApplication.instance().removeEventFilter(self)
        e.accept()


def main():
    from PyQt6.QtNetwork import QLocalServer, QLocalSocket
    import hashlib
    app=QApplication(sys.argv[:1])
    app.setApplicationName("Pool Annotation Studio")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    name="pool-annotation-"+hashlib.sha256(str(ROOT).encode()).hexdigest()[:16]
    socket=QLocalSocket()
    socket.connectToServer(name)
    if socket.waitForConnected(300):
        socket.write(b"open");socket.flush();socket.waitForBytesWritten(200)
        return 0
    lock=QLockFile(str(ROOT/".venv"/"desktop-studio.lock"))
    if not lock.tryLock(250):
        return 0
    QLocalServer.removeServer(name)
    server=QLocalServer()
    server.listen(name)
    out=ROOT/"pool_dataset"
    folders=load(out/"studio_folders.json")
    if not folders:
        default_frames=ROOT/"poles_merged"
        if default_frames.is_dir():
            folders=default_frames
        else:
            picked=QFileDialog.getExistingDirectory(None,"Select Image Frames Folder",str(ROOT))
            if not picked:
                return 0
            folders=[picked]
    work=Workspace(folders,out)
    window=Studio(work)
    def activate():
        peer=server.nextPendingConnection()
        if peer:peer.deleteLater()
        if window.isMinimized():window.showNormal()
        window.raise_();window.activateWindow()
    server.newConnection.connect(activate)
    window.showMaximized()
    return app.exec()


if __name__=="__main__":
    sys.exit(main())
