"""Launch with uv run python annotation_app.py."""
import argparse
import colorsys
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
import webbrowser

from PIL import Image
from pool_annotation import CATEGORIES, EXTENSIONS, ROOT, natural_key, save, validate


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else None


def frame_records(coco):
    by_id={im["id"]:(im,[]) for im in coco["images"]}
    for ann in coco["annotations"]:
        by_id[ann["image_id"]][1].append(ann)
    return {im["file_name"]:(im,anns) for im,anns in by_id.values()}


def assemble(keys,records,files,local_names=False,categories=None):
    coco=dict(info=dict(description="Underwater pool poles"),licenses=[],categories=CATEGORIES if categories is None else categories,images=[],annotations=[])
    for fid,key in enumerate(keys,1):
        image,anns=records[key]
        coco["images"].append(dict(image,id=fid,file_name=files[key].name if local_names else key))
        for ann in anns:
            coco["annotations"].append(dict(ann,id=len(coco["annotations"])+1,image_id=fid))
    return coco


def tracking_intervals(keys,samples,targets):
    anchors=[i for i,k in enumerate(keys) if k in samples]
    intervals=[]
    for i,key in enumerate(keys):
        if key in targets:
            anchor=min(anchors,key=lambda a:abs(a-i))
            intervals.append((min(i,anchor),max(i,anchor)))
    merged=[]
    for lo,hi in sorted(intervals):
        if merged and lo<=merged[-1][1]+1:
            merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:
            merged.append((lo,hi))
    return merged


def default_color(category):
    poles={"blue_pole":"#007BFF","red_pole":"#FF2D55","yellow_pole":"#FFD60A"}
    if category["name"] in poles:
        return poles[category["name"]]
    rgb=colorsys.hls_to_rgb((category["id"]*137%360)/360,.62,.76)
    return "#"+"".join(f"{round(c*255):02X}" for c in rgb)


def box_color(value):
    if not isinstance(value,str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}",value):
        raise ValueError("Choose a valid box color")
    return value.upper()


class Workspace:
    def __init__(self, frames, output):
        self.sources=list(frames) if isinstance(frames,(tuple,list)) else [frames]
        self.sources=list(dict.fromkeys(Path(d).resolve() for d in self.sources))
        self.output_root=output
        default=(ROOT/"poles_merged").resolve()
        identity=hashlib.sha256(json.dumps([str(d) for d in self.sources]).encode()).hexdigest()[:16]
        self.out=output if self.sources==[default] or isinstance(frames,Path) else output/"workspaces"/identity
        self.out.mkdir(exist_ok=True,parents=True)
        output=self.out
        self.files={}
        self.groups={}
        aliases=set()
        for folder in self.sources:
            if not folder.is_dir():
                raise ValueError(f"Folder unavailable: {folder}")
            alias=folder.name or "frames"
            while alias.casefold() in aliases:
                alias+="_"
            aliases.add(alias.casefold())
            paths=sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),key=natural_key)
            if not paths:
                raise ValueError(f"No supported images in {folder}")
            for p in paths:
                key=f"{alias}/{p.name}" if len(self.sources)>1 else p.name
                match=re.search(r"recording\d+",p.stem,re.I)
                recording=match.group().lower() if match else "sequence"
                group=f"{alias} · {recording}" if len(self.sources)>1 else recording
                self.groups.setdefault(group,[]).append(key)
                self.files[key]=p
        if not self.files:
            raise ValueError("Choose at least one folder")
        self.marks=set(load(output/"marked_frames.json") or []) & self.files.keys()
        self.process=None
        self.stopping=False
        main_seed = load(output/"seed_boxes.json")
        self.base = main_seed["frame"] if main_seed else next(iter(self.files))
        self.primary = next(k for k,v in self.groups.items() if self.base in v)
        self.lock = threading.RLock()
        self.live = threading.Condition(self.lock)
        self.updates = []
        self.run_id = 0
        self.job = dict(stage="idle", done=0, total=0, frame="", error="")
        self.tag_path = output/"tags.json"
        self.pending_edit = output/"pending_tag_edit.json"
        self.recover_tag_edit()
        config=load(self.tag_path)
        self.categories=config["categories"] if config else [c.copy() for c in CATEGORIES]
        self.colors={c["name"]:(config or {}).get("colors",{}).get(c["name"],default_color(c)) for c in self.categories}
        self.next_tag_id=config["next_id"] if config else 4
        self.samples_path = output/"sample_frames.json"
        self.samples = load(self.samples_path)
        if self.samples is None:
            self.samples = {}
            for group in self.groups:
                seed = load(output/("seed_boxes.json" if group==self.primary else f"seed_boxes_{group}.json"))
                if seed and seed["frame"] in self.files:
                    self.samples[seed["frame"]] = seed["boxes"]
        self.final = output/"annotations/instances_default.json"
        self.draft_path = output/"annotation_draft.json"
        self.draft = load(self.draft_path)
        if self.draft is None and self.final.exists():
            self.draft = dict(coco=load(self.final), qa=load(output/"full_qa.json") or {}, exported=True)
        self.update_revision()

    def recover_tag_edit(self):
        pending=load(self.pending_edit)
        if pending is None:
            return
        save(self.tag_path,pending["config"])
        save(self.out/"sample_frames.json",pending["samples"])
        if pending["draft"] is not None:
            save(self.out/"annotation_draft.json",pending["draft"])
        self.pending_edit.unlink()

    def edit_schema(self,action,body):
        categories=[c.copy() for c in self.categories]
        by_name={c["name"]:c["id"] for c in categories}
        next_id=self.next_tag_id

        def add(name):
            nonlocal next_id
            if not isinstance(name,str) or not name.strip() or len(name.strip())>128:
                raise ValueError("Enter a tag name between 1 and 128 characters")
            name=name.strip()
            if name not in by_name:
                by_name[name]=next_id
                categories.append(dict(id=next_id,name=name,supercategory=""))
                next_id+=1
            return by_name[name]

        draft=self.draft
        if action=="import":
            draft=self.import_boxes(body.get("coco"),body.get("group"),categories,add)
        else:
            name=body.get("name")
            if not isinstance(name,str):
                raise ValueError("Choose a tag")
            name=name.strip()
            if action=="add-tag":
                if name in by_name:
                    raise ValueError("This tag already exists")
                add(name)
            else:
                if name not in by_name:
                    raise ValueError("Tag no longer exists")
                categories=[c for c in categories if c["name"]!=name]
            if draft:
                ids={c["id"] for c in categories}
                anns=[a for a in draft["coco"]["annotations"] if a["category_id"] in ids]
                coco=dict(draft["coco"],categories=categories,annotations=[dict(a,id=i) for i,a in enumerate(anns,1)])
                draft=dict(draft,coco=coco,exported=False)
        samples={f:{c["name"]:boxes.get(c["name"]) for c in categories} for f,boxes in self.samples.items()}
        if draft:
            counts=validate(draft["coco"],list(self.files),categories)
            draft=dict(draft,qa=dict(draft["qa"],counts=counts))
        colors={c["name"]:self.colors.get(c["name"],default_color(c)) for c in categories}
        if action=="add-tag" and "color" in body:
            colors[name]=box_color(body["color"])
        pending=dict(config=dict(categories=categories,next_id=next_id,colors=colors),samples=samples,draft=draft)
        save(self.pending_edit,pending)
        self.recover_tag_edit()
        self.colors=colors
        self.categories,self.next_tag_id,self.samples,self.draft=categories,next_id,samples,draft

    def import_boxes(self,source,group,categories,add):
        if not isinstance(source,dict) or any(not isinstance(source.get(k),list) for k in ("images","annotations","categories")):
            raise ValueError("Choose a COCO JSON with images, categories and annotations")
        if not source["images"]:
            raise ValueError("The COCO file contains no images")
        if group is not None and group not in self.groups:
            raise ValueError("Unknown recording")
        allowed=set(self.groups[group] if group else self.files)
        basenames={}
        for key in allowed:
            basenames.setdefault(self.files[key].name,[]).append(key)

        def entries(key):
            seen=set()
            for item in source[key]:
                if not isinstance(item,dict) or type(item.get("id")) is not int or item["id"] in seen:
                    raise ValueError(f"Invalid or repeated ID in {key}")
                seen.add(item["id"])
                yield item
        remap={item["id"]:add(item.get("name")) for item in entries("categories")}
        records=frame_records(self.draft["coco"]) if self.draft else {}
        imported={}
        touched=set()
        def image_record(key):
            with Image.open(self.files[key]) as image:
                return dict(file_name=key,width=image.width,height=image.height),[]
        for im in entries("images"):
            name=im.get("file_name")
            if not isinstance(name,str):
                raise ValueError("Missing image filename")
            name=name.replace(chr(92),"/")
            matches=[name] if name in allowed else basenames.get(name.rsplit("/",1)[-1],[])
            if len(matches)!=1:
                raise ValueError(f"Missing or ambiguous image: {name}. Choose the matching recording.")
            key=matches[0]
            if key in touched:
                raise ValueError("Multiple image entries match "+key)
            touched.add(key)
            records[key]=image_record(key)
            actual=records[key][0]
            if (im.get("width"),im.get("height"))!=(actual["width"],actual["height"]):
                raise ValueError("Image dimensions differ for "+key)
            imported[im["id"]]=key
        seen=set()
        for a in entries("annotations"):
            iid,cid=a.get("image_id"),a.get("category_id")
            if type(iid) is not int or type(cid) is not int or iid not in imported or cid not in remap:
                raise ValueError("Annotation references an unknown image or tag")
            key,category=imported[iid],remap[cid]
            if (key,category) in seen:
                raise ValueError(f"More than one box for the same tag on {key}. This tracker supports one object per tag.")
            seen.add((key,category))
            box=a.get("bbox")
            if not isinstance(box,list) or len(box)!=4 or any(type(n) not in (float,int) or not math.isfinite(n) for n in box):
                raise ValueError("Invalid rectangle on "+key)
            x,y,w,h=box
            im,anns=records[key]
            if not (0<=x<x+w<=im["width"] and 0<=y<y+h<=im["height"]):
                raise ValueError("Rectangle outside image bounds on "+key)
            anns.append(dict(category_id=category,bbox=list(map(float,box)),area=float(w*h),
                             segmentation=[],iscrowd=0,attributes=dict(track_id=category)))
        for key in self.files:
            if key not in records:
                records[key]=image_record(key)
        coco=assemble(list(self.files),records,self.files,categories=categories)
        qa=dict(self.draft["qa"]) if self.draft else {}
        qa["events"]=[e for e in qa.get("events",[]) if e.get("frame") not in touched]
        qa["frames"]=len(self.files)
        return dict(coco=coco,qa=qa,exported=False)


    def update_revision(self):
        self.revision = hashlib.sha256(json.dumps([str(self.out),sorted(self.marks),self.categories,self.colors,self.samples,self.draft],sort_keys=True).encode()).hexdigest()

    def state(self):
        return dict(job=self.job.copy(),revision=self.revision,total=len(self.files),
                    hasDraft=self.draft is not None, exported=bool(self.draft and self.draft.get("exported")))

    def catalog(self):
        names={c["id"]:c["name"] for c in self.categories}
        results = {}
        if self.draft:
            coco=self.draft["coco"]
            images={im["id"]:im["file_name"] for im in coco["images"]}
            for a in coco["annotations"]:
                results.setdefault(images[a["image_id"]],{})[names[a["category_id"]]]=a["bbox"]
        return dict(**self.state(),groups=self.groups,base=self.base,primary=self.primary,
                    categories=self.categories,colors=self.colors,sources=list(map(str,self.sources)),marked=sorted(self.marks),output=str(self.out),samples=self.samples,results=results,events=self.draft["qa"].get("events",[]) if self.draft else [])

    def validate_boxes(self,frame,boxes):
        if frame not in self.files or not isinstance(boxes,dict) or set(boxes)!={c["name"] for c in self.categories}:
            raise ValueError("Expected a known frame and its workspace tags")
        with Image.open(self.files[frame]) as image:
            width,height=image.size
        for box in boxes.values():
            if box is None:
                continue
            if not isinstance(box,list) or len(box)!=4 or any(type(n) not in (int,float) for n in box):
                raise ValueError("Invalid rectangle")
            x,y,w,h=box
            if not (0<=x<x+w<=width and 0<=y<y+h<=height):
                raise ValueError("Rectangle is outside this frame")

    def command(self, action, body):
        with self.lock:
            if action=="stop":
                if self.job["stage"]=="full" and body.get("run_id")==self.run_id:
                    self.stopping=True
                    if self.process and self.process.poll() is None:
                        if os.name=="nt":
                            # Windows venv launchers can own a second Python process
                            # which holds the GPU context and the progress pipe.
                            subprocess.run(["taskkill","/PID",str(self.process.pid),"/T","/F"],
                                           capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
                        else:
                            self.process.terminate()
                return
            if self.job["stage"]=="full":
                raise ValueError("Tracking is running")
            if body.get("revision")!=self.revision:
                raise ValueError("The workspace changed. Refresh to load the latest annotations.")
            frame=body.get("frame")
            boxes=body.get("boxes")
            if action in ("sample","edit"):
                self.validate_boxes(frame,boxes)
            if action=="folders":
                folders=body.get("folders")
                if not isinstance(folders,list) or not folders or any(not isinstance(d,str) or not Path(d).is_absolute() for d in folders):
                    raise ValueError("Select one or more absolute folder paths")
                replacement=Workspace(folders,self.output_root)
                save(self.output_root/"studio_folders.json",list(map(str,replacement.sources)))
                replacement.lock=self.lock
                replacement.live=self.live
                self.__dict__.update(replacement.__dict__)
                return
            if action in ("add-tag","delete-tag","import"):
                self.edit_schema(action,body)
            elif action=="tag-color":
                name=body.get("name")
                if not isinstance(name,str) or name not in self.colors:
                    raise ValueError("Choose an existing tag")
                colors={**self.colors,name:box_color(body.get("color"))}
                save(self.tag_path,dict(categories=self.categories,next_id=self.next_tag_id,colors=colors))
                self.colors=colors
            elif action=="mark":
                if frame not in self.files:
                    raise ValueError("Unknown frame")
                marks=self.marks ^ {frame}
                save(self.out/"marked_frames.json",sorted(marks))
                self.marks=marks
            elif action in ("sample","remove-sample"):
                updated=self.samples.copy()
                if action=="sample":
                    updated[frame]=boxes
                elif frame in updated:
                    del updated[frame]
                else:
                    raise ValueError("This frame has no sample")
                save(self.samples_path,updated)
                self.samples=updated
            elif action=="edit":
                if not self.draft:
                    raise ValueError("Run annotation first")
                coco=self.draft["coco"].copy()
                fid=next(im["id"] for im in coco["images"] if im["file_name"]==frame)
                anns=[a.copy() for a in coco["annotations"] if a["image_id"]!=fid]
                for category in self.categories:
                    i,name=category["id"],category["name"]
                    box=boxes[name]
                    if box is not None:
                        anns.append(dict(image_id=fid,category_id=i,bbox=list(map(float,box)),area=float(box[2]*box[3]),
                                         iscrowd=0,segmentation=[],attributes=dict(track_id=i)))
                anns.sort(key=lambda a:(a["image_id"],a["category_id"]))
                for i,a in enumerate(anns,1):
                    a["id"]=i
                coco["annotations"]=anns
                draft=dict(self.draft,coco=coco,exported=False)
                save(self.draft_path,draft)
                self.draft=draft
            elif action=="export":
                if not self.draft:
                    raise ValueError("No annotations available")
                coco=self.draft["coco"]
                group=body.get("group")
                if group is not None:
                    if group not in self.groups:
                        raise ValueError("Unknown recording")
                    keys=self.groups[group]
                    subset=assemble(keys,frame_records(coco),self.files,local_names=True,categories=self.categories)
                    validate(subset,[self.files[k] for k in keys],self.categories)
                    save(self.recording_export(group),subset)
                    return
                counts=validate(coco,list(self.files),self.categories)
                qa=dict(self.draft["qa"],counts=counts)
                save(self.final,coco)
                save(self.out/"full_qa.json",qa)
                self.draft=dict(self.draft,qa=qa,exported=True)
                save(self.draft_path,self.draft)
            elif action in ("full","rerun"):
                if not self.categories:
                    raise ValueError("Add a tag before tracking")
                targets=set(self.files) if action=="full" else set(self.marks)
                if action=="rerun" and (not targets or not self.draft):
                    raise ValueError("Mark frames in an annotated dataset first")
                missing=[g for g,frames in self.groups.items() if targets.intersection(frames) and not any(f in self.samples for f in frames)]
                if missing:
                    raise ValueError("Add a sample in "+", ".join(missing))
                self.stopping=False
                self.updates = []
                self.run_id += 1
                self.job=dict(run_id=self.run_id,stage="full",kind=action,done=0,total=len(targets),frame="",error="")
                threading.Thread(target=self.run,args=(self.samples.copy(),targets,action=="rerun"),daemon=True).start()
                return
            else:
                raise ValueError("Unknown action")
            self.update_revision()

    def recording_export(self,group):
        return self.out/"recordings"/group/"annotations/instances_default.json"

    def run(self,samples,targets,rerun):
        try:
            records=frame_records(self.draft["coco"]) if rerun else {}
            events=[e for e in self.draft["qa"].get("events",[]) if e.get("frame") not in targets] if rerun else []
            peak=reserved=0
            with TemporaryDirectory(dir=self.out) as folder:
                tmp=Path(folder)
                for group,keys in self.groups.items():
                    selected=targets.intersection(keys)
                    if not selected:
                        continue
                    # Include intervening frames between a mark and its nearest human
                    # sample. Only publish the requested frames from those intervals.
                    spans=tracking_intervals(keys,samples,selected) if rerun else [(0,len(keys)-1)]
                    for lo,hi in spans:
                        seq=keys[lo:hi+1]
                        by_name={self.files[k].name:k for k in seq}
                        save(tmp/"samples.json",{self.files[k].name:samples[k] for k in seq if k in samples})
                        save(tmp/"frames.json",list(by_name))
                        save(tmp/"categories.json",self.categories)
                        args=[sys.executable,"-u",str(ROOT/"pool_annotation.py"),"full","--direct-full",
                              "--frames",str(self.files[seq[0]].parent),"--output",str(tmp),
                              "--samples",str(tmp/"samples.json"),"--frame-list",str(tmp/"frames.json"),"--categories",str(tmp/"categories.json")]
                        with (tmp/"tracker.log").open("w",encoding="utf-8") as log:
                            with self.lock:
                                if self.stopping:
                                    raise InterruptedError()
                                proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=log,text=True,errors="replace",
                                                      env={**os.environ,"POOL_REPORT_PROGRESS":"1"})
                                self.process=proc
                            with proc:
                                for line in proc.stdout:
                                    if line.startswith("POOL_FRAME "):
                                        event=json.loads(line[11:])
                                        key=by_name[event["frame"]]
                                        if key in selected:
                                            with self.lock:
                                                self.job["done"]+=1
                                                self.job["frame"]=key
                                                self.updates.append(dict(event,frame=key,done=self.job["done"]))
                                                self.live.notify_all()
                                status=proc.wait()
                            if self.stopping:
                                raise InterruptedError()
                            if status:
                                log.flush()
                                raise RuntimeError((tmp/"tracker.log").read_text(errors="replace")[-2000:])
                        qa=load(tmp/"full_qa.json")
                        peak=max(peak,qa["sampled_device_peak_bytes"])
                        reserved=max(reserved,qa["peak_torch_reserved_bytes"])
                        for name,record in frame_records(load(tmp/"annotations/instances_default.json")).items():
                            if by_name[name] in selected:
                                records[by_name[name]]=record
                        events.extend(dict(e,frame=by_name[e["frame"]]) for e in qa["events"] if by_name[e["frame"]] in selected)
            coco=assemble(list(self.files),records,self.files,categories=self.categories)
            counts=validate(coco,list(self.files),self.categories)
            qa=dict(samples=samples,events=events,frames=len(self.files),counts=counts,sampled_device_peak_bytes=peak,
                    peak_torch_reserved_bytes=reserved)
            draft=dict(coco=coco,qa=qa,exported=False)
            with self.lock:
                if self.stopping:
                    raise InterruptedError()
                save(self.draft_path,draft)
                self.draft=draft
                if rerun:
                    save(self.out/"marked_frames.json",[])
                    self.marks.clear()
                self.process=None
                self.update_revision()
                self.job.update(stage="complete")
                self.live.notify_all()
        except Exception as exc:
            with self.lock:
                self.process=None
                self.job.update(stage="stopped" if self.stopping else "error",error="" if self.stopping else str(exc))
                self.live.notify_all()


def handler(work):
    class Handler(BaseHTTPRequestHandler):
        def send(self, data, mime="application/json", status=200):
            if not isinstance(data,bytes):
                data=json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(data)

        def stream_frames(self):
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            with work.lock:
                run_id=work.run_id
                offset=max(0,len(work.updates)-1)
            try:
                while True:
                    with work.live:
                        work.live.wait_for(lambda: len(work.updates)>offset or work.job["stage"]!="full" or run_id!=work.run_id, timeout=10)
                        events=work.updates[offset:] if run_id==work.run_id else []
                        offset+=len(events)
                        finished=work.job["stage"]!="full" or run_id!=work.run_id
                    for event in events:
                        self.wfile.write(("data: "+json.dumps(event)+"\n\n").encode())
                    if finished:
                        self.wfile.write(b"event: finished\ndata: {}\n\n")
                        self.wfile.flush()
                        return
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                pass

        def do_GET(self):
            path=unquote(urlsplit(self.path).path)
            if path=="/":
                return self.send((ROOT/"annotation_app.html").read_bytes(),"text/html; charset=utf-8")
            if path=="/studio.js":
                return self.send((ROOT/"studio.js").read_bytes(),"text/javascript; charset=utf-8")
            if path=="/api/live":
                return self.stream_frames()
            if path=="/api/state":
                with work.lock:
                    return self.send(work.state())
            if path.startswith("/poles_merged/"):
                frame=work.files.get(path.removeprefix("/poles_merged/"))
                if frame:
                    return self.send(frame.read_bytes(),mimetypes.guess_type(frame.name)[0] or "application/octet-stream")
            with work.lock:
                if path=="/api/catalog":
                    return self.send(work.catalog())
                if path.startswith("/coco/recording/"):
                    group=path.removeprefix("/coco/recording/")
                    if group in work.groups and work.recording_export(group).exists():
                        return self.send(work.recording_export(group).read_bytes())
                if path=="/coco/full.json" and work.final.exists():
                    return self.send(work.final.read_bytes())
            self.send_error(404)

        def do_POST(self):
            origin=f"http://127.0.0.1:{self.server.server_port}"
            if self.headers.get("Origin")!=origin or self.headers.get("Host")!=origin[7:]:
                return self.send(dict(error="Open the local app to submit changes"),status=403)
            try:
                size=int(self.headers.get("Content-Length",0))
                limit=64*1024*1024 if self.path=="/api/import" else 8192
                if not 0<size<=limit:
                    raise ValueError("Invalid request length")
                body=json.loads(self.rfile.read(size))
                if not isinstance(body,dict):
                    raise ValueError("Expected an object")
                if self.path=="/api/browse":
                    code="from tkinter import Tk,filedialog; import json; r=Tk(); r.withdraw(); r.attributes('-topmost', True); print(json.dumps(filedialog.askdirectory(parent=r))); r.destroy()"
                    proc=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True)
                    if proc.returncode:
                        raise ValueError("Folder picker unavailable. Paste a folder path instead.")
                    return self.send(dict(path=json.loads(proc.stdout)))
                work.command(self.path.removeprefix("/api/"),body)
                self.send(dict(ok=True))
            except (ValueError,OSError) as exc:
                self.send(dict(error=str(exc)),status=400)

        def log_message(self,*args):
            pass
    return Handler


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__=="__main__":
    if "--web" not in sys.argv and "--no-browser" not in sys.argv and "--port" not in sys.argv:
        from desktop_studio import main
        sys.exit(main())
    if "--web" in sys.argv:
        sys.argv.remove("--web")
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    workspace=Workspace(load(ROOT/"pool_dataset/studio_folders.json") or ROOT/"poles_merged",ROOT/"pool_dataset")
    try:
        server=StudioServer(("127.0.0.1",args.port),handler(workspace))
    except OSError:
        url=f"http://127.0.0.1:{args.port}/"
        with urlopen(url+"api/state",timeout=2) as response:
            state=json.load(response)
        if "hasDraft" not in state or "revision" not in state:
            raise
        if not args.no_browser:
            webbrowser.open(url)
        print("Studio is already running at",url)
        sys.exit(0)
    with server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print(url,flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()
