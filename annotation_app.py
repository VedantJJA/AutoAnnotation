"""Workspace management, sample/draft storage, and COCO assembly."""
import colorsys
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading

from PIL import Image
from pool_annotation import CATEGORIES, EXTENSIONS, ROOT, natural_key, save, validate


def normalize_box_list(value):
    if value is None:
        return []
    if isinstance(value, list) and len(value) == 4 and all(type(n) in (int, float) for n in value):
        return [list(map(float, value))]
    if isinstance(value, list):
        return [list(map(float, b)) for b in value]
    raise ValueError("Invalid rectangle list")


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
        self.pausing=False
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
        raw_samples = load(self.samples_path)
        if raw_samples is None:
            raw_samples = {}
            for group in self.groups:
                seed = load(output/("seed_boxes.json" if group==self.primary else f"seed_boxes_{group}.json"))
                if seed and seed["frame"] in self.files:
                    raw_samples[seed["frame"]] = seed["boxes"]
        self.samples = {
            f: {c["name"]: normalize_box_list(boxes.get(c["name"])) for c in self.categories}
            for f, boxes in raw_samples.items() if f in self.files
        }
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
        elif action=="import-yolo":
            draft=self.import_yolo(body.get("folder"),body.get("group"),categories,add)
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
        samples={f:{c["name"]:normalize_box_list(boxes.get(c["name"])) for c in categories} for f,boxes in self.samples.items()}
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
        for a in entries("annotations"):
            iid,cid=a.get("image_id"),a.get("category_id")
            if type(iid) is not int or type(cid) is not int or iid not in imported or cid not in remap:
                raise ValueError("Annotation references an unknown image or tag")
            key,category=imported[iid],remap[cid]
            box=a.get("bbox")
            if not isinstance(box,list) or len(box)!=4 or any(type(n) not in (float,int) or not math.isfinite(n) for n in box):
                raise ValueError("Invalid rectangle on "+key)
            x,y,w,h=box
            im,anns=records[key]
            if not (0<=x<x+w<=im["width"] and 0<=y<y+h<=im["height"]):
                raise ValueError("Rectangle outside image bounds on "+key)
            attrs=a.get("attributes") if isinstance(a.get("attributes"),dict) else {}
            track_id=attrs.get("track_id") if type(attrs.get("track_id")) is int else category
            anns.append(dict(category_id=category,bbox=list(map(float,box)),area=float(w*h),
                             segmentation=[],iscrowd=0,attributes=dict(track_id=track_id)))
        for key in self.files:
            if key not in records:
                records[key]=image_record(key)
        coco=assemble(list(self.files),records,self.files,categories=categories)
        qa=dict(self.draft["qa"]) if self.draft else {}
        qa["events"]=[e for e in qa.get("events",[]) if e.get("frame") not in touched]
        qa["frames"]=len(self.files)
        return dict(coco=coco,qa=qa,exported=False)

    def import_yolo(self,folder_path,group,categories,add):
        if not folder_path or not Path(folder_path).is_dir():
            raise ValueError("Choose a valid YOLO labels folder")
        folder=Path(folder_path)
        if group is not None and group not in self.groups:
            raise ValueError("Unknown recording")
        allowed=set(self.groups[group] if group else self.files)
        stems={}
        for key in allowed:
            stems.setdefault(self.files[key].stem,[]).append(key)
        class_names=None
        for cand in (folder/"classes.txt",folder.parent/"classes.txt"):
            if cand.is_file():
                class_names=[line.strip() for line in cand.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                break
        if class_names is None:
            for cand in (folder/"data.yaml",folder.parent/"data.yaml"):
                if cand.is_file():
                    import yaml
                    data=yaml.safe_load(cand.read_text(encoding="utf-8-sig")) or {}
                    names_cfg=data.get("names")
                    if isinstance(names_cfg,list):
                        class_names=[str(n) for n in names_cfg]
                    elif isinstance(names_cfg,dict):
                        class_names=[str(names_cfg[k]) for k in sorted(names_cfg,key=int)]
                    break
        if class_names is None:
            class_names=[c["name"] for c in categories]
        records=frame_records(self.draft["coco"]) if self.draft else {}
        touched=set()
        txt_files=sorted(folder.glob("*.txt"))
        if not txt_files:
            raise ValueError("No .txt label files found in this folder")
        for txt in txt_files:
            if txt.name=="classes.txt":
                continue
            matches=stems.get(txt.stem,[])
            if len(matches)!=1:
                continue
            key=matches[0]
            touched.add(key)
            with Image.open(self.files[key]) as image:
                w_img,h_img=image.size
            anns=[]
            for line in txt.read_text(encoding="utf-8-sig").splitlines():
                parts=line.strip().split()
                if len(parts)<5:
                    continue
                cls_idx=int(float(parts[0]))
                cx,cy,bw,bh=map(float,parts[1:5])
                cname=class_names[cls_idx] if 0<=cls_idx<len(class_names) else f"class_{cls_idx}"
                cat_id=add(cname)
                x=max(0.0,min(float(w_img)-1,(cx-bw/2)*w_img))
                y=max(0.0,min(float(h_img)-1,(cy-bh/2)*h_img))
                pw=max(1.0,min(float(w_img)-x,bw*w_img))
                ph=max(1.0,min(float(h_img)-y,bh*h_img))
                anns.append(dict(category_id=cat_id,bbox=[x,y,pw,ph],area=float(pw*ph),
                                 segmentation=[],iscrowd=0,attributes=dict(track_id=cat_id)))
            records[key]=(dict(file_name=key,width=w_img,height=h_img),anns)
        if not touched:
            raise ValueError("No label filenames matched images in the selected scope")
        for key in self.files:
            if key not in records:
                with Image.open(self.files[key]) as image:
                    records[key]=(dict(file_name=key,width=image.width,height=image.height),[])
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
                results.setdefault(images[a["image_id"]],{}).setdefault(names[a["category_id"]],[]).append(a["bbox"])
        return dict(**self.state(),groups=self.groups,base=self.base,primary=self.primary,
                    categories=self.categories,colors=self.colors,sources=list(map(str,self.sources)),marked=sorted(self.marks),output=str(self.out),samples=self.samples,results=results,events=self.draft["qa"].get("events",[]) if self.draft else [])

    def validate_boxes(self,frame,boxes):
        if frame not in self.files or not isinstance(boxes,dict) or set(boxes)!={c["name"] for c in self.categories}:
            raise ValueError("Expected a known frame and its workspace tags")
        with Image.open(self.files[frame]) as image:
            width,height=image.size
        for box_list in boxes.values():
            if not isinstance(box_list,list):
                raise ValueError("Expected a list of rectangles per tag")
            for box in box_list:
                if not isinstance(box,list) or len(box)!=4 or any(type(n) not in (int,float) for n in box):
                    raise ValueError("Invalid rectangle")
                x,y,w,h=box
                if not (0<=x<x+w<=width and 0<=y<y+h<=height):
                    raise ValueError("Rectangle is outside this frame")

    def command(self, action, body):
        with self.lock:
            if action in ("stop","pause"):
                if self.job["stage"] in ("full","train") and body.get("run_id")==self.run_id:
                    self.pausing=(action=="pause" and self.job["stage"]=="full")
                    self.stopping=(action=="stop" or self.job["stage"]=="train")
                    if self.process and self.process.poll() is None:
                        if os.name=="nt":
                            # Windows venv launchers can own a second Python process
                            # which holds the GPU context and the progress pipe.
                            subprocess.run(["taskkill","/PID",str(self.process.pid),"/T","/F"],
                                           capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
                        else:
                            self.process.terminate()
                return
            if self.job["stage"] in ("full","train"):
                raise ValueError("A background job is already running")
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
            if action in ("add-tag","delete-tag","import","import-yolo"):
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
                    for box in boxes[name]:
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
            elif action in ("full","rerun","continue"):
                if not self.categories:
                    raise ValueError("Add a tag before tracking")
                start_from=None
                if action=="continue":
                    if frame not in self.files:
                        raise ValueError("Unknown frame")
                    if frame not in self.samples:
                        raise ValueError("Annotate and save this frame as a sample first")
                    k_group=next(g for g,frames in self.groups.items() if frame in frames)
                    k_keys=self.groups[k_group]
                    k_idx=k_keys.index(frame)
                    targets=set(k_keys[k_idx:])
                    group_names=list(self.groups)
                    for g in group_names[group_names.index(k_group)+1:]:
                        if any(f in self.samples for f in self.groups[g]):
                            targets.update(self.groups[g])
                    start_from=(k_group,k_idx)
                else:
                    targets=set(self.files) if action=="full" else set(self.marks)
                    if action=="rerun" and (not targets or not self.draft):
                        raise ValueError("Mark frames in an annotated dataset first")
                    missing=[g for g,frames in self.groups.items() if targets.intersection(frames) and not any(f in self.samples for f in frames)]
                    if missing:
                        raise ValueError("Add a sample in "+", ".join(missing))
                self.stopping=False
                self.pausing=False
                self.updates = []
                self.run_id += 1
                self.job=dict(run_id=self.run_id,stage="full",kind=action,done=0,total=len(targets),frame="",error="")
                threading.Thread(target=self.run,args=(self.samples.copy(),targets,action=="rerun",start_from),daemon=True).start()
                return
            elif action=="train":
                cfg=dict(body)
                epochs=int(cfg.get("epochs",50))
                if epochs<1:
                    raise ValueError("Epochs must be at least 1")
                self.stopping=False
                self.pausing=False
                self.run_id += 1
                self.job=dict(run_id=self.run_id,stage="train",kind="train",done=0,total=epochs,frame="Preparing dataset…",error="")
                threading.Thread(target=self.run_train,args=(cfg,),daemon=True).start()
                return
            else:
                raise ValueError("Unknown action")
            self.update_revision()

    def recording_export(self,group):
        return self.out/"recordings"/group/"annotations/instances_default.json"

    def run(self,samples,targets,rerun,start_from=None):
        records=frame_records(self.draft["coco"]) if (rerun or (start_from and self.draft)) else {}
        events=[e for e in self.draft["qa"].get("events",[]) if e.get("frame") not in targets] if (rerun or (start_from and self.draft)) else []
        peak=reserved=0
        by_name_cat={c["name"]:c["id"] for c in self.categories}
        def save_partial_draft():
            snapshot=dict(records)
            for k in self.files:
                if k not in snapshot:
                    with Image.open(self.files[k]) as im:
                        snapshot[k]=(dict(file_name=k,width=im.width,height=im.height),[])
            coco=assemble(list(self.files),snapshot,self.files,categories=self.categories)
            counts=validate(coco,list(self.files),self.categories)
            qa=dict(samples=samples,events=events,frames=len(self.files),counts=counts,
                    sampled_device_peak_bytes=peak,peak_torch_reserved_bytes=reserved)
            draft=dict(coco=coco,qa=qa,exported=False)
            save(self.draft_path,draft)
            with self.lock:
                self.draft=draft
        try:
            with TemporaryDirectory(dir=self.out) as folder:
                tmp=Path(folder)
                for group,keys in self.groups.items():
                    selected=targets.intersection(keys)
                    if not selected:
                        continue
                    # Include intervening frames between a mark and its nearest human
                    # sample. Only publish the requested frames from those intervals.
                    if rerun:
                        spans=tracking_intervals(keys,samples,selected)
                    elif start_from and group==start_from[0]:
                        spans=[(start_from[1],len(keys)-1)]
                    else:
                        spans=[(0,len(keys)-1)]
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
                                if self.stopping or self.pausing:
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
                                            with Image.open(self.files[key]) as im:
                                                anns=[]
                                                for cname,box_list in event["boxes"].items():
                                                    cid=by_name_cat.get(cname)
                                                    if cid is None:
                                                        continue
                                                    for box in normalize_box_list(box_list):
                                                        anns.append(dict(category_id=cid,bbox=list(map(float,box)),
                                                                         area=float(box[2]*box[3]),iscrowd=0,segmentation=[],
                                                                         attributes=dict(track_id=cid)))
                                                records[key]=(dict(file_name=key,width=im.width,height=im.height),anns)
                                            with self.lock:
                                                self.job["done"]+=1
                                                self.job["frame"]=key
                                                self.updates.append(dict(event,frame=key,done=self.job["done"]))
                                                self.live.notify_all()
                                                save_now=(self.job["done"]%50==0)
                                            if save_now:
                                                save_partial_draft()
                                status=proc.wait()
                            if self.stopping or self.pausing:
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
                if self.stopping or self.pausing:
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
            if records:
                save_partial_draft()
            with self.lock:
                self.process=None
                if records:
                    self.update_revision()
                if self.pausing:
                    self.job.update(stage="paused",error="")
                else:
                    self.job.update(stage="stopped" if self.stopping else "error",error="" if self.stopping else str(exc))
                self.live.notify_all()

    def run_train(self,cfg):
        try:
            with TemporaryDirectory(dir=self.out) as folder:
                tmp=Path(folder)
                coco_path=cfg.get("coco_path")
                if coco_path:
                    coco=load(Path(coco_path))
                    if not coco:
                        raise ValueError("Could not read COCO file")
                    image_dirs=[Path(cfg["images_dir"])] if cfg.get("images_dir") else list(self.sources)
                    files_map={}
                    for im in coco["images"]:
                        fname=im["file_name"]
                        p=Path(fname)
                        if p.is_file():
                            files_map[fname]=str(p)
                        elif fname in self.files:
                            files_map[fname]=str(self.files[fname])
                        else:
                            for d in image_dirs:
                                cand=d/Path(fname).name
                                if cand.is_file():
                                    files_map[fname]=str(cand)
                                    break
                else:
                    if self.draft and self.draft["coco"]["annotations"]:
                        coco=self.draft["coco"]
                    elif self.samples:
                        records={}
                        for k,boxes in self.samples.items():
                            with Image.open(self.files[k]) as im:
                                anns=[]
                                for c in self.categories:
                                    for box in normalize_box_list(boxes.get(c["name"])):
                                        anns.append(dict(category_id=c["id"],bbox=list(map(float,box)),
                                                         area=float(box[2]*box[3]),iscrowd=0,segmentation=[],
                                                         attributes=dict(track_id=c["id"])))
                                records[k]=(dict(file_name=k,width=im.width,height=im.height),anns)
                        coco=assemble(list(records),records,self.files,categories=self.categories)
                    else:
                        raise ValueError("No annotations available to train on. Annotate or import boxes first.")
                    files_map={k:str(v) for k,v in self.files.items()}
                save(tmp/"coco.json",coco)
                save(tmp/"files.json",files_map)
                save(tmp/"config.json",dict(
                    coco=str(tmp/"coco.json"),
                    files=str(tmp/"files.json"),
                    workdir=str(tmp),
                    base_model=cfg.get("base_model","yolo26n.pt"),
                    epochs=int(cfg.get("epochs",50)),
                    imgsz=int(cfg.get("imgsz",640)),
                    batch=int(cfg.get("batch",16)),
                    output_onnx=str(cfg["output_onnx"]),
                ))
                args=[sys.executable,"-u",str(ROOT/"annotation_app.py"),"--train-onnx",str(tmp/"config.json")]
                with (tmp/"train.log").open("w",encoding="utf-8") as log:
                    with self.lock:
                        if self.stopping:
                            raise InterruptedError()
                        proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=log,text=True,errors="replace")
                        self.process=proc
                    with proc:
                        for line in proc.stdout:
                            if line.startswith("TRAIN_EPOCH "):
                                ev=json.loads(line[12:])
                                with self.lock:
                                    self.job["done"]=ev["epoch"]
                                    self.job["total"]=ev["epochs"]
                                    self.job["frame"]=f"Epoch {ev['epoch']}/{ev['epochs']}  loss={ev.get('loss',0):.4f}"
                            elif line.startswith("TRAIN_STATUS "):
                                with self.lock:
                                    self.job["frame"]=line[13:].strip()
                        status=proc.wait()
                    if self.stopping:
                        raise InterruptedError()
                    if status:
                        log.flush()
                        raise RuntimeError((tmp/"train.log").read_text(errors="replace")[-2000:])
            with self.lock:
                self.process=None
                self.job.update(stage="train_complete",frame=str(cfg["output_onnx"]),error="")
        except Exception as exc:
            with self.lock:
                self.process=None
                self.job.update(stage="stopped" if self.stopping else "error",error="" if self.stopping else str(exc))


def train_yolo_onnx(config_path):
    import random
    import shutil
    import torch
    import yaml
    from ultralytics import YOLO

    cfg=json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    coco=json.loads(Path(cfg["coco"]).read_text(encoding="utf-8-sig"))
    files_map=json.loads(Path(cfg["files"]).read_text(encoding="utf-8-sig"))
    work=Path(cfg["workdir"])
    categories=coco["categories"]
    cat_to_idx={c["id"]:i for i,c in enumerate(categories)}
    names={i:c["name"] for i,c in enumerate(categories)}
    by_img={im["id"]:(im,[]) for im in coco["images"]}
    for ann in coco["annotations"]:
        if ann["image_id"] in by_img and ann["category_id"] in cat_to_idx:
            by_img[ann["image_id"]][1].append(ann)
    items=[(im,anns) for im,anns in by_img.values() if anns and im["file_name"] in files_map and Path(files_map[im["file_name"]]).is_file()]
    if not items:
        raise ValueError("No annotated images found for training")
    random.Random(42).shuffle(items)
    if len(items)>=5:
        split=max(1,int(len(items)*0.85))
        splits=dict(train=items[:split],val=items[split:])
    else:
        splits=dict(train=items,val=items)
    for split_name,subset in splits.items():
        img_dir=work/"dataset"/"images"/split_name
        lbl_dir=work/"dataset"/"labels"/split_name
        img_dir.mkdir(parents=True,exist_ok=True)
        lbl_dir.mkdir(parents=True,exist_ok=True)
        for idx,(im,anns) in enumerate(subset):
            src=Path(files_map[im["file_name"]])
            stem=f"{idx:06d}_{src.stem}"
            dst_img=img_dir/f"{stem}{src.suffix}"
            try:
                os.link(src,dst_img)
            except OSError:
                shutil.copy2(src,dst_img)
            lines=[]
            iw,ih=float(im["width"]),float(im["height"])
            for a in anns:
                x,y,w,h=a["bbox"]
                cx=(x+w/2)/iw
                cy=(y+h/2)/ih
                lines.append(f"{cat_to_idx[a['category_id']]} {cx:.6f} {cy:.6f} {w/iw:.6f} {h/ih:.6f}")
            (lbl_dir/f"{stem}.txt").write_text("\n".join(lines),encoding="utf-8")
    data_yaml=work/"dataset"/"data.yaml"
    data_yaml.write_text(yaml.safe_dump(dict(path=str(work/"dataset"),train="images/train",val="images/val",names=names)),encoding="utf-8")
    print("TRAIN_STATUS Starting training…",flush=True)
    model=YOLO(cfg["base_model"])
    def on_epoch_end(trainer):
        items=getattr(trainer,"loss_items",None)
        if isinstance(items,dict):
            loss=sum(float(v.item() if hasattr(v,"item") else v) for v in items.values())
        elif hasattr(items,"sum"):
            loss=float(items.sum().item())
        else:
            loss=0.0
        print("TRAIN_EPOCH "+json.dumps(dict(epoch=trainer.epoch+1,epochs=trainer.epochs,loss=loss)),flush=True)
    model.add_callback("on_train_epoch_end",on_epoch_end)
    device=0 if torch.cuda.is_available() else "cpu"
    batch=cfg["batch"] if cfg["batch"]>0 else -1
    results=model.train(data=str(data_yaml),epochs=cfg["epochs"],imgsz=cfg["imgsz"],batch=batch,
                        device=device,project=str(work/"runs"),name="train",exist_ok=True,workers=0,verbose=True)
    save_dir=Path(results.save_dir)
    best=save_dir/"weights"/"best.pt"
    weights=best if best.is_file() else save_dir/"weights"/"last.pt"
    print("TRAIN_STATUS Exporting ONNX…",flush=True)
    exported=Path(YOLO(str(weights)).export(format="onnx",imgsz=cfg["imgsz"],simplify=False))
    out_onnx=Path(cfg["output_onnx"])
    out_onnx.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(exported,out_onnx)
    print("TRAIN_DONE "+json.dumps(dict(onnx=str(out_onnx))),flush=True)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--train-onnx":
        train_yolo_onnx(sys.argv[2])
        sys.exit(0)
    from desktop_studio import main
    sys.exit(main())
