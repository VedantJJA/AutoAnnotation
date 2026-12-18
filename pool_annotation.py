import argparse
from collections import Counter
from itertools import combinations, groupby
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Thread
from unittest.mock import patch

import cv2
import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
NAMES = {1: "blue_pole", 2: "red_pole", 3: "yellow_pole"}
COLORS = {1: (255, 123, 0), 2: (85, 45, 255), 3: (10, 214, 255)}
CATEGORIES = [dict(id=i, name=n, supercategory="") for i, n in NAMES.items()]
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def natural_key(path):
    return [int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)", path.name)]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def seeds(path, first, *, select_new=False):
    image = read_image(first)
    h, w = image.shape[:2]
    if path.exists() and not select_new:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        boxes = {}
        for i, name in NAMES.items():
            title = f"{first.stem} | {name} | Drag cap to central hub | Enter accepts | Esc skips"
            cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(title, min(w, 1050), round(h * min(w, 1050) / w))
            x, y, bw, bh = map(int, cv2.selectROI(title, image, False, False))
            cv2.destroyWindow(title)
            boxes[name] = [x, y, bw, bh] if bw and bh else None
            if boxes[name]:
                cv2.rectangle(image, (x, y), (x+bw-1, y+bh-1), COLORS[i], 2)
        data = dict(frame=first.name, format="xywh", boxes=boxes)
        if select_new and not all(boxes.values()):
            raise ValueError("New three-pole base was incomplete. Previous seed boxes retained.")
        save(path, data)
    if data["frame"] != first.name or data["format"] != "xywh" or set(data["boxes"]) != set(NAMES.values()):
        raise ValueError(f"Wrong frame, format or labels in {path}")
    prompts = {}
    for i, name in NAMES.items():
        box = data["boxes"][name]
        if box is not None:
            x, y, bw, bh = box
            if not (0 <= x < x+bw <= w and 0 <= y < y+bh <= h):
                raise ValueError(f"Invalid seed {name} in {path}")
            prompts[i] = np.array([x, y, x+bw, y+bh], dtype=np.float32)
    return prompts


def shaft_box(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return None
    component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, _ = stats[component]
    crop = labels[y:y+h, x:x+w] == component
    left = crop.argmax(axis=1)
    right = w - crop[:, ::-1].argmax(axis=1)
    mid = slice(h//5, max(h//5+1, 7*h//10))
    shaft = np.median((right-left)[mid])
    centers = (left + right - 1) / 2
    # Extrapolate the shaft axis through the base, including for leaning poles.
    rows = np.arange(h)
    slope = 0.0
    if len(rows[mid]) > 1:
        slope = np.polyfit(rows[mid], centers[mid], 1)[0]
    axis = slope * rows + np.median((centers - slope * rows)[mid])
    base = rows >= 7*h//10
    wide = base & ((right-left) > 1.6 * shaft)
    left[wide] = np.maximum(left[wide], np.rint(axis[wide] - (shaft-1)/2)).astype(int)
    right[wide] = np.minimum(right[wide], np.rint(axis[wide] + (shaft-1)/2) + 1).astype(int)
    # A sloping leg can continue below the hub. Keep only base rows
    # containing foreground inside the projected core of the shaft.
    core = np.abs(np.arange(w)[None, :] - axis[:, None]) <= max(1, shaft/3)
    valid = (~base | (crop & core).any(axis=1)) & (right > left)
    if not valid.any():
        return None
    xmin, xmax = left[valid].min(), right[valid].max()
    return list(map(float, (x+xmin, y, xmax-xmin, rows[valid][-1]+1)))


def check_motion(masks, boxes, history, filename, events):
    centers = {i: b[0]+b[2]/2 for i, b in boxes.items()}
    prev = history[-1] if history else {}
    earlier = history[-2] if len(history) > 1 else {}
    for a, b in combinations(boxes, 2):
        overlap = np.count_nonzero(masks[a] & masks[b])
        if overlap > 0.55 * min(masks[a].sum(), masks[b].sum()):
            events.append(dict(frame=filename, tracks=[a,b], reason="heavy mask overlap"))
        if a in prev and b in prev:
            before, after = prev[a]-prev[b], centers[a]-centers[b]
            velocity = before-(earlier[a]-earlier[b]) if a in earlier and b in earlier else 0
            if before*after < 0 and abs(before) > max(boxes[a][2], boxes[b][2]) and before*(before+velocity) > 0:
                events.append(dict(frame=filename, tracks=[a,b], reason="unexpected horizontal order reversal"))
    history[:] = [prev, centers]


def normalize_box_list(value):
    if value is None:
        return []
    if isinstance(value, list) and len(value) == 4 and all(type(n) in (int, float) for n in value):
        return [list(map(float, value))]
    if isinstance(value, list):
        return [list(map(float, b)) for b in value]
    raise ValueError("Invalid rectangle list")


def validate(data, paths, categories=None):
    categories = CATEGORIES if categories is None else categories
    labels = {c["id"]:c["name"] for c in categories}
    def require(test, message):
        if not test:
            raise ValueError(message)
    require(set(data) == {"info","licenses","images","annotations","categories"} and data["categories"] == categories, "Wrong COCO schema")
    images = data["images"]
    require(len(images) == len(paths), "Wrong image count")
    for idx, (im, path) in enumerate(zip(images, paths), 1):
        require(im["id"] == idx and im["file_name"] == (path if isinstance(path,str) else path.name), f"Image mismatch at {idx}")
        require(im["width"] > 0 and im["height"] > 0, "Invalid image dimensions")
    counts = Counter()
    for idx, ann in enumerate(data["annotations"], 1):
        fid, cat = ann["image_id"], ann["category_id"]
        require(ann["id"] == idx and 1 <= fid <= len(images), f"Invalid annotation {idx}")
        require(cat in labels and isinstance(ann.get("attributes", {}).get("track_id"), int), f"Invalid category or track_id at {idx}")
        im = images[fid-1]
        x,y,w,h = ann["bbox"]
        require(0 <= x < x+w <= im["width"] and 0 <= y < y+h <= im["height"], f"Invalid bbox at {idx}")
        require(ann["area"] == w*h and ann["iscrowd"] == 0 and ann["segmentation"] == [], f"Invalid rectangle at {idx}")
        counts[cat] += 1
    return {name: counts[i] for i,name in labels.items()}


def record_frame(path, image, masks, prompts, history, coco, qa, previews, obj_cat=None):
    h, w = image.shape[:2]
    fid = len(coco["images"])+1
    coco["images"].append(dict(id=fid, file_name=path.name, width=w, height=h))
    boxes = {}
    obj_cat = obj_cat or {i: i for i in prompts}
    for i, mask in masks.items():
        cat_id = obj_cat[i]
        name = NAMES[cat_id]
        color = COLORS[cat_id]
        if name in ("blue_pole","red_pole","yellow_pole"):
            box = shaft_box(mask)
        else:
            rect = cv2.boundingRect(mask.astype(np.uint8))
            box = list(map(float,rect)) if rect[2] and rect[3] else None
        if box is None:
            qa.append(dict(frame=path.name, track_id=i, reason="no visible mask; possible exit or tracking loss"))
            continue
        boxes[i] = box
        x,y,bw,bh = map(int, box)
        anns = coco["annotations"]
        anns.append(dict(id=len(anns)+1, image_id=fid, category_id=cat_id, bbox=box,
                         area=box[2]*box[3], iscrowd=0, segmentation=[], attributes=dict(track_id=i)))
        if previews:
            cv2.rectangle(image, (x,y), (x+bw-1,y+bh-1), color, 2)
            pos = (min(x,max(0,w-115)), max(20,y-5))
            cv2.putText(image, name, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(image, name, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    if set(masks) != set(prompts):
        raise ValueError(f"SAM returned unexpected object IDs at {path.name}")
    check_motion(masks, boxes, history, path.name, qa)
    if previews and not cv2.imwrite(str(previews/path.name), image):
        raise OSError(f"Could not write preview for {path}")


def report_frame(path, annotations):
    if os.environ.get("POOL_REPORT_PROGRESS") == "1":
        boxes = {}
        for a in annotations:
            boxes.setdefault(NAMES[a["category_id"]], []).append(a["bbox"])
        print("POOL_FRAME " + json.dumps(dict(frame=path.name,boxes=boxes)), flush=True)


def track(predictor, paths, prompts, coco, qa, previews, anchor=0, samples=None, obj_cat=None, obj_slot=None):
    history = []
    if not prompts:
        for path in paths:
            record_frame(path, read_image(path), {}, prompts, history, coco, qa, previews)
            report_frame(path, [])
        return
    # SAM's stock JPEG loader holds the whole resized clip in memory. Supply
    # the same normalized tensors on demand, directly from the original PNGs.
    from PIL import Image
    import torch

    h,w = read_image(paths[0]).shape[:2]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

    class Frames:
        def __len__(self):
            return len(paths)

        def __getitem__(self, idx):
            with Image.open(paths[idx]) as image:
                if image.size != (w,h):
                    raise ValueError(f"Frame dimensions changed at {paths[idx]}")
                size = (predictor.image_size, predictor.image_size)
                rgb = np.array(image.convert("RGB").resize(size))
            tensor = torch.from_numpy(rgb).permute(2,0,1).float()
            return tensor.div_(255).sub_(mean).div_(std)

    with patch("sam2.sam2_video_predictor.load_video_frames", return_value=(Frames(), h, w)):
        state = predictor.init_state(video_path=str(paths[0].parent), offload_video_to_cpu=True, offload_state_to_cpu=False)
    if samples is None:
        for i,box in prompts.items():
            predictor.add_new_points_or_box(state, frame_idx=anchor, obj_id=i, box=box)
    else:
        empty = np.zeros((h,w), dtype=bool)
        for idx, boxes in samples.items():
            for obj_id, (label, slot) in obj_slot.items():
                tag_boxes = normalize_box_list(boxes.get(label))
                if slot < len(tag_boxes):
                    x,y,width,height = tag_boxes[slot]
                    predictor.add_new_points_or_box(state, frame_idx=idx, obj_id=obj_id,
                                                    box=np.array([x,y,x+width,y+height],dtype=np.float32))
                else:
                    predictor.add_new_mask(state, frame_idx=idx, obj_id=obj_id, mask=empty)
    # Store small per-frame results in time order even when tracking backwards.
    results = {}
    for reverse in ([False, True] if anchor else [False]):
        history = []
        stream = predictor.propagate_in_video(state, start_frame_idx=anchor, reverse=reverse)
        for idx, ids, logits in stream:
            masks = dict(zip(ids, (logits[:,0] > 0).cpu().numpy(), strict=True))
            del logits
            frame = dict(images=[], annotations=[])
            if idx == anchor and reverse:
                history.append({a["attributes"]["track_id"]: a["bbox"][0]+a["bbox"][2]/2
                                for a in results[idx]["annotations"]})
                continue
            record_frame(paths[idx], read_image(paths[idx]), masks, prompts, history, frame, qa, previews, obj_cat)
            if samples is not None and idx in samples:
                # The hand-drawn sample is authoritative on its own frame.
                frame["annotations"] = []
                for cat_id, name in NAMES.items():
                    for box in normalize_box_list(samples[idx].get(name)):
                        frame["annotations"].append(dict(category_id=cat_id, bbox=list(map(float,box)),
                            area=float(box[2]*box[3]), iscrowd=0, segmentation=[], attributes=dict(track_id=cat_id)))
            results[idx] = frame
            report_frame(paths[idx],frame["annotations"])
            # Keep only recent non-conditioning memory frames on GPU so VRAM stays flat and fast.
            for obj_dict in state["output_dict_per_obj"].values():
                non_cond = obj_dict["non_cond_frame_outputs"]
                for t in [k for k in non_cond if abs(k - idx) > 32]:
                    del non_cond[t]
    predictor.reset_state(state)
    del state
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    for idx in range(len(paths)):
        frame = results[idx]
        image = frame["images"][0]
        image["id"] = len(coco["images"])+1
        coco["images"].append(image)
        for ann in frame["annotations"]:
            ann.update(image_id=image["id"], id=len(coco["annotations"])+1)
            coco["annotations"].append(ann)


class VramMonitor:
    def __init__(self):
        self.peak_bytes = 0

    def __enter__(self):
        self.process = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        for line in self.process.stdout:
            if line.strip().isdigit():
                self.peak_bytes = max(self.peak_bytes, int(line.strip()) * 1024**2)

    def __exit__(self, *exc):
        self.process.terminate()
        self.process.wait()
        self.thread.join()
        self.process.stdout.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["seed","pilot","full","validate"])
    parser.add_argument("--frames", type=Path, default=ROOT/"poles_merged")
    parser.add_argument("--output", type=Path, default=ROOT/"pool_dataset")
    parser.add_argument("--base-frame", help="Select three new boxes on this exact input filename in seed mode")
    parser.add_argument("--approve-pilot", action="store_true", help="Confirm human review before full propagation")
    parser.add_argument("--direct-full", action="store_true", help="Track all recordings directly from their saved seed boxes")
    parser.add_argument("--samples", type=Path, help="Per-frame sample boxes for full propagation")
    parser.add_argument("--frame-list",type=Path,help="Ordered frames for a recording or tracking interval")
    parser.add_argument("--categories",type=Path,help="Workspace COCO category definitions")
    args = parser.parse_args()
    if args.categories:
        CATEGORIES[:] = json.loads(args.categories.read_text())
        NAMES.clear()
        NAMES.update({c["id"]:c["name"] for c in CATEGORIES})
        for i in NAMES:
            COLORS.setdefault(i,(180,200,80))
    sample_data = json.loads(args.samples.read_text()) if args.samples else None
    if sample_data is not None and not (args.mode == "full" and args.direct_full):
        parser.error("--samples requires full --direct-full")
    out = args.output
    paths = sorted((p for p in args.frames.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS), key=natural_key)
    if args.frame_list:
        paths=[args.frames/name for name in json.loads(args.frame_list.read_text())]
    if not paths or (len(paths) < 20 and not args.direct_full):
        parser.error("At least 20 pilot images are required.")
    if args.base_frame:
        base = next((p for p in paths if p.name == args.base_frame), None)
        if args.mode != "seed" or base is None:
            parser.error("--base-frame requires seed mode and an existing input filename")
        seeds(out/"seed_boxes.json", base, select_new=True)
        return
    pilot = out/"pilot_instances.json"
    final = out/"annotations"/"instances_default.json"
    if args.mode == "validate":
        print(validate(json.loads(final.read_text()), paths))
        return
    def recording(path):
        match = re.search(r"recording\d+", path.stem, re.I)
        return match.group().lower() if match else "sequence"

    seed_file = out/"seed_boxes.json"
    base = paths[0]
    if seed_file.exists():
        filename = json.loads(seed_file.read_text(encoding="utf-8-sig"))["frame"]
        base = next((p for p in paths if p.name == filename), None)
        if base is None:
            parser.error(f"Seed frame missing from input: {filename}")
    clip = [p for p in paths if recording(p) == recording(base)]
    start = 0 if clip.index(base) < 20 else min(clip.index(base), len(clip)-20)
    pilot_paths = clip[max(0,start):max(0,start)+20]
    if len(pilot_paths) != 20 and not args.direct_full:
        parser.error("Seed recording has fewer than 20 frames")
    first = seeds(seed_file, base) if sample_data is None else {}
    seed_data = json.loads(seed_file.read_text(encoding="utf-8-sig")) if seed_file.exists() else None
    if args.mode == "full" and not args.direct_full:
        if not args.approve_pilot or not pilot.exists():
            parser.error("Full propagation requires a completed pilot and explicit --approve-pilot.")
        validate(json.loads(pilot.read_text()), pilot_paths)
        qa_data = json.loads((out/"pilot_qa.json").read_text())
        if qa_data.get("seed_boxes") != seed_data:
            parser.error("Rerun the pilot for these seed boxes before full propagation.")
    elif args.mode != "full":
        paths = pilot_paths
    if args.mode == "seed":
        return
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    free,total = torch.cuda.mem_get_info()
    if free <= 0:
        raise RuntimeError("Insufficient free GPU memory")
    previews = out/"pilot_preview" if args.mode == "pilot" else None
    if previews:
        previews.mkdir(parents=True, exist_ok=True)
    coco = dict(info=dict(description="Underwater pool poles"), licenses=[], images=[], annotations=[], categories=CATEGORIES)
    qa = []
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_path = ROOT / "models" / "sam2.1_hiera_base_plus.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}. Run setup.ps1 first.")
    with VramMonitor() as meter, torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_b+.yaml",
            str(model_path), device="cuda", apply_postprocessing=False)
        for name,group in groupby(paths, recording):
            batch = list(group)
            if sample_data is not None:
                samples = {idx:sample_data[p.name] for idx,p in enumerate(batch) if p.name in sample_data}
                if not samples:
                    raise ValueError(f"No sample frames in {name}")
                obj_cat, obj_slot = {}, {}
                next_obj = 1
                for cat_id, label in NAMES.items():
                    max_n = max((len(normalize_box_list(boxes.get(label))) for boxes in samples.values()), default=0)
                    for slot in range(max_n):
                        obj_cat[next_obj] = cat_id
                        obj_slot[next_obj] = (label, slot)
                        next_obj += 1
                prompts = {obj_id: True for obj_id in obj_cat}
                anchor = min(samples)
                present_cats = set(obj_cat.values())
            else:
                samples = None
                obj_cat = obj_slot = None
                prompts = first if base in batch else seeds(out/f"seed_boxes_{name}.json", batch[0])
                anchor = batch.index(base) if base in batch else 0
                present_cats = set(prompts.keys())
            for i in NAMES.keys()-present_cats:
                qa.append(dict(frame=batch[0].name, track_id=i, reason="unseeded for this recording"))
            track(predictor, batch, prompts, coco, qa, previews, anchor, samples, obj_cat, obj_slot)
    if meter.peak_bytes <= 0:
        raise RuntimeError(f"Device VRAM check failed, sampled peak {meter.peak_bytes} bytes")
    counts = validate(coco, paths)
    dest = pilot if previews else final
    save(dest, coco)
    validate(json.loads(dest.read_text()), paths)
    save(out/f"{args.mode}_qa.json", dict(events=qa, counts=counts, frames=len(paths), seed_boxes=seed_data,
         peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(), sampled_device_peak_bytes=meter.peak_bytes))
    print(len(paths), "frames", counts, "QA events:", len(qa))
    if previews:
        print(previews.resolve(), "\nPlease explicitly approve the previews before full propagation.")


if __name__ == "__main__":
    main()
