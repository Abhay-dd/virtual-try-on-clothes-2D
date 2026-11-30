"""Modular, geometry-first upper-body virtual try-on pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import math
import os
import time

import cv2
import numpy as np


class PipelineError(Exception):
    def __init__(self, message: str, code: str = "pipeline_error"):
        super().__init__(message)
        self.code = code


@dataclass
class Landmark:
    name: str
    normalized: tuple[float, float]
    pixel: tuple[int, int]
    confidence: float


@dataclass
class BodyGeometry:
    landmarks: dict[str, Landmark]
    shoulder_width: float
    torso_width: float
    torso_length: float
    center: tuple[float, float]
    shoulder_angle: float
    segmentation: np.ndarray
    torso_mask: np.ndarray
    left_arm_mask: np.ndarray
    right_arm_mask: np.ndarray
    backend: str
    stage_timings: dict[str, float] = field(default_factory=dict)
    torso_profile: np.ndarray | None = None
    person_contour: np.ndarray | None = None
    neck_center: tuple[float, float] | None = None
    neck_width: float = 0.0
    human_parsing: np.ndarray | None = None
    human_parsing_ms: float = 0.0


@dataclass
class GarmentData:
    image: np.ndarray
    mask: np.ndarray
    contour: np.ndarray
    box: tuple[int, int, int, int]
    anchors: dict[str, tuple[float, float]]
    confidence: dict[str, float]
    torso_mask: np.ndarray | None = None
    left_sleeve_mask: np.ndarray | None = None
    right_sleeve_mask: np.ndarray | None = None


def decode_image(raw: bytes, max_side: int = 1800) -> np.ndarray:
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise PipelineError("Image is empty or larger than 15 MB.", "invalid_size")
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise PipelineError("The uploaded file is not a readable image.", "invalid_image")
    h, w = image.shape[:2]
    if min(h, w) < 160:
        raise PipelineError("Use an image at least 160 pixels wide and tall.", "low_resolution")
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        image = cv2.resize(image, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    return image


def image_quality(image: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {"width": int(image.shape[1]), "height": int(image.shape[0]),
            "blur_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
            "brightness": round(float(gray.mean()), 1)}


def _measure_torso_profile(seg: np.ndarray, shoulder_center: np.ndarray,
                           hip_center: np.ndarray, axis: np.ndarray,
                           shoulder_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure the central segmented component on cross-sections from shoulders to hips."""
    h, w = seg.shape
    down = hip_center - shoulder_center
    length = max(1.0, float(np.linalg.norm(down)))
    down /= length
    # Signed distances from the shoulder line; choose the connected foreground run
    # nearest the projected body center, which excludes detached background regions.
    levels = np.linspace(.025, 1.0, 49, dtype=np.float32)
    measured = []
    profile_mask = np.zeros_like(seg)
    for t in levels:
        c = shoulder_center + down * (length * float(t))
        half_band = max(1, int(round(shoulder_width * .012)))
        yy, xx = np.where(seg[max(0, int(c[1])-half_band):min(h, int(c[1])+half_band+1)] > 0)
        if not len(xx):
            measured.append((float(t), -shoulder_width*.42, shoulder_width*.42)); continue
        y0=max(0,int(c[1])-half_band)
        coords=np.column_stack((xx,yy+y0)).astype(np.float32)
        along=(coords-c)@axis
        across=(coords-c)@down
        # Restrict to shoulder/hip span and select pixels near the body centerline;
        # the central connected interval is the torso even when arms touch it.
        keep=(np.abs(across)<=half_band+1) & (np.abs(along)<=shoulder_width*.72)
        vals=np.sort(along[keep])
        if len(vals)<4:
            measured.append((float(t), -shoulder_width*.42, shoulder_width*.42)); continue
        # Fill small segmentation gaps, then use the central foreground run containing 0.
        bins=np.arange(int(vals.min())-1,int(vals.max())+2,dtype=np.int32)
        hist=np.histogram(np.rint(vals).astype(np.int32),bins=bins)[0]
        occupied=hist>0
        occupied=np.convolve(occupied.astype(np.uint8),np.ones(5,np.uint8),mode='same')>0
        zero=int(np.clip(-bins[0],0,len(occupied)-1))
        if not occupied[zero]:
            candidates=np.where(occupied)[0]
            if not len(candidates):
                measured.append((float(t), -shoulder_width*.42, shoulder_width*.42)); continue
            zero=int(candidates[np.argmin(np.abs(candidates-zero))])
        lo=hi=zero
        while lo>0 and occupied[lo-1]: lo-=1
        while hi+1<len(occupied) and occupied[hi+1]: hi+=1
        left=float(bins[lo]); right=float(bins[hi+1])
        left=float(np.clip(left,-shoulder_width*.55,-shoulder_width*.12))
        right=float(np.clip(right,shoulder_width*.12,shoulder_width*.55))
        measured.append((float(t),left,right))
    arr=np.asarray(measured,np.float32)
    # Build a torso ribbon directly from measured segmentation boundaries.
    left_pts=[]; right_pts=[]
    for t,left,right in arr:
        c=shoulder_center+down*(length*float(t))
        left_pts.append(c+axis*left); right_pts.append(c+axis*right)
    poly=np.round(np.vstack([left_pts,right_pts[::-1]])).astype(np.int32)
    cv2.fillPoly(profile_mask,[poly],255)
    profile_mask=cv2.bitwise_and(profile_mask,seg)
    contour,_=cv2.findContours(seg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    person_contour=max(contour,key=cv2.contourArea) if contour else np.empty((0,1,2),np.int32)
    return arr, profile_mask, person_contour


def analyze_person(image: np.ndarray) -> BodyGeometry:
    """MoveNet landmarks plus the retained LiteRT person-segmentation head."""
    selected_backend = os.environ.get("CORTEXIA_POSE_BACKEND", "movenet").lower()
    h, w = image.shape[:2]
    pose_started = time.perf_counter()
    try:
        from .litert_pose import get_runtime
        if selected_backend == "litert":
            # Rollback option for the previously active direct LiteRT pose+mask pipeline.
            points, visibility, probabilities, presence, detection = get_runtime().infer(image)
            ids = {"nose": 0, "left_shoulder": 11, "right_shoulder": 12,
                   "left_elbow": 13, "right_elbow": 14, "left_wrist": 15,
                   "right_wrist": 16, "left_hip": 23, "right_hip": 24}
            landmarks: dict[str, Landmark] = {}
            for name, index in ids.items():
                x, y = points[index]
                px = int(np.clip(round(float(x)), 0, w - 1))
                py = int(np.clip(round(float(y)), 0, h - 1))
                landmarks[name] = Landmark(name, (float(x / w), float(y / h)),
                                           (px, py), float(visibility[index]))
            pose_ms = (time.perf_counter() - pose_started) * 1000
            segmentation_ms = 0.0  # returned in the same detector/landmarker call
            runtime_name = f"litert_cpu_xnnpack (det={detection:.3f}, presence={presence:.3f})"
        else:
            from .pose_estimator import get_pose_estimator
            pose = get_pose_estimator().estimate(image)
            pose_points = get_pose_estimator().get_landmarks(pose)
            landmarks = {
                name: Landmark(name, point.normalized, point.pixel, point.confidence)
                for name, point in pose_points.items()
            }
            pose_ms = (time.perf_counter() - pose_started) * 1000
            segmentation_started = time.perf_counter()
            probabilities = get_runtime().segment(image)
            segmentation_ms = (time.perf_counter() - segmentation_started) * 1000
            runtime_name = "movenet_lightning_litert_cpu_xnnpack+litert_person_segmentation"
    except Exception as exc:
        if isinstance(exc, PipelineError):
            raise
        if isinstance(exc, ValueError):
            raise PipelineError(str(exc), "pose_not_found") from exc
        raise PipelineError("The CPU pose runtime could not initialize or process this image.",
                            "pose_unavailable") from exc
    critical = [landmarks[k] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    if min(x.confidence for x in critical) < 0.35:
        raise PipelineError("Shoulder or hip landmarks are hidden. Try a clearer, front-facing photo.",
                            "weak_landmarks")
    seg = (probabilities > 0.35).astype(np.uint8) * 255
    if not np.any(seg):
        raise PipelineError("Person segmentation returned an empty mask.", "segmentation_failed")
    seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    human_parsing = None
    human_parsing_ms = 0.0
    try:
        from .human_parser import get_human_parser
        human_parsing, human_parsing_ms = get_human_parser().infer(image)
        human_parsing = np.where(seg > 0, human_parsing, 0).astype(np.uint8)
    except Exception:
        # Parsing is an additional clothing cue. A parser error must retain the
        # existing conservative silhouette + pose behavior for this request.
        human_parsing = None
    ls, rs = landmarks["left_shoulder"].pixel, landmarks["right_shoulder"].pixel
    lh, rh = landmarks["left_hip"].pixel, landmarks["right_hip"].pixel
    left_x, right_x = min(ls[0], rs[0]), max(ls[0], rs[0])
    top_y, hip_y = int((ls[1] + rs[1]) / 2), int((lh[1] + rh[1]) / 2)
    mid_x = int((left_x + right_x) / 2)
    sw = max(1.0, math.dist(ls, rs))
    torso_len = max(1.0, hip_y - top_y)
    shoulder_center = (np.asarray(ls,np.float32)+np.asarray(rs,np.float32))/2
    hip_center = (np.asarray(lh,np.float32)+np.asarray(rh,np.float32))/2
    axis = np.asarray([1.0,0.0],np.float32) if ls[0] <= rs[0] else np.asarray([-1.0,0.0],np.float32)
    if axis[0] < 0: axis=-axis
    silhouette_started=time.perf_counter()
    profile, torso, person_contour = _measure_torso_profile(seg,shoulder_center,hip_center,axis,sw)
    torso_width = float(max(1, right_x - left_x))
    arm_masks = []
    for side in ("left", "right"):
        mask = np.zeros((h, w), np.uint8)
        a, b, c = (landmarks[f"{side}_{part}"].pixel for part in ("shoulder", "elbow", "wrist"))
        cv2.line(mask, a, b, 255, max(8, int(sw * .12)))
        cv2.line(mask, b, c, 255, max(6, int(sw * .09)))
        arm_masks.append(cv2.bitwise_and(mask, seg))
    angle = math.degrees(math.atan2(rs[1] - ls[1], rs[0] - ls[0]))
    return BodyGeometry(landmarks, sw, torso_width, torso_len, (mid_x, (top_y + hip_y) / 2),
                        angle, seg, torso, arm_masks[0], arm_masks[1],
                        runtime_name,
                        {"pose_estimation_ms": pose_ms,
                         "person_segmentation_ms": segmentation_ms,
                         "body_silhouette_ms": (time.perf_counter()-silhouette_started)*1000},
                        profile,person_contour,tuple(shoulder_center),float(sw*.18),
                        human_parsing,human_parsing_ms)


def analyze_garment(image: np.ndarray) -> GarmentData:
    """Extract a foreground silhouette, contour, and normalized geometry anchors."""
    h,w=image.shape[:2]
    # Foreground/background estimate from border pixels; fall back to GrabCut when contrast is weak.
    border=np.concatenate([image[0],image[-1],image[:,0],image[:,-1]],axis=0)
    bg=np.median(border,axis=0)
    distance=np.linalg.norm(image.astype(np.float32)-bg.astype(np.float32),axis=2)
    mask=(distance>max(18,float(np.percentile(distance,35)))).astype(np.uint8)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n, labels, stats, _=cv2.connectedComponentsWithStats(mask,8)
    if n>1:
        i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])); mask=(labels==i).astype(np.uint8)*255
    if cv2.countNonZero(mask)<0.04*h*w:
        gc=np.zeros((h,w),np.uint8); bgd=np.zeros((1,65),np.float64); fgd=np.zeros((1,65),np.float64)
        rect=(max(1,int(w*.08)),max(1,int(h*.05)),max(2,int(w*.84)),max(2,int(h*.9)))
        try:
            cv2.grabCut(image,gc,rect,bgd,fgd,3,cv2.GC_INIT_WITH_RECT)
            mask=np.where((gc==1)|(gc==3),255,0).astype(np.uint8)
        except cv2.error: pass
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours or cv2.contourArea(max(contours,key=cv2.contourArea))<0.03*h*w:
        raise PipelineError("Could not isolate the garment. Use a clear product photo with visible edges.","garment_mask_failed")
    contour=max(contours,key=cv2.contourArea); x,y,bw,bh=cv2.boundingRect(contour)
    # Normalize crop to garment-local space so anchors remain attached during warping.
    crop=image[y:y+bh,x:x+bw].copy(); cmask=mask[y:y+bh,x:x+bw].copy()
    ys,xs=np.where(cmask>0); hh,ww=cmask.shape
    top=int(np.percentile(ys,2)); bottom=int(np.percentile(ys,98)); midx=(ww-1)/2
    # Locate the upper shoulder/sleeve span from the widest stable row in the upper
    # silhouette. Neck points use the actual top-center mask extent, not fixed image fractions.
    row_widths=[]
    for yy in range(top+max(1,int((bottom-top)*.08)),top+max(2,int((bottom-top)*.38))):
        row_x=np.where(cmask[yy]>0)[0]
        row_widths.append((len(row_x),yy,row_x))
    _,row,rowpts=max(row_widths,key=lambda item:item[0]) if row_widths else (0,top,xs)
    if len(rowpts)<2: rowpts=xs
    left=int(np.percentile(rowpts,3)); right=int(np.percentile(rowpts,97))
    upper_center_x=(left+right)/2
    neck_candidates=[]
    for yy in range(top,min(hh,top+max(3,int((bottom-top)*.16)))):
        row_x=np.where(cmask[yy]>0)[0]
        if len(row_x):
            groups=np.split(row_x,np.where(np.diff(row_x)>max(3,int(ww*.025)))[0]+1)
            run=min(groups,key=lambda a:abs(float(a.mean())-upper_center_x))
            if len(run)>=4:
                neck_candidates.append((yy,int(run[0]),int(run[-1]),len(run)))
    if neck_candidates:
        # The narrowest central foreground run above the chest approximates the
        # collar opening span; this uses the observed contour, not crop fractions.
        neck_y,neck_left_x,neck_right_x,_=min(neck_candidates,key=lambda item:item[3])
    else:
        neck_y=top+int((bottom-top)*.06)
        neck_left_x=int(upper_center_x-.11*(right-left)); neck_right_x=int(upper_center_x+.11*(right-left))
    side_y=int(top+(bottom-top)*.56)
    side_rows=np.where(cmask[max(0,side_y-2):min(hh,side_y+3)].max(axis=0)>0)[0]
    if len(side_rows)<2: side_rows=xs
    hem_y=int(np.percentile(ys,97))
    hem_rows=np.where(cmask[max(0,hem_y-2):min(hh,hem_y+3)].max(axis=0)>0)[0]
    if len(hem_rows)<2: hem_rows=xs
    norm=lambda x,y:(float(np.clip(x/max(ww-1,1),0,1)),float(np.clip(y/max(hh-1,1),0,1)))
    # Track the foreground run crossing the garment center at each scanline. This is
    # the torso; foreground outside that run is assigned to the independently warped sleeves.
    torso_mask=np.zeros_like(cmask)
    torso_edges=[]
    for yy in range(top,hem_y+1):
        row_x=np.where(cmask[yy]>0)[0]
        if not len(row_x): continue
        groups=np.split(row_x,np.where(np.diff(row_x)>max(3,int(ww*.025)))[0]+1)
        central=[run for run in groups if run[0]<=midx<=run[-1]]
        run=max(central,key=len) if central else min(groups,key=lambda a:abs((a[0]+a[-1])/2-midx))
        torso_mask[yy,run[0]:run[-1]+1]=cmask[yy,run[0]:run[-1]+1]
        torso_edges.append((yy,int(run[0]),int(run[-1])))
    sleeve_left=cv2.bitwise_and(cmask,cv2.bitwise_not(torso_mask))
    # Assign the detached side regions to the matching sleeve based on image position.
    # Construct sleeve masks from original silhouette outside the torso center-run.
    outside=cv2.bitwise_and(cmask,cv2.bitwise_not(torso_mask))
    sleeve_left=np.zeros_like(cmask); sleeve_left[:,:int(midx)]=outside[:,:int(midx)]
    sleeve_right=np.zeros_like(cmask); sleeve_right[:,int(midx):]=outside[:,int(midx):]
    edge_at=lambda frac: min(torso_edges,key=lambda e:abs(e[0]-(top+(hem_y-top)*frac))) if torso_edges else (side_y,int(np.percentile(side_rows,3)),int(np.percentile(side_rows,97)))
    arm_y,arm_l,arm_r=edge_at(.34); side_y,side_l,side_r=edge_at(.61)
    hem_y,hem_l,hem_r=edge_at(.98)
    # Shoulder anchors use the actual silhouette span at its broad upper cross-section.
    upper_shoulders=[edge for edge in torso_edges if top+(hem_y-top)*.10<=edge[0]<=top+(hem_y-top)*.36]
    shoulder_edge=max(upper_shoulders,key=lambda edge:edge[2]-edge[1]) if upper_shoulders else (row,left,right)
    shoulder_y,shoulder_l,shoulder_r=shoulder_edge
    anchors={"shoulder_left":norm(shoulder_l,shoulder_y),
      "shoulder_right":norm(shoulder_r,shoulder_y),
      "neck_left":norm(neck_left_x,neck_y),"neck_right":norm(neck_right_x,neck_y),
      "armhole_left":norm(arm_l,arm_y),"armhole_right":norm(arm_r,arm_y),
      "side_left":norm(side_l,side_y),"side_right":norm(side_r,side_y),
      "hem_left":norm(hem_l,hem_y),"hem_center":norm((hem_l+hem_r)//2,hem_y),
      "hem_right":norm(hem_r,hem_y),"sleeve_left":norm(left,row),"sleeve_right":norm(right,row),
      "center":norm(midx,(top+hem_y)/2)}
    conf={k:(.55 if k.startswith("neck") else .68 if k.startswith("armhole") else .78) for k in anchors}
    local_contours,_=cv2.findContours(cmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return GarmentData(crop,cmask,max(local_contours,key=cv2.contourArea),
                       (x,y,bw,bh),anchors,conf,torso_mask,sleeve_left,sleeve_right)


def _dense_mesh_warp(
    src: np.ndarray,
    src_mask: np.ndarray,
    destination_size: tuple[int, int],
    source_mesh: np.ndarray,
    target_mesh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a structured, dense piecewise-affine mesh and remap RGB/mask identically."""
    out_w, out_h = destination_size
    rows, cols = source_mesh.shape[:2]
    map_x = np.full((out_h, out_w), -1, np.float32)
    map_y = np.full((out_h, out_w), -1, np.float32)
    valid = np.zeros((out_h, out_w), np.uint8)

    # The structured grid preserves adjacency; unlike a Delaunay mesh over sparse guesses,
    # triangles cannot connect unrelated sleeve, neckline, and hem anchors.
    for row in range(rows - 1):
        for col in range(cols - 1):
            a = (row, col)
            b = (row, col + 1)
            c = (row + 1, col)
            d = (row + 1, col + 1)
            for indices in ((a, b, d), (a, d, c)):
                src_tri = np.array([source_mesh[i] for i in indices], np.float32)
                dst_tri = np.array([target_mesh[i] for i in indices], np.float32)
                area = cv2.contourArea(dst_tri)
                if area < 0.05:
                    continue
                x0 = max(0, int(math.floor(float(dst_tri[:, 0].min()))))
                y0 = max(0, int(math.floor(float(dst_tri[:, 1].min()))))
                x1 = min(out_w, int(math.ceil(float(dst_tri[:, 0].max()))) + 1)
                y1 = min(out_h, int(math.ceil(float(dst_tri[:, 1].max()))) + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                # OpenCV remap coordinates refer to pixel centers at integer coordinates.
                px, py = xx.astype(np.float32), yy.astype(np.float32)
                p0, p1, p2 = dst_tri
                denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
                if abs(float(denom)) < 1e-6:
                    continue
                w0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) / denom
                w1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) / denom
                w2 = 1 - w0 - w1
                inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
                if not np.any(inside):
                    continue
                mx = w0 * src_tri[0, 0] + w1 * src_tri[1, 0] + w2 * src_tri[2, 0]
                my = w0 * src_tri[0, 1] + w1 * src_tri[1, 1] + w2 * src_tri[2, 1]
                region_x = map_x[y0:y1, x0:x1]
                region_y = map_y[y0:y1, x0:x1]
                region_valid = valid[y0:y1, x0:x1]
                # Shared triangle edges map to the same source edge. The first owner avoids
                # any rasterization-order seam while leaving a single continuous field.
                take = inside & (region_valid == 0)
                region_x[take] = mx[take]
                region_y[take] = my[take]
                region_valid[take] = 255

    warped = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    warped_mask = cv2.remap(src_mask, map_x, map_y, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_mask = cv2.bitwise_and(warped_mask, valid)
    return warped, warped_mask


def _foreground_arm_mask(body: BodyGeometry, side: str, shoulder_width: float,
                         skin_mask: np.ndarray | None = None) -> np.ndarray:
    """Conservative pose-guided foreground arm: uncertain wrist points are never used."""
    h, w = body.segmentation.shape
    mask = np.zeros((h, w), np.uint8)
    shoulder = body.landmarks[f"{side}_shoulder"]
    elbow = body.landmarks[f"{side}_elbow"]
    wrist = body.landmarks[f"{side}_wrist"]
    s = shoulder.pixel
    arm_width = max(8, int(round(shoulder_width * .13)))
    if elbow.confidence >= .45:
        e = elbow.pixel
        cv2.line(mask, s, e, 255, arm_width, cv2.LINE_AA)
        cv2.circle(mask, e, arm_width // 2, 255, -1, cv2.LINE_AA)
        if wrist.confidence >= .45:
            cv2.line(mask, e, wrist.pixel, 255, max(6, int(arm_width*.72)), cv2.LINE_AA)
            cv2.circle(mask, wrist.pixel, max(5, int(shoulder_width*.07)), 255, -1, cv2.LINE_AA)
    else:
        # A shoulder-centered patch is safer than extrapolating an unreliable arm pose.
        cv2.ellipse(mask, s, (arm_width, arm_width), 0, 0, 360, 255, -1, cv2.LINE_AA)
    mask=cv2.bitwise_and(mask,body.segmentation)
    return cv2.bitwise_and(mask,skin_mask) if skin_mask is not None else mask


def _face_referenced_skin_mask(person: np.ndarray, body: BodyGeometry,
                               shoulder_width: float) -> np.ndarray | None:
    """Find foreground skin chroma relative to a small face patch for arm compositing."""
    h,w=person.shape[:2]
    nose=body.landmarks["nose"].pixel
    ycrcb=cv2.cvtColor(person,cv2.COLOR_BGR2YCrCb)
    radius=max(3,int(round(shoulder_width*.055)))
    patch=np.zeros((h,w),np.uint8)
    cv2.circle(patch,nose,radius,255,-1)
    patch=cv2.bitwise_and(patch,body.segmentation)
    ys,xs=np.where(patch>0)
    if len(xs)<8: return None
    sample=ycrcb[ys,xs]
    cr,cb=np.median(sample[:,1]),np.median(sample[:,2])
    cr_delta=max(18.0,float(np.percentile(np.abs(sample[:,1]-cr),90))*2.5)
    cb_delta=max(14.0,float(np.percentile(np.abs(sample[:,2]-cb),90))*2.5)
    skin=((np.abs(ycrcb[:,:,1].astype(np.float32)-cr)<=cr_delta)&
          (np.abs(ycrcb[:,:,2].astype(np.float32)-cb)<=cb_delta)&
          (ycrcb[:,:,0]>45)&(ycrcb[:,:,0]<245)).astype(np.uint8)*255
    skin=cv2.bitwise_and(skin,body.segmentation)
    return skin


def _replacement_mask(body: BodyGeometry, shoulder_width: float,
                     face_cut: int, foreground_arms: np.ndarray,
                     protected_mask: np.ndarray | None = None) -> np.ndarray:
    """Build the clothing region from segmented torso bounds; protect face and limbs."""
    h, w = body.segmentation.shape
    width = max(3, int(round(shoulder_width*.035)) | 1)
    grown = cv2.dilate(body.torso_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(width,width)))
    grown = cv2.bitwise_and(grown, body.segmentation)
    grown[:int(np.clip(face_cut,0,h)),:] = 0
    grown = cv2.bitwise_and(grown, cv2.bitwise_not(cv2.dilate(foreground_arms,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,int(shoulder_width*.035)|1),)*2))))
    if protected_mask is not None:
        grown = cv2.bitwise_and(grown, cv2.bitwise_not(protected_mask))
    soft=cv2.GaussianBlur(grown,(0,0),sigmaX=max(1,shoulder_width*.012))
    soft[foreground_arms>0]=0
    soft[:int(np.clip(face_cut,0,h)),:]=0
    return soft


def _sleeve_target_mesh(body: BodyGeometry, side: str, source_mesh: np.ndarray,
                        torso_mesh: np.ndarray, shoulder_axis: np.ndarray,
                        garment_anchor_v: float, garment_height: int) -> np.ndarray:
    """Deform the outer sleeve toward confident arm joints, else retain torso silhouette."""
    rows, cols = torso_mesh.shape[:2]
    shoulder = min((body.landmarks["left_shoulder"],body.landmarks["right_shoulder"]),key=lambda p:p.pixel[0]) if side=="left" else max((body.landmarks["left_shoulder"],body.landmarks["right_shoulder"]),key=lambda p:p.pixel[0])
    elbow = min((body.landmarks["left_elbow"],body.landmarks["right_elbow"]),key=lambda p:p.pixel[0]) if side=="left" else max((body.landmarks["left_elbow"],body.landmarks["right_elbow"]),key=lambda p:p.pixel[0])
    wrist = min((body.landmarks["left_wrist"],body.landmarks["right_wrist"]),key=lambda p:p.pixel[0]) if side=="left" else max((body.landmarks["left_wrist"],body.landmarks["right_wrist"]),key=lambda p:p.pixel[0])
    out=torso_mesh.copy()
    if elbow.confidence < .45:
        return out
    s=np.asarray(shoulder.pixel,np.float32); e=np.asarray(elbow.pixel,np.float32)
    w=np.asarray(wrist.pixel,np.float32)
    for ri in range(rows):
        v=float(source_mesh[ri,cols//2,1]/max(1,garment_height-1))
        progress=float(np.clip((v-garment_anchor_v)/max(.05,1-garment_anchor_v),0,1))
        if progress<=.58:
            arm_center=s+(e-s)*(progress/.58)
        elif wrist.confidence>=.45:
            arm_center=e+(w-e)*((progress-.58)/.42)
        else:
            # With a weak wrist, stop short of inventing cuff placement past the elbow.
            arm_center=e+(e-s)*(.25*((progress-.58)/.42))
        split=cols//2
        for ci in range(cols):
            if side=="left" and ci>split or side=="right" and ci<split:
                continue
            weight=(split-ci)/max(1,split) if side=="left" else (ci-split)/max(1,cols-1-split)
            weight=float(np.clip(weight,0,1))
            lateral=shoulder_axis*((-1 if side=="left" else 1)*weight*.12*float(np.linalg.norm(e-s)))
            arm_target=arm_center+lateral
            # Blend the joint path with the torso correspondence so the sleeve stays
            # attached at the armhole while still following reliable elbow/wrist geometry.
            arm_target=torso_mesh[ri,ci]+(arm_target-torso_mesh[ri,ci])*.92
            out[ri,ci]=torso_mesh[ri,ci]*(1-weight)+arm_target*weight
    return out


def _bounded_boundary_mesh(source_mesh: np.ndarray, target_mesh: np.ndarray,
                           crop_origin: tuple[int, int], shoulder_width: float,
                           garment_mask: np.ndarray,
                           displacement_limit_ratio: float = 0.18) -> tuple[np.ndarray, dict[str, float]]:
    """Apply smooth, capped local fitting to the globally aligned garment mesh.

    The aligned source mesh is the stage-one similarity fit. Body-profile and sleeve
    correspondences are stage two, weighted toward outer columns and garment ends so
    internal buttons, seams and fabric texture stay close to their original geometry.
    """
    rows, cols = source_mesh.shape[:2]
    origin = np.asarray(crop_origin, np.float32)
    global_mesh = source_mesh + origin
    displacement = target_mesh - global_mesh
    dx = cv2.GaussianBlur(displacement[..., 0], (0, 0), sigmaX=1.15, sigmaY=1.15)
    dy = cv2.GaussianBlur(displacement[..., 1], (0, 0), sigmaX=1.15, sigmaY=1.15)
    smooth = np.stack((dx, dy), axis=-1)

    smoothstep = lambda x: np.square(np.clip(x, 0.0, 1.0)) * (3.0 - 2.0 * np.clip(x, 0.0, 1.0))
    # Distance is measured against the actual garment silhouette, not the mesh's
    # rectangular bounding box, so neck, armhole, side and hem vertices all get
    # boundary authority while chest-interior vertices stay comparatively stable.
    distance_map = cv2.distanceTransform((garment_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    vertex_x = np.clip(np.rint(source_mesh[..., 0]).astype(np.int32), 0, garment_mask.shape[1]-1)
    vertex_y = np.clip(np.rint(source_mesh[..., 1]).astype(np.int32), 0, garment_mask.shape[0]-1)
    vertex_inside = garment_mask[vertex_y, vertex_x] > 0
    distance_to_boundary = distance_map[vertex_y, vertex_x]
    transition = max(5.0, float(min(garment_mask.shape)) * .18)
    boundary_authority = 1.0 - smoothstep(distance_to_boundary / transition)
    weight = .20 + .80 * boundary_authority
    weight = np.where(vertex_inside, weight, .20).astype(np.float32)
    local = smooth * weight[..., None]

    magnitude = np.linalg.norm(local, axis=-1)
    limit = max(1.0, float(shoulder_width) * float(displacement_limit_ratio))
    scale = np.minimum(1.0, limit / np.maximum(magnitude, 1e-6))
    local *= scale[..., None]
    bounded = global_mesh + local
    magnitude = np.linalg.norm(local, axis=-1)
    boundary_vertices = vertex_inside & (distance_to_boundary <= max(2.0, transition * .20))
    interior_vertices = vertex_inside & (distance_to_boundary >= transition)
    stats = {
        "deformation_limit_px": float(limit),
        "deformation_mean_px": float(np.mean(magnitude[vertex_inside])) if np.any(vertex_inside) else 0.0,
        "deformation_p95_px": float(np.percentile(magnitude[vertex_inside], 95)) if np.any(vertex_inside) else 0.0,
        "deformation_max_px": float(np.max(magnitude[vertex_inside])) if np.any(vertex_inside) else 0.0,
        "boundary_deformation_mean_px": float(np.mean(magnitude[boundary_vertices])) if np.any(boundary_vertices) else 0.0,
        "interior_deformation_mean_px": float(np.mean(magnitude[interior_vertices])) if np.any(interior_vertices) else 0.0,
        "boundary_mesh_vertices": int(np.count_nonzero(boundary_vertices)),
        "interior_mesh_vertices": int(np.count_nonzero(interior_vertices)),
        "boundary_authority_mean": float(np.mean(weight[boundary_vertices])) if np.any(boundary_vertices) else 0.0,
        "interior_authority_mean": float(np.mean(weight[interior_vertices])) if np.any(interior_vertices) else 0.0,
        "mesh_boundary_distance_transition_px": float(transition),
    }
    return bounded.astype(np.float32), stats


def _locally_fit_mesh_edges_to_clothing(target_mesh: np.ndarray,
                                        parsed_clothing: np.ndarray,
                                        person_mask: np.ndarray,
                                        protected_mask: np.ndarray,
                                        center_axis: np.ndarray,
                                        down_axis: np.ndarray,
                                        shoulder_width: float,
                                        max_expansion_ratio: float = .12
                                        ) -> tuple[np.ndarray, dict[str, float]]:
    """Expand only mesh cross-sections adjacent to remaining parsed source clothing."""
    rows, cols = target_mesh.shape[:2]
    candidate = cv2.bitwise_and(parsed_clothing, person_mask)
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(protected_mask))
    yy, xx = np.where(candidate > 0)
    if len(xx) < 8:
        return target_mesh, {"local_clothing_fit_rows": 0, "local_clothing_fit_max_px": 0.0}
    coords = np.column_stack((xx, yy)).astype(np.float32)
    max_expansion = max(1.0, shoulder_width * max_expansion_ratio)
    left_expand = np.zeros(rows, np.float32)
    right_expand = np.zeros(rows, np.float32)
    fitted_rows = 0
    for ri in range(rows):
        center = (target_mesh[ri, 0] + target_mesh[ri, -1]) * .5
        relative = coords - center
        vertical = relative @ down_axis
        lateral = relative @ center_axis
        band = np.abs(vertical) <= max(3.0, shoulder_width * .035)
        plausible = band & (np.abs(lateral) <= shoulder_width * .82)
        if np.count_nonzero(plausible) < 6:
            continue
        vals = lateral[plausible]
        current_left = float(np.dot(target_mesh[ri, 0] - center, center_axis))
        current_right = float(np.dot(target_mesh[ri, -1] - center, center_axis))
        parsed_left = float(np.percentile(vals, 3))
        parsed_right = float(np.percentile(vals, 97))
        left_expand[ri] = np.clip(current_left - parsed_left, 0.0, max_expansion)
        right_expand[ri] = np.clip(parsed_right - current_right, 0.0, max_expansion)
        fitted_rows += int(left_expand[ri] > 1 or right_expand[ri] > 1)
    # Smooth row-to-row corrections and ramp them from outer columns into the mesh.
    left_expand = cv2.GaussianBlur(left_expand.reshape(-1,1),(1,5),0).reshape(-1)
    right_expand = cv2.GaussianBlur(right_expand.reshape(-1,1),(1,5),0).reshape(-1)
    u = np.linspace(0.0,1.0,cols,dtype=np.float32)
    smoothstep = lambda x: np.square(np.clip(x,0.0,1.0))*(3.0-2.0*np.clip(x,0.0,1.0))
    left_weight = 1.0-smoothstep(u/.38)
    right_weight = 1.0-smoothstep((1.0-u)/.38)
    fitted = target_mesh.copy()
    for ri in range(rows):
        fitted[ri] += center_axis * (-left_expand[ri]*left_weight + right_expand[ri]*right_weight)[:,None]
    stats={"local_clothing_fit_rows":int(fitted_rows),
           "local_clothing_fit_max_px":float(max(np.max(left_expand),np.max(right_expand))),
           "local_clothing_fit_left_max_px":float(np.max(left_expand)),
           "local_clothing_fit_right_max_px":float(np.max(right_expand))}
    return fitted,stats


def _human_parsing_debug(person: np.ndarray, class_map: np.ndarray) -> np.ndarray:
    """Return a color overlay with compact class labels for diagnostics."""
    from .human_parser import LABELS
    palette=np.asarray([
      [20,20,20],[255,215,0],[130,70,20],[255,90,180],[40,100,245],[160,80,220],
      [0,190,255],[250,60,60],[190,150,50],[80,240,240],[240,130,40],[255,160,180],
      [80,190,90],[50,140,50],[255,40,40],[190,40,40],[30,220,150],[180,180,255]],np.uint8)
    colors=palette[class_map]
    overlay=cv2.addWeighted(person,.42,colors,.58,0)
    h,w=person.shape[:2]
    cols=3; cell=max(126,w//cols); row_h=22
    rows=(len(LABELS)+cols-1)//cols
    legend=np.full((rows*row_h+8,cell*cols,3),30,np.uint8)
    for idx,(class_id,name) in enumerate(LABELS.items()):
        x=(idx%cols)*cell; y=(idx//cols)*row_h+5
        cv2.rectangle(legend,(x+3,y+3),(x+14,y+14),palette[class_id].tolist(),-1)
        cv2.putText(legend,f"{class_id}: {name}",(x+19,y+13),cv2.FONT_HERSHEY_SIMPLEX,.34,(240,240,240),1,cv2.LINE_AA)
    if legend.shape[1]!=w:
        legend=cv2.resize(legend,(w,legend.shape[0]),interpolation=cv2.INTER_AREA)
    return np.vstack([overlay,legend])


def _classify_uncovered_clothing(mask: np.ndarray, body: BodyGeometry,
                                 shoulder_center: np.ndarray, shoulder_axis: np.ndarray,
                                 torso_axis: np.ndarray, shoulder_width: float
                                 ) -> tuple[np.ndarray, dict[str, int]]:
    """Assign uncovered parsed-clothing pixels to pose-relative diagnostic regions."""
    h, w = mask.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    points = np.stack((xx, yy), axis=-1)
    rel = points - shoulder_center[None, None, :]
    lateral = np.abs(rel @ shoulder_axis)
    vertical = rel @ torso_axis
    neck = body.landmarks["nose"].pixel
    neck_center = np.asarray(neck, np.float32) + (shoulder_center - np.asarray(neck, np.float32)) * .70
    neck_distance = np.linalg.norm(points - neck_center[None, None, :], axis=-1)

    def segment_distance(start: tuple[int, int], end: tuple[int, int]) -> np.ndarray:
        a = np.asarray(start, np.float32); b = np.asarray(end, np.float32)
        ab = b - a
        t = np.clip(np.sum((points-a)*ab, axis=-1) / max(float(np.dot(ab, ab)), 1.0), 0.0, 1.0)
        projection = a + t[..., None] * ab
        return np.linalg.norm(points-projection, axis=-1)

    shoulder_pixels = [body.landmarks[f"{side}_shoulder"].pixel for side in ("left", "right")]
    elbow_pixels = [body.landmarks[f"{side}_elbow"].pixel for side in ("left", "right")]
    wrist_pixels = [body.landmarks[f"{side}_wrist"].pixel for side in ("left", "right")]
    shoulder_d = np.minimum(*(np.linalg.norm(points-np.asarray(p,np.float32),axis=-1) for p in shoulder_pixels))
    arm_d = np.minimum(*(segment_distance(s,e) for s,e in zip(shoulder_pixels,elbow_pixels)))
    for side in (0, 1):
        if body.landmarks[f"left_wrist" if side == 0 else "right_wrist"].confidence >= .45:
            arm_d = np.minimum(arm_d, segment_distance(elbow_pixels[side], wrist_pixels[side]))

    available = mask > 0
    regions = np.zeros((h, w), np.uint8)
    collar = available & (neck_distance < shoulder_width*.20) & (vertical < shoulder_width*.10)
    regions[collar] = 1; available &= ~collar
    shoulder = available & (shoulder_d < shoulder_width*.13) & (np.abs(vertical) < shoulder_width*.18)
    regions[shoulder] = 2; available &= ~shoulder
    underarm = available & (vertical > shoulder_width*.04) & (vertical < shoulder_width*.34) & (lateral > shoulder_width*.32) & (arm_d < shoulder_width*.23)
    regions[underarm] = 3; available &= ~underarm
    sleeve = available & (arm_d < shoulder_width*.18) & (lateral > shoulder_width*.24)
    regions[sleeve] = 4; available &= ~sleeve
    hips=np.mean(np.asarray([body.landmarks["left_hip"].pixel,body.landmarks["right_hip"].pixel],np.float32),axis=0)
    hip_v=float(np.dot(hips-shoulder_center,torso_axis))
    hem=available & (vertical > hip_v*.84) & (lateral < shoulder_width*.72)
    regions[hem] = 6; available &= ~hem
    regions[available] = 5
    names = {1:"collar",2:"shoulder",3:"underarm",4:"sleeve",5:"side",6:"hem"}
    return regions, {name:int(np.count_nonzero(regions==label)) for label,name in names.items()}


def try_on(person: np.ndarray, garment: np.ndarray, debug_dir: Path | None = None) -> tuple[np.ndarray,dict[str,Any]]:
    timings={}; started=time.perf_counter()
    t=time.perf_counter(); body=analyze_person(person); timings["pose_segmentation_ms"]=(time.perf_counter()-t)*1000
    timings.update(body.stage_timings)
    timings["human_parsing_ms"]=body.human_parsing_ms
    t=time.perf_counter(); g=analyze_garment(garment); timings["garment_analysis_ms"]=(time.perf_counter()-t)*1000
    h,w=person.shape[:2]
    points={name:np.array(body.landmarks[name].pixel,dtype=np.float32)
            for name in ("left_shoulder","right_shoulder","left_hip","right_hip")}
    shoulder_left,shoulder_right=sorted((points["left_shoulder"],points["right_shoulder"]),key=lambda p:p[0])
    shoulder_vector=shoulder_right-shoulder_left
    sw=float(np.linalg.norm(shoulder_vector))
    if sw<25: raise PipelineError("Shoulders are too close or unclear for fitting.","weak_landmarks")
    shoulder_axis=shoulder_vector/sw
    shoulder_center=(points["left_shoulder"]+points["right_shoulder"])/2
    fitting_skin_mask=_face_referenced_skin_mask(person,body,sw)
    hip_center=(points["left_hip"]+points["right_hip"])/2
    torso_vector=hip_center-shoulder_center
    torso_length=float(np.linalg.norm(torso_vector))
    if torso_length<sw*.55:
        raise PipelineError("The shoulder-to-hip distance is too short for a reliable shirt fit.","weak_landmarks")
    torso_axis=np.array([-shoulder_axis[1],shoulder_axis[0]],np.float32)
    if float(np.dot(torso_axis,torso_vector))<0: torso_axis=-torso_axis
    torso_length=float(np.dot(torso_vector,torso_axis))
    center_shift=torso_vector-torso_axis*torso_length
    # The silhouette helper stores signed segmentation boundaries at each shoulder-to-hip level.
    t=time.perf_counter()
    profile_t=body.torso_profile[:,0] if body.torso_profile is not None else np.linspace(.03,1.0,49,dtype=np.float32)
    profile_left=body.torso_profile[:,1] if body.torso_profile is not None else np.full_like(profile_t,-sw*.43)
    profile_right=body.torso_profile[:,2] if body.torso_profile is not None else np.full_like(profile_t,sw*.43)
    profile_left=cv2.GaussianBlur(profile_left.reshape(-1,1),(1,5),0).reshape(-1)
    profile_right=cv2.GaussianBlur(profile_right.reshape(-1,1),(1,5),0).reshape(-1)

    gh,gw=g.mask.shape
    # Global similarity registration: align measured garment shoulder anchors to
    # the person's shoulder line before applying body-profile deformation.
    garment_shoulder_left=np.asarray(g.anchors["shoulder_left"],np.float32)*np.asarray([gw-1,gh-1],np.float32)
    garment_shoulder_right=np.asarray(g.anchors["shoulder_right"],np.float32)*np.asarray([gw-1,gh-1],np.float32)
    if garment_shoulder_left[0]>garment_shoulder_right[0]:
        garment_shoulder_left,garment_shoulder_right=garment_shoulder_right,garment_shoulder_left
    source_shoulder_vector=garment_shoulder_right-garment_shoulder_left
    source_shoulder_width=max(1.0,float(np.linalg.norm(source_shoulder_vector)))
    theta=math.atan2(float(shoulder_vector[1]),float(shoulder_vector[0]))-math.atan2(float(source_shoulder_vector[1]),float(source_shoulder_vector[0]))
    scale=sw/source_shoulder_width; cs, sn=math.cos(theta)*scale, math.sin(theta)*scale
    rot=np.asarray([[cs,-sn],[sn,cs]],np.float32)
    source_center=(garment_shoulder_left+garment_shoulder_right)*.5
    target_center=(shoulder_left+shoulder_right)*.5
    affine=np.column_stack((rot,target_center-rot@source_center)).astype(np.float32)
    aligned_full=cv2.warpAffine(g.image,affine,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    aligned_mask_full=cv2.warpAffine(g.mask,affine,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    ax,ay,aw,ah=cv2.boundingRect(aligned_mask_full)
    if aw<2 or ah<2: raise PipelineError("The garment could not be aligned to the shoulder geometry.","garment_mask_failed")
    aligned_image=aligned_full[ay:ay+ah,ax:ax+aw].copy()
    aligned_mask=aligned_mask_full[ay:ay+ah,ax:ax+aw].copy()
    original_parts=[g.torso_mask,g.left_sleeve_mask,g.right_sleeve_mask]
    original_parts=[part if part is not None else g.mask for part in original_parts]
    aligned_parts=[]
    for part in original_parts:
        transformed=cv2.warpAffine(part,affine,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        aligned_parts.append(transformed[ay:ay+ah,ax:ax+aw].copy())
    assigned=cv2.max(cv2.max(aligned_parts[0],aligned_parts[1]),aligned_parts[2])
    aligned_parts[0]=cv2.max(aligned_parts[0],cv2.bitwise_and(aligned_mask,cv2.bitwise_not(assigned)))
    initial_alpha=cv2.GaussianBlur(aligned_mask_full,(0,0),sigmaX=max(1,sw*.008)).astype(np.float32)/255
    initial_preview=np.clip(person.astype(np.float32)*(1-initial_alpha[...,None])+aligned_full.astype(np.float32)*initial_alpha[...,None],0,255).astype(np.uint8)
    gh,gw=aligned_mask.shape
    rows,cols=25,17
    source_mesh=np.empty((rows,cols,2),np.float32)
    target_mesh=np.empty_like(source_mesh)
    xs=np.linspace(0,gw-1,cols,dtype=np.float32)
    ys=np.linspace(0,gh-1,rows,dtype=np.float32)
    # Shirt top is the collar; map it slightly above the shoulder axis, and map its hem
    # to the person's measured hip level. Internal rows preserve a smooth body contour.
    garment_v=np.linspace(0,1,rows,dtype=np.float32)
    long_garment=(gh/max(gw,1))>1.55
    # Long garment heuristic: preserve the complete lower silhouette by extending
    # its mesh below the hip. Lower widths are measured from person segmentation.
    extension=float(np.clip((gh/max(gw,1))/1.2,1.0,2.25)) if long_garment else 1.0
    if extension>1.0:
        extra_v=np.linspace(1.0,extension,max(3,int(rows*(extension-1))+1),dtype=np.float32)[1:]
        hseg,wseg=body.segmentation.shape
        downs=[]
        for vextra in extra_v:
            c=shoulder_center+center_shift*float(vextra)+torso_axis*(torso_length*float(vextra))
            y0=max(0,int(c[1]-sw*.035)); y1=min(hseg,int(c[1]+sw*.035)+1)
            yy,xx=np.where(body.segmentation[y0:y1]>0)
            coords=np.column_stack((xx,yy+y0)).astype(np.float32) if len(xx) else np.empty((0,2),np.float32)
            lateral=(coords-c)@shoulder_axis if len(coords) else np.empty((0,),np.float32)
            lateral=lateral[np.abs(lateral)<sw*1.6]
            if len(lateral)>=4:
                downs.append((float(vextra),float(np.percentile(lateral,2)),float(np.percentile(lateral,98))))
        if downs:
            more=np.asarray(downs,np.float32)
            profile_t=np.concatenate((profile_t,more[:,0]))
            profile_left=np.concatenate((profile_left,more[:,1]))
            profile_right=np.concatenate((profile_right,more[:,2]))
    body_v=np.clip(-0.075+(1.075*extension)*garment_v,0,extension)
    target_centers=[]
    correspondence_started=time.perf_counter()
    for ri,(sy,v) in enumerate(zip(ys,body_v)):
        source_mesh[ri,:,0]=xs
        source_mesh[ri,:,1]=sy
        center=shoulder_center+center_shift*v+torso_axis*(torso_length*v)-torso_axis*(sw*.04*(1-v))
        target_centers.append(center)
        left=float(np.interp(v,profile_t,profile_left,left=profile_left[0],right=profile_left[-1]))
        right=float(np.interp(v,profile_t,profile_right,left=profile_right[0],right=profile_right[-1]))
        # The source-space garment shoulder and chest vary independently of torso width.
        # Scale only to the measured body interval and bound local widening to the silhouette.
        for ci,u in enumerate(np.linspace(0,1,cols,dtype=np.float32)):
            target_mesh[ri,ci]=center+shoulder_axis*(left+(right-left)*float(u))
    timings["correspondence_ms"]=(time.perf_counter()-correspondence_started)*1000
    t_mesh=time.perf_counter()
    left_anchor=np.asarray(g.anchors["armhole_left"],np.float32)*np.asarray([g.mask.shape[1]-1,g.mask.shape[0]-1],np.float32)
    right_anchor=np.asarray(g.anchors["armhole_right"],np.float32)*np.asarray([g.mask.shape[1]-1,g.mask.shape[0]-1],np.float32)
    left_anchor=affine@np.asarray([left_anchor[0],left_anchor[1],1],np.float32)-np.asarray([ax,ay],np.float32)
    right_anchor=affine@np.asarray([right_anchor[0],right_anchor[1],1],np.float32)-np.asarray([ax,ay],np.float32)
    left_target=_sleeve_target_mesh(body,"left",source_mesh,target_mesh,shoulder_axis,
        float(left_anchor[1]/max(1,gh-1)),gh)
    right_target=_sleeve_target_mesh(body,"right",source_mesh,target_mesh,shoulder_axis,
        float(right_anchor[1]/max(1,gh-1)),gh)
    min_x_elbow=min((body.landmarks["left_elbow"],body.landmarks["right_elbow"]),key=lambda p:p.pixel[0])
    max_x_elbow=max((body.landmarks["left_elbow"],body.landmarks["right_elbow"]),key=lambda p:p.pixel[0])
    split=cols//2
    if min_x_elbow.confidence>=.45:
        target_mesh[:,:split+1]=left_target[:,:split+1]
    if max_x_elbow.confidence>=.45:
        target_mesh[:,split:]=right_target[:,split:]
    parsing=body.human_parsing
    dress_garment=(g.mask.shape[0]/max(1,g.mask.shape[1]))>1.55
    fit_clothing=np.zeros((h,w),np.uint8)
    if parsing is not None:
        fit_ids=[4,5,6,7] if dress_garment else [4]
        fit_clothing=np.isin(parsing,fit_ids).astype(np.uint8)*255
        fit_protected=np.isin(parsing,[2,11,14,15]).astype(np.uint8)*255
        if fitting_skin_mask is not None:
            fit_protected=cv2.max(fit_protected,fitting_skin_mask)
        target_mesh,local_clothing_fit_stats=_locally_fit_mesh_edges_to_clothing(
            target_mesh,fit_clothing,body.segmentation,fit_protected,
            shoulder_axis,torso_axis,sw)
    else:
        local_clothing_fit_stats={"local_clothing_fit_rows":0,"local_clothing_fit_max_px":0.0}
    unbounded_target_mesh=target_mesh.copy()
    target_mesh,deformation_stats=_bounded_boundary_mesh(
        source_mesh,target_mesh,(ax,ay),sw,aligned_mask)
    # One rasterized warp keeps RGB, alpha and silhouette exactly registered. Its
    # left/right control columns come from independent confidence-aware sleeve meshes.
    warped,wm=_dense_mesh_warp(aligned_image,aligned_mask,(w,h),source_mesh,target_mesh)
    timings["dense_mesh_warp_ms"]=(time.perf_counter()-t_mesh)*1000
    timings["warp_ms"]=timings["dense_mesh_warp_ms"]
    timings["body_width_fit_ms"]=(t_mesh-t)*1000
    timings["mesh_generation_ms"]=timings["body_width_fit_ms"]
    # Clamp overlay to the measured person silhouette and keep the face above the neckline.
    t=time.perf_counter(); occlusion_started=t
    wm=cv2.bitwise_and(wm,cv2.dilate(body.segmentation,np.ones((5,5),np.uint8)))
    nose=np.array(body.landmarks["nose"].pixel,np.float32)
    shoulder_y=float(shoulder_center[1])
    face_cut=int(np.clip(nose[1]+max(0,shoulder_y-nose[1])*.58,0,h))
    wm[:face_cut,:]=0
    skin_mask=fitting_skin_mask
    parse_face=np.zeros((h,w),np.uint8)
    parse_hair=np.zeros((h,w),np.uint8)
    parse_arms=np.zeros((h,w),np.uint8)
    parse_clothing=np.zeros((h,w),np.uint8)
    parse_upper=np.zeros((h,w),np.uint8)
    if parsing is not None:
        parse_face=np.isin(parsing,[11]).astype(np.uint8)*255
        parse_hair=np.isin(parsing,[2]).astype(np.uint8)*255
        parse_arms=np.isin(parsing,[14,15]).astype(np.uint8)*255
        parse_upper=np.isin(parsing,[4]).astype(np.uint8)*255
        clothing_ids=[4]
        if dress_garment:
            # Long garments can replace lower clothes within their warped coverage.
            clothing_ids.extend([5,6,7])
        parse_clothing=np.isin(parsing,clothing_ids).astype(np.uint8)*255
    parse_protected=cv2.max(parse_face,parse_hair)
    # Keep the parser's face class above the nose-to-shoulder neck band. This
    # avoids treating a shirt collar predicted as face as skin while preserving
    # the face itself; an explicit landmark-derived ellipse protects the neck.
    nose_xy=np.asarray(body.landmarks["nose"].pixel,np.float32)
    shoulder_xy=shoulder_center.astype(np.float32)
    face_protect_bottom=int(np.clip(nose_xy[1]+.78*(shoulder_xy[1]-nose_xy[1]),0,h))
    parse_face[face_protect_bottom:,:]=0
    parse_protected=cv2.max(parse_face,parse_hair)
    # The ATR ontology has no separate neck/hand/skin labels. Add face-referenced
    # exposed-skin pixels inside pose arm tubes.
    chroma_arms=[]
    if skin_mask is not None:
        for side in ("left","right"):
            tube=np.zeros((h,w),np.uint8)
            pts=[body.landmarks[f"{side}_{part}"].pixel for part in ("shoulder","elbow","wrist")]
            thick=max(8,int(round(sw*.13)))
            cv2.line(tube,pts[0],pts[1],255,thick,cv2.LINE_AA)
            cv2.line(tube,pts[1],pts[2],255,max(6,int(thick*.72)),cv2.LINE_AA)
            chroma_arms.append(cv2.bitwise_and(skin_mask,tube))
    pose_skin=cv2.max(chroma_arms[0],chroma_arms[1])
    parser_skin_arms=cv2.bitwise_and(parse_arms,skin_mask) if skin_mask is not None else np.zeros((h,w),np.uint8)
    neck_center=nose_xy+(shoulder_xy-nose_xy)*.70
    neck_protect=np.zeros((h,w),np.uint8)
    cv2.ellipse(neck_protect,tuple(np.round(neck_center).astype(int)),
        (max(4,int(sw*.11)),max(3,int(sw*.06))),0,0,360,255,-1,cv2.LINE_AA)
    neck_protect=cv2.bitwise_and(neck_protect,body.segmentation)
    protected_skin=cv2.max(cv2.max(cv2.max(parse_face,pose_skin),parser_skin_arms),neck_protect)
    protected=cv2.max(parse_protected,protected_skin)
    left_foreground=_foreground_arm_mask(body,"left",sw,skin_mask)
    right_foreground=_foreground_arm_mask(body,"right",sw,skin_mask)
    # Parser arm labels add visible skin fragments that color sampling can miss;
    # intersect them with MoveNet's arm tubes so sleeves are not lifted wholesale.
    parse_arm_foreground=cv2.bitwise_and(parse_arms,cv2.dilate(cv2.max(body.left_arm_mask,body.right_arm_mask),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,int(sw*.06)|1),)*2)))
    parse_arm_foreground=cv2.bitwise_and(parse_arm_foreground,skin_mask) if skin_mask is not None else np.zeros((h,w),np.uint8)
    left_foreground=cv2.max(left_foreground,cv2.bitwise_and(parse_arm_foreground,body.left_arm_mask))
    right_foreground=cv2.max(right_foreground,cv2.bitwise_and(parse_arm_foreground,body.right_arm_mask))
    foreground=cv2.max(left_foreground,right_foreground)
    geometry_region=_replacement_mask(body,sw,face_cut,foreground,protected)
    # A tiny seam allowance closes rasterization gaps without growing the garment
    # into a broad torso patch.
    seam_size=max(3,int(round(sw*.012))|1)
    garment_shell=cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(seam_size,seam_size)))
    if parsing is not None:
        # SCHP supplies semantic clothing pixels, but only pixels covered by the
        # fitted garment (plus a few seam pixels) may be removed.
        target_region=cv2.bitwise_and(garment_shell,body.segmentation)
        replacement=cv2.bitwise_and(parse_clothing,target_region)
        replacement=cv2.bitwise_and(replacement,body.segmentation)
        replacement=cv2.bitwise_and(replacement,cv2.bitwise_not(cv2.dilate(protected,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))))
    else:
        # Preserve the prior conservative geometry route if parsing cannot run.
        replacement=cv2.bitwise_and(geometry_region,garment_shell)
    # Never place the new garment on protected face, hair, exposed skin or the
    # foreground arm reconstruction. These are restored as the final layer too.
    protected_grow=cv2.dilate(cv2.max(protected,foreground),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    wm=cv2.bitwise_and(wm,body.segmentation)
    if parsing is not None:
        clothing_domain=cv2.dilate(parse_clothing,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        wm=cv2.bitwise_and(wm,clothing_domain)
    wm=cv2.bitwise_and(wm,cv2.bitwise_not(protected_grow))
    replacement=cv2.bitwise_and(replacement,cv2.bitwise_not(protected_grow))
    timings["occlusion_mask_ms"]=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    # The final composite layers the warped garment directly over the original person
    # image, avoiding flat-color inpainting artifacts.
    base=person.copy()
    alpha=cv2.GaussianBlur(wm,(0,0),sigmaX=max(0.7,sw*.004)).astype(np.float32)/255
    alpha_domain=cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    alpha=np.where(alpha_domain>0,alpha,0)
    alpha[protected_grow>0]=0
    alpha=np.clip(alpha,0,1)[...,None]
    timings["inpaint_ms"]=0.0
    timings["occlusion_ms"]=timings["occlusion_mask_ms"]
    t=time.perf_counter()
    composite_alpha=alpha
    result=np.clip(base.astype(np.float32)*(1-composite_alpha)+warped.astype(np.float32)*composite_alpha,0,255).astype(np.uint8)
    foreground_alpha=cv2.GaussianBlur(foreground,(0,0),sigmaX=max(1,sw*.012)).astype(np.float32)/255
    foreground_alpha=np.clip(foreground_alpha,0,1)[...,None]
    result=np.clip(result.astype(np.float32)*(1-foreground_alpha)+person.astype(np.float32)*foreground_alpha,0,255).astype(np.uint8)
    restored=np.maximum(protected_grow,foreground)>0
    result[restored]=person[restored]
    timings["alpha_compositing_ms"]=(time.perf_counter()-t)*1000
    timings["compositing_ms"]=timings["alpha_compositing_ms"]
    timings["occlusion_blending_ms"]=(time.perf_counter()-occlusion_started)*1000
    overlap=float(np.count_nonzero(wm & body.torso_mask)/max(1,np.count_nonzero(wm)))
    active_widths=np.linalg.norm(target_mesh[:,0]-target_mesh[:,-1],axis=1)
    torso_width_fit=float(np.median(active_widths[5:-1])/sw)
    neck_anchor=np.mean(np.asarray([g.anchors["neck_left"],g.anchors["neck_right"]],np.float32),axis=0)
    neck_source=np.asarray([neck_anchor[0]*(g.mask.shape[1]-1),
                            neck_anchor[1]*(g.mask.shape[0]-1),1],np.float32)
    neck_aligned=affine@neck_source-np.asarray([ax,ay],np.float32)
    neck_row=int(np.clip(round(float(neck_aligned[1]/max(gh-1,1))*(rows-1)),0,rows-1))
    neck_col=int(np.clip(round(float(neck_aligned[0]/max(gw-1,1))*(cols-1)),0,cols-1))
    fitted_neck=target_mesh[neck_row,neck_col]
    anatomical_neck=nose+0.70*(shoulder_center-nose)
    # Engineering diagnostics, not model accuracy.
    quality={"torso_overlap":round(overlap,3),"landmark_min_confidence":round(min(v.confidence for v in body.landmarks.values()),3),
      "warp_method":"dense_structured_piecewise_affine_25x17","measured_torso_width_to_shoulders":round(torso_width_fit,3),
      "fit_score":round(float(np.clip(.45+.4*overlap,0,1)),3),
      "fit_score_is_accuracy":False,"warnings":[]}
    if overlap < 0.2:
        quality["warnings"].append("Garment has limited overlap with the estimated torso.")
    if min(body.landmarks[k].confidence for k in ("left_elbow", "right_elbow", "left_wrist", "right_wrist")) < 0.45:
        quality["warnings"].append(
            "One or more arm landmarks are low confidence; the fit keeps conservative silhouette-based sleeve placement."
        )
    if parsing is None:
        quality["warnings"].append(
            "Human parsing unavailable; used the prior conservative person-mask replacement fallback."
        )

    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
        cleaned = cv2.inpaint(person, replacement, 3, cv2.INPAINT_TELEA)

        replacement_pixels = int(np.count_nonzero(replacement > 127))
        foreground_pixels = int(np.count_nonzero(foreground))
        if parsing is not None:
            replacement_overlap_pixels = int(np.count_nonzero((replacement > 127) & (parse_clothing > 0)))
            replacement_overlap_ratio = float(replacement_overlap_pixels / max(1, replacement_pixels))
            upper_clothing_pixels = int(np.count_nonzero(parse_upper))
            protected_pixels = int(np.count_nonzero(protected))
        else:
            replacement_overlap_pixels = 0
            replacement_overlap_ratio = 0.0
            upper_clothing_pixels = 0
            protected_pixels = 0

        clothing_leakage_proxy = (
            int(np.count_nonzero((parse_clothing > 0) & (geometry_region > 0) & (wm == 0) & (protected_grow == 0)))
            if parsing is not None
            else 0
        )
        uncovered_clothing = (
            ((parse_clothing > 0) & (geometry_region > 0) & (wm == 0) & (protected_grow == 0)).astype(np.uint8) * 255
            if parsing is not None
            else np.zeros((h, w), np.uint8)
        )
        leakage_regions, leakage_region_counts = _classify_uncovered_clothing(
            uncovered_clothing, body, shoulder_center, shoulder_axis, torso_axis, sw
        )

        count, component_labels, component_stats, component_centroids = cv2.connectedComponentsWithStats(
            (uncovered_clothing > 0).astype(np.uint8), 8
        )
        garment_distance = cv2.distanceTransform((wm == 0).astype(np.uint8), cv2.DIST_L2, 3)
        body_edge = cv2.morphologyEx(
            (body.segmentation > 0).astype(np.uint8) * 255,
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        body_boundary_distance = cv2.distanceTransform((body_edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
        arm_union = cv2.max(cv2.max(body.left_arm_mask, body.right_arm_mask), foreground)
        arm_distance = cv2.distanceTransform((arm_union == 0).astype(np.uint8), cv2.DIST_L2, 3)

        hem_points = np.asarray(target_mesh[-1], np.float32)
        hem_order = np.argsort(hem_points[:, 0])
        hem_x, hem_y = hem_points[hem_order, 0], hem_points[hem_order, 1]
        unique_x, unique_idx = np.unique(hem_x, return_index=True)
        hem_x, hem_y = unique_x, hem_y[unique_idx]
        hemline_y = np.interp(np.arange(w, dtype=np.float32), hem_x, hem_y)
        yy_grid, xx_grid = np.indices((h, w), dtype=np.float32)
        hem_distance = np.abs(yy_grid - hemline_y[None, :])

        region_class = {1: "COLLAR", 2: "OTHER", 3: "OTHER", 4: "SLEEVE", 5: "SIDE", 6: "HEM"}
        component_records = []
        for component_id in range(1, count):
            x, y, bw, bh, area = [int(v) for v in component_stats[component_id]]
            ys, xs = np.where(component_labels == component_id)
            if not len(xs):
                continue
            vals, counts = np.unique(leakage_regions[ys, xs], return_counts=True)
            category = region_class.get(int(vals[np.argmax(counts)]), "OTHER")
            cx, cy = [float(v) for v in component_centroids[component_id]]
            component_records.append(
                {
                    "id": component_id,
                    "class": category,
                    "area_px": area,
                    "bbox_xywh": [x, y, bw, bh],
                    "centroid_xy_px": [round(cx, 2), round(cy, 2)],
                    "distance_to_fitted_garment_px": {
                        "centroid": round(float(garment_distance[int(round(cy)), int(round(cx))]), 2),
                        "mean": round(float(np.mean(garment_distance[ys, xs])), 2),
                    },
                    "distance_to_body_boundary_px": {
                        "centroid": round(float(body_boundary_distance[int(round(cy)), int(round(cx))]), 2),
                        "mean": round(float(np.mean(body_boundary_distance[ys, xs])), 2),
                    },
                    "distance_to_arm_px": {
                        "centroid": round(float(arm_distance[int(round(cy)), int(round(cx))]), 2),
                        "mean": round(float(np.mean(arm_distance[ys, xs])), 2),
                    },
                    "distance_to_warped_garment_hem_px": {
                        "centroid": round(float(hem_distance[int(round(cy)), int(round(cx))]), 2),
                        "mean": round(float(np.mean(hem_distance[ys, xs])), 2),
                    },
                }
            )

        centerline_before = source_mesh[:, cols // 2] + np.asarray([ax, ay], np.float32)
        centerline_after = target_mesh[:, cols // 2].copy()
        centerline_delta = np.linalg.norm(centerline_after - centerline_before, axis=1)
        centerline_curve = np.diff(centerline_after, n=2, axis=0)
        protected_total = int(np.count_nonzero(protected_grow))
        protected_unchanged = int(np.count_nonzero(np.all(result == person, axis=2) & (protected_grow > 0)))
        foreground_unchanged = int(np.count_nonzero(np.all(result == person, axis=2) & (foreground > 0)))

        fit_metrics = {
            "shoulder_alignment_error_px": float(
                np.mean(
                    [
                        np.linalg.norm(affine[:, :2] @ p + affine[:, 2] - q)
                        for p, q in ((garment_shoulder_left, shoulder_left), (garment_shoulder_right, shoulder_right))
                    ]
                )
            ),
            "torso_width_to_shoulder_width": torso_width_fit,
            "hem_centerline_error_px": float(abs(np.dot(target_mesh[-1, cols // 2] - target_centers[-1], shoulder_axis))),
            "neckline_center_offset_px": float(np.linalg.norm(fitted_neck - anatomical_neck)),
            "garment_body_overlap_ratio": overlap,
            "clothing_replacement_coverage": float(np.count_nonzero((wm > 0) & (replacement > 127)) / max(1, replacement_pixels)),
            "foreground_mask_person_coverage": float(np.count_nonzero((foreground > 0) & (body.segmentation > 0)) / max(1, foreground_pixels)),
            "human_parsing_available": parsing is not None,
            "upper_clothing_mask_area_px": upper_clothing_pixels,
            "protected_skin_mask_area_px": protected_pixels,
            "replacement_mask_area_px": replacement_pixels,
            "garment_mask_area_px": int(np.count_nonzero(wm)),
            "replacement_original_clothing_overlap_px": replacement_overlap_pixels,
            "replacement_original_clothing_overlap_ratio": replacement_overlap_ratio,
            "original_clothing_leakage_proxy_px": clothing_leakage_proxy,
            "protected_region_pixel_preservation_ratio": float(protected_unchanged / max(1, protected_total)),
            "foreground_arm_pixel_preservation_ratio": float(foreground_unchanged / max(1, foreground_pixels)),
            "uncovered_clothing_by_region_px": leakage_region_counts,
            "remaining_clothing_components_count": len(component_records),
            "remaining_clothing_components": component_records,
            "centerline_mean_displacement_px": float(np.mean(centerline_delta)),
            "centerline_max_displacement_px": float(np.max(centerline_delta)),
            "button_column_mean_second_difference_px": (
                float(np.mean(np.linalg.norm(centerline_curve, axis=1))) if len(centerline_curve) else 0.0
            ),
            **deformation_stats,
            **local_clothing_fit_stats,
            "coverage_metrics_are_accuracy": False,
            "metrics_are_geometry_proxies": True,
        }

        vis = person.copy()
        for lm in body.landmarks.values():
            cv2.circle(vis, lm.pixel, 5, (0, 255, 255), -1)

        geom = person.copy()
        cv2.polylines(
            geom,
            [
                np.round(
                    np.array(
                        [
                            shoulder_center,
                            hip_center,
                            hip_center + shoulder_axis * sw * 0.4,
                            shoulder_center + shoulder_axis * sw * 0.4,
                        ]
                    )
                ).astype(np.int32)
            ],
            True,
            (0, 255, 0),
            2,
        )
        for center in target_centers[::4]:
            cv2.circle(geom, tuple(np.round(center).astype(int)), 3, (0, 255, 0), -1)

        cont = g.image.copy()
        cv2.drawContours(cont, [g.contour], -1, (0, 0, 255), 2)

        anc = g.image.copy()
        for _, (u, v) in g.anchors.items():
            cv2.circle(anc, (int(u * gw), int(v * gh)), 4, (0, 0, 255), -1)

        target_vis = person.copy()
        source_mesh_vis = aligned_image.copy()
        for ri in range(0, rows, 2):
            cv2.polylines(source_mesh_vis, [np.round(source_mesh[ri]).astype(np.int32)], False, (0, 180, 255), 1)
        for ci in range(0, cols, 2):
            cv2.polylines(source_mesh_vis, [np.round(source_mesh[:, ci]).astype(np.int32)], False, (255, 100, 0), 1)
        for ri in range(0, rows, 2):
            pts = np.round(target_mesh[ri]).astype(np.int32)
            cv2.polylines(target_vis, [pts], False, (255, 180, 0), 1)
            cv2.circle(target_vis, tuple(pts[cols // 2]), 2, (0, 0, 255), -1)

        corr = person.copy()
        for ri in range(0, rows, 4):
            for ci in (0, cols // 4, cols // 2, 3 * cols // 4, cols - 1):
                point = tuple(np.round(target_mesh[ri, ci]).astype(int))
                cv2.circle(corr, point, 2, (255, 0, 255), -1)

        named_correspondences = {
            "neck_left": "left_shoulder",
            "neck_right": "right_shoulder",
            "shoulder_left": "left_shoulder",
            "shoulder_right": "right_shoulder",
            "armhole_left": "left_elbow",
            "armhole_right": "right_elbow",
            "side_left": "left_hip",
            "side_right": "right_hip",
            "hem_left": "left_hip",
            "hem_center": "nose",
            "hem_right": "right_hip",
        }
        correspondence_data = {}
        for anchor, landmark_name in named_correspondences.items():
            u, v = g.anchors[anchor]
            original_point = np.asarray([u * (g.mask.shape[1] - 1), v * (g.mask.shape[0] - 1), 1], np.float32)
            aligned_point = affine @ original_point - np.asarray([ax, ay], np.float32)
            rr = int(np.clip(round(float(aligned_point[1] / max(gh - 1, 1)) * (rows - 1)), 0, rows - 1))
            cc = int(np.clip(round(float(aligned_point[0] / max(gw - 1, 1)) * (cols - 1)), 0, cols - 1))
            target = tuple(np.round(target_mesh[rr, cc]).astype(int))
            landmark = body.landmarks[landmark_name].pixel
            cv2.line(corr, landmark, target, (0, 210, 255), 1, cv2.LINE_AA)
            cv2.circle(corr, target, 4, (0, 0, 255), -1)
            correspondence_data[anchor] = {
                "body_reference": landmark_name,
                "target_pixel": [int(x) for x in target],
                "reference_pixel": [int(x) for x in landmark],
                "anchor_confidence": float(g.confidence.get(anchor, 0.5)),
            }

        cv2.imwrite(str(debug_dir / "01_person_original.png"), person)
        cv2.imwrite(str(debug_dir / "02_person_landmarks.png"), vis)
        cv2.imwrite(str(debug_dir / "03_person_segmentation.png"), body.segmentation)
        cv2.imwrite(str(debug_dir / "04_body_geometry.png"), geom)
        cv2.imwrite(str(debug_dir / "05_garment_mask.png"), g.mask)
        cv2.imwrite(str(debug_dir / "06_garment_contour.png"), cont)
        cv2.imwrite(str(debug_dir / "07_garment_anchors.png"), anc)
        cv2.imwrite(str(debug_dir / "08_initial_alignment.png"), initial_preview)
        cv2.imwrite(str(debug_dir / "09_mesh_before.png"), source_mesh_vis)
        cv2.imwrite(str(debug_dir / "10_mesh_after.png"), target_vis)
        cv2.imwrite(str(debug_dir / "11_correspondence.png"), corr)
        cv2.imwrite(str(debug_dir / "12_warped_garment.png"), warped)
        cv2.imwrite(str(debug_dir / "13_occlusion_mask.png"), wm)
        cv2.imwrite(str(debug_dir / "14_clothing_replacement_mask.png"), replacement)
        cv2.imwrite(str(debug_dir / "15_foreground_body_mask.png"), foreground)
        cv2.imwrite(str(debug_dir / "16_removed_clothing_preview.png"), cleaned)
        cv2.imwrite(str(debug_dir / "17_final_result.png"), result)

        if parsing is not None:
            cv2.imwrite(str(debug_dir / "18_human_parsing.png"), _human_parsing_debug(person, parsing))
            cv2.imwrite(str(debug_dir / "19_protected_regions.png"), protected_grow)

        (debug_dir / "fit_metrics.json").write_text(json.dumps(fit_metrics, indent=2))
        (debug_dir / "correspondences.json").write_text(json.dumps(correspondence_data, indent=2))
    timings["total_pipeline_ms"]=(time.perf_counter()-started)*1000
    return result,{"timings":timings,"quality":quality,
      "person":{k:{"pixel":v.pixel,"normalized":v.normalized,"confidence":v.confidence} for k,v in body.landmarks.items()},
      "garment_anchors":g.anchors,"garment_anchor_confidence":g.confidence}
