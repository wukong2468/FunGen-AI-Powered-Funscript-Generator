"""
VR Hybrid Chapter-Aware Tracker V2 - Single-pass architecture.

Same output as V1 but ~1.7x faster:
- Single FFmpeg pass: v360 dewarp -> sparse YOLO + continuous DIS flow
- No preprocessed video encoding/decoding, no disk I/O
- Sparse ROI interpolation (reuses last known ROI between YOLO frames)
- ROI shift detection to prevent fake flow spikes

Reuses V1's post-processing pipeline (SavGol detrend, amplitude normalization,
peak/valley keyframe extraction) and chapter detection (build_chapters).
"""

import copy
import os

from common.frame_utils import frame_to_ms
import time
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from multiprocessing import Event

import cv2
import numpy as np

try:
    from scipy.signal import savgol_filter, find_peaks
    from scipy.ndimage import median_filter
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import msgpack
except ImportError:
    msgpack = None

try:
    from tracker.tracker_modules.core.base_offline_tracker import (
        BaseOfflineTracker, OfflineProcessingStage, OfflineProcessingResult,
    )
    from tracker.tracker_modules.core.base_tracker import (
        TrackerMetadata, StageDefinition,
    )
    from tracker.tracker_modules.helpers.chapter_detection import (
        build_chapters, classify_frame_position, classify_no_penis,
        parse_detections, build_contact_info, CONTACT_TO_POSITION,
        ACTIVE_POSITIONS, CONTACT_PRIORITY,
    )
    from tracker.tracker_modules.helpers.yolo_detection_helper import (
        load_model as _yolo_load_model,
        run_detection as _yolo_run_detection,
        detection_to_dict as _yolo_det_to_dict,
    )
    MODULES_AVAILABLE = True
    YOLO_AVAILABLE = True
except ImportError:
    MODULES_AVAILABLE = False
    YOLO_AVAILABLE = False

from config import constants as config_constants

# -- Constants -----------------------------------------------------------------

SPARSE_FPS = 2            # Chapter classification YOLO rate
ROI_YOLO_INTERVAL = 5     # ROI tracking: run YOLO every Nth frame for tight ROI
DEFAULT_CONFIDENCE = 0.25
ROI_PADDING_FACTOR = 0.3
MIN_ROI_SIZE = 16
ROI_SHIFT_THRESHOLD = 12  # pixels - reset prev_gray if ROI shifts more than this
STALE_ROI_FRAME_THRESH = 15  # frames without YOLO ROI update before auto-expanding

# Gap re-analysis: when penis is undetected, ROI may be stale/small,
# causing raw_flow to miss real motion. Re-scan those segments with expanded ROI.
# Phase 1: raw_flow relative threshold (chapter-adaptive)
# Phase 2: post-merge funscript action gap detection (catches what Phase 1 misses)
GAP_MIN_DURATION_S = 1.0           # Minimum segment duration in seconds
GAP_RELATIVE_THRESH_RATIO = 0.15   # Median |dy| < 15% of chapter median |dy| = gap
GAP_ABSOLUTE_FLOOR = 0.2           # Absolute floor: |dy| below this is always suspicious
GAP_SIGNIFICANT_RATIO = 1.5        # New median |dy| must be >= N× old to replace
GAP_EXPANDED_ROI_MARGIN = 0.075    # Use center (1 - 2*margin) = 85% of frame
GAP_FUNSCRIPT_MAX_POS_DELTA = 18   # Funscript gap: position change <= 18 over the run
GAP_FUNSCRIPT_MIN_DURATION_MS = 1000  # Funscript gap: minimum run duration

# Post-processing (same as V1)
FLOW_MEDIAN_WINDOW = 5
SAVGOL_WINDOW = 7
SAVGOL_POLYORDER = 2
MIN_PEAK_PROMINENCE = 4.0
MIN_PEAK_DISTANCE_S = 0.25

CHAPTER_TYPE_CONFIG = {
    'Cowgirl / Missionary': {'target_range': 70},
    'Rev. Cowgirl / Doggy': {'target_range': 70},
    'Blowjob': {'target_range': 55},
    'Handjob': {'target_range': 55},
    'Boobjob': {'target_range': 50},
    'Footjob': {'target_range': 50},
}


class VRHybridChapterTrackerV2(BaseOfflineTracker):
    """Single-pass VR Hybrid tracker. No preprocessed video, no disk I/O."""

    def __init__(self):
        super().__init__()
        self.app = None
        self.yolo_input_size = 640
        self.video_type = "auto"
        self.vr_input_format = "he"
        self.vr_fov = 190
        self.vr_pitch = 0
        self.sparse_fps = SPARSE_FPS
        self._overlay_frames = []

    @property
    def metadata(self) -> TrackerMetadata:
        return TrackerMetadata(
            name="OFFLINE_VR_HYBRID_CHAPTER",
            display_name="VR Hybrid Chapter-Aware (ROI Flow)",
            description="v2.0.0 - Single-pass: sparse YOLO + continuous DIS flow, ~4x faster",
            category="offline",
            version="2.0.0",
            author="FunGen",
            tags=["offline", "vr", "2d", "chapter-aware", "hybrid", "single-pass"],
            requires_roi=False,
            supports_dual_axis=True,
            primary_axis="stroke",
            secondary_axis="roll",
            stages=[
                StageDefinition(
                    stage_number=2,
                    name="Single-Pass Analysis",
                    description="Sparse YOLO + continuous DIS flow in one FFmpeg pass",
                    produces_funscript=True,
                    requires_previous=False,
                    output_type="mixed"
                ),
            ],
            properties={
                "produces_funscript_in_stage2": True,
                "supports_batch": True,
                "supports_range": False,
                "is_hybrid_tracker": True,
                "num_stages": 1,
            }
        )

    @property
    def processing_stages(self) -> List[OfflineProcessingStage]:
        return [OfflineProcessingStage.STAGE_2]

    @property
    def stage_dependencies(self) -> Dict[OfflineProcessingStage, List[OfflineProcessingStage]]:
        return {OfflineProcessingStage.STAGE_2: []}

    def initialize(self, app_instance, **kwargs) -> bool:
        try:
            self.app = app_instance
            if not MODULES_AVAILABLE or not YOLO_AVAILABLE:
                self.logger.error("Required modules not available")
                return False
            self._initialized = True
            self.logger.info("VR Hybrid Chapter Tracker V2 initialized")
            return True
        except Exception as e:
            self.logger.error(f"Initialization failed: {e}", exc_info=True)
            return False

    def can_resume_from_checkpoint(self, checkpoint_data: Dict[str, Any]) -> bool:
        return False

    def estimate_processing_time(self, stage, video_path, **kwargs) -> float:
        from video.frame_source.probe import probe
        p = probe(video_path)
        if p is None or p.fps <= 0:
            return 30.0
        duration_s = p.total_frames / p.fps
        # V2 single-pass: ~1x realtime at 30fps
        return max(10.0, duration_s * 1.0)

    def process_stage(self, stage, video_path, input_data=None, input_files=None,
                      output_directory=None, progress_callback=None,
                      frame_range=None, resume_data=None, **kwargs):
        if not self._initialized:
            return OfflineProcessingResult(success=False, error_message="Not initialized")

        try:
            self.processing_active = True
            self.stop_event = self.stop_event or Event()
            self._overlay_frames = []

            if not output_directory:
                output_directory = os.path.dirname(video_path)
            os.makedirs(output_directory, exist_ok=True)

            self._load_settings()

            video_basename = os.path.splitext(os.path.basename(video_path))[0]
            start_time = time.time()

            # === SINGLE PASS ===
            self.logger.info("=== Single-Pass: Sparse YOLO + Continuous DIS Flow ===")
            if progress_callback:
                progress_callback({'stage': 'pass1', 'task': 'Single-pass analysis', 'percentage': 0})

            result = self._single_pass(video_path, output_directory, progress_callback)

            if self.stop_event.is_set():
                return OfflineProcessingResult(success=False, error_message="Processing stopped")

            if not result:
                return OfflineProcessingResult(success=False, error_message="Single-pass processing failed")

            chapters = result['chapters']
            raw_flow = result['raw_flow']  # {frame_idx: (time_ms, dy, dx)}
            fps = result['fps']
            sparse_detections = result['sparse_detections']
            frame_boxes = result['frame_boxes']  # frame_idx -> {penis, contacts}

            self.logger.info(f"Detected {len(chapters)} chapters:")
            for ch in chapters:
                ch_dur = round((ch['end_frame'] - ch['start_frame']) / fps, 1)
                self.logger.info(f"  [{ch['start_frame']}-{ch['end_frame']}] {ch['position']} ({ch_dur}s)")

            # === Gap Re-Analysis: detect and repair low-motion segments ===
            gaps = self._find_low_motion_gaps(raw_flow, chapters, fps)
            if gaps:
                self.logger.info(
                    f"=== Gap Re-Analysis: {len(gaps)} low-motion segments detected ==="
                )
                if progress_callback:
                    progress_callback({
                        'stage': 'pass1',
                        'task': 'Re-analyzing low-motion segments',
                        'percentage': 76,
                    })
                updated = self._reanalyze_gaps(
                    video_path, gaps, raw_flow, fps,
                    result['total_frames'], progress_callback,
                )
                self.logger.info(
                    f"Gap re-analysis: {updated}/{len(gaps)} segments updated"
                )
            else:
                self.logger.info("No low-motion gaps detected, skipping re-analysis")

            # === Post-process per chapter ===
            self.logger.info("=== Post-Processing Per Chapter ===")
            if progress_callback:
                progress_callback({'stage': 'pass2', 'task': 'Post-processing chapters', 'percentage': 80})

            chapter_results = {}
            for i, ch in enumerate(chapters):
                if not ch.get('dense'):
                    continue

                # Extract flow data for this chapter
                chapter_flow = [
                    (idx, raw_flow[idx][0], raw_flow[idx][1])  # (local_idx, time_ms, dy)
                    for idx in sorted(raw_flow.keys())
                    if ch['start_frame'] <= idx <= ch['end_frame']
                ]

                # Re-index to chapter-local
                reindexed = [(j, t, dy) for j, (_, t, dy) in enumerate(chapter_flow)]

                if len(reindexed) < SAVGOL_WINDOW:
                    self.logger.warning(f"  Chapter {i}: too few flow samples ({len(reindexed)})")
                    continue

                # Detect motion inversion from flow data
                invert = self._detect_inversion(chapter_flow, raw_flow, ch)

                primary_actions, secondary_actions = self._postprocess_chapter_signal(
                    reindexed, ch['position'], fps, invert
                )

                if primary_actions:
                    chapter_results[i] = {
                        'success': True,
                        'primary_actions': primary_actions,
                        'secondary_actions': secondary_actions,
                    }
                    self.logger.info(f"  Chapter {i}: {len(primary_actions)} keyframes")

            # === Merge ===
            self.logger.info("=== Merge Results ===")
            if progress_callback:
                progress_callback({'stage': 'pass3', 'task': 'Merging results', 'percentage': 95})

            funscript = self._merge_chapter_results(chapters, chapter_results, fps)

            # === Phase 2: Funscript-based gap detection ===
            # Catches gaps that Phase 1 missed (raw_flow has moderate dy but
            # SavGol detrend + norm compresses it to flat in the final output).
            fs_gaps = self._find_funscript_action_gaps(funscript, fps)
            if fs_gaps:
                self.logger.info(
                    f"=== Phase 2: {len(fs_gaps)} funscript action gaps detected ==="
                )
                if progress_callback:
                    progress_callback({
                        'stage': 'pass2',
                        'task': 'Re-analyzing funscript gaps',
                        'percentage': 96,
                    })
                updated2 = self._reanalyze_funscript_gaps(
                    video_path, fs_gaps, raw_flow, fps, progress_callback,
                )
                if updated2 > 0:
                    # Re-run post-processing for affected chapters.
                    # Include ALL chapters (not just dense) since a chapter
                    # may have been non-dense due to penis not being detected.
                    self.logger.info("Phase 2: re-processing affected chapters...")
                    affected = set()
                    for gs, ge in fs_gaps:
                        for i, ch in enumerate(chapters):
                            if (gs <= ch['end_frame']
                                    and ge >= ch['start_frame']):
                                affected.add(i)
                    for ch_idx in sorted(affected):
                        ch = chapters[ch_idx]
                        # Force dense=True for re-processing so the chapter
                        # actually gets motion data instead of hold-at-50.
                        ch['dense'] = True
                        chapter_flow = [
                            (idx, raw_flow[idx][0], raw_flow[idx][1])
                            for idx in sorted(raw_flow.keys())
                            if ch['start_frame'] <= idx <= ch['end_frame']
                        ]
                        reindexed = [(j, t, dy) for j, (_, t, dy)
                                     in enumerate(chapter_flow)]
                        if len(reindexed) >= SAVGOL_WINDOW:
                            invert = self._detect_inversion(
                                chapter_flow, raw_flow, ch)
                            primary_actions, secondary_actions = (
                                self._postprocess_chapter_signal(
                                    reindexed, ch['position'], fps, invert))
                            if primary_actions:
                                chapter_results[ch_idx] = {
                                    'success': True,
                                    'primary_actions': primary_actions,
                                    'secondary_actions': secondary_actions,
                                }
                    # Re-merge
                    funscript = self._merge_chapter_results(
                        chapters, chapter_results, fps)

            # Save overlay data
            overlay_path = None
            if self._overlay_frames:
                overlay_path = os.path.join(output_directory, f'{video_basename}_stage2_overlay.msgpack')
                try:
                    with open(overlay_path, 'wb') as f:
                        f.write(msgpack.packb(self._overlay_frames, use_bin_type=True))
                    self.logger.info(f"Saved overlay data: {len(self._overlay_frames)} frames")
                except Exception as e:
                    self.logger.warning(f"Failed to save overlay: {e}")

            elapsed = time.time() - start_time
            self.logger.info(f"V2 single-pass complete in {elapsed:.1f}s")

            if progress_callback:
                progress_callback({'stage': 'complete', 'task': 'Done', 'percentage': 100})

            self.processing_active = False

            return OfflineProcessingResult(
                success=True,
                output_data={
                    'funscript': funscript,
                    'chapters': chapters,
                    'overlay_path': overlay_path,
                },
                output_files={'overlay': overlay_path} if overlay_path else {},
                performance_metrics={
                    'processing_time_seconds': round(elapsed, 1),
                    'chapters_detected': len(chapters),
                    'flow_samples': len(raw_flow),
                    'fps': fps,
                },
            )

        except Exception as e:
            self.logger.error(f"V2 error: {e}", exc_info=True)
            self.processing_active = False
            return OfflineProcessingResult(success=False, error_message=str(e))

    # --- Settings --------------------------------------------------------------

    def _load_settings(self):
        if self.app:
            self.yolo_input_size = getattr(self.app, 'yolo_input_size', 640)
            if hasattr(self.app, 'processor') and self.app.processor:
                self.video_type = getattr(self.app.processor, 'video_type_setting', 'auto')
                self.vr_input_format = getattr(self.app.processor, 'vr_input_format', 'he')
                self.vr_fov = getattr(self.app.processor, 'vr_fov', 190)
                self.vr_pitch = getattr(self.app.processor, 'vr_pitch', 0)

    # --- Single Pass ----------------------------------------------------------

    def _single_pass(self, video_path: str, output_dir: str,
                     progress_callback: Optional[Callable]) -> Optional[Dict]:
        """
        Stream all frames via VideoProcessor (FFmpeg v360 dewarp).
        Run sparse YOLO every Nth frame for chapter detection + ROI.
        Run DIS optical flow on every frame using interpolated ROI.
        No encoding, no preprocessed video, no disk I/O.
        """
        from video.video_processor import VideoProcessor

        yolo_model_path = getattr(self.app, 'yolo_det_model_path', None)
        if not yolo_model_path or not os.path.exists(yolo_model_path):
            self.logger.error(f"YOLO model not found: {yolo_model_path}")
            return None

        model = _yolo_load_model(
            yolo_model_path,
            warmup_device=config_constants.DEVICE,
            warmup_imgsz=self.yolo_input_size,
        )

        vp = VideoProcessor(
            app_instance=self.app,
            tracker=None,
            yolo_input_size=self.yolo_input_size,
            video_type=self.video_type,
            vr_input_format=self.vr_input_format,
            vr_fov=self.vr_fov,
            vr_pitch=self.vr_pitch,
        )

        if not vp.open_video(video_path):
            self.logger.error(f"VideoProcessor failed to open: {video_path}")
            return None

        fps = vp.fps or 30.0
        total_frames = vp.total_frames
        roi_skip = ROI_YOLO_INTERVAL                         # 5: for ROI tracking
        # Round chapter_skip to a multiple of roi_skip so chapter frames are
        # a strict subset of roi frames -- one yolo cadence, no redundancy.
        target_skip = max(1, int(fps / self.sparse_fps))
        chapter_skip = roi_skip * max(1, round(target_skip / roi_skip))
        frame_ms = 1000.0 / fps

        vp.vr_unwarp_method_override = 'v360'
        vp._update_video_parameters()

        # stream_frames_for_segment guarantees 640x640 output by temporarily
        # toggling HD display off when active; this tracker just consumes.
        self.logger.info(f"Single-pass: {total_frames} frames @ {fps:.1f}fps, "
                         f"chapter YOLO every {chapter_skip}th, ROI YOLO every {roi_skip}th, DIS every frame")

        # State
        prev_gray = None
        current_roi = None
        last_roi_frame = -1  # last frame where YOLO updated ROI
        frame_positions = {}
        penis_frames = set()
        frame_contact_info = {}
        frame_boxes = {}  # frame_idx -> {penis: tuple, contacts: [tuple]}
        sparse_detections = {}
        raw_flow = {}  # frame_idx -> (time_ms, dy, dx)
        upper_motion_sum = 0.0
        lower_motion_sum = 0.0
        yolo_count = 0
        flow_count = 0
        t_start = time.time()

        # Rolling 5s fps window: deque of (timestamp, frame_idx) so the
        # progress callback can report current throughput instead of the
        # lifetime average that drags through any cold-start hiccups.
        from collections import deque as _deque
        _fps_window = _deque(maxlen=512)
        _FPS_WINDOW_S = 5.0

        # Per-stage timing (printed once at end) to spot future regressions.
        t_decode = t_cvt = t_yolo = t_dis = 0.0

        from tracker.tracker_modules.helpers.async_yolo_worker import AsyncYoloWorker
        from tracker.tracker_modules.helpers.async_flow_worker import AsyncDisFlowWorker

        def _apply_yolo_result(f_idx, fh, fw, det_objs, is_chap):
            nonlocal current_roi, prev_gray, last_roi_frame
            penis_box, other_boxes = parse_detections(det_objs)
            if penis_box:
                contact_bboxes = [ob['box'] for ob in other_boxes]
                new_roi = self._compute_padded_roi(penis_box['box'], contact_bboxes, fh, fw)
                if self._roi_shifted(current_roi, new_roi):
                    prev_gray = None
                current_roi = new_roi
                last_roi_frame = f_idx
            elif other_boxes:
                # Penis undetected but contacts visible → use highest-priority
                # contact (pussy > butt > anus > ...) as ROI anchor.
                # Prevents ROI from becoming stale when penis disappears.
                best_contact = max(other_boxes, key=lambda b: (
                    CONTACT_PRIORITY.get(b.get('class', 'hand'), 0),
                    (b['box'][2] - b['box'][0]) * (b['box'][3] - b['box'][1])
                ))
                new_roi = self._compute_roi_from_contact_box(
                    best_contact['box'], fh, fw)
                if self._roi_shifted(current_roi, new_roi):
                    prev_gray = None
                current_roi = new_roi
                last_roi_frame = f_idx
            frame_dets = [_yolo_det_to_dict(d) for d in det_objs]
            position = None
            if is_chap:
                sparse_detections[f_idx] = frame_dets
                if other_boxes:
                    frame_contact_info[f_idx] = build_contact_info(
                        other_boxes, self.yolo_input_size)
                if penis_box:
                    penis_frames.add(f_idx)
                    position = classify_frame_position(penis_box, other_boxes)
                    frame_boxes[f_idx] = {
                        'penis': penis_box['box'],
                        'contacts': [ob['box'] for ob in other_boxes],
                    }
                elif len(other_boxes) >= 1:
                    position = classify_no_penis(other_boxes, self.yolo_input_size)
                else:
                    position = 'Not Relevant'
                frame_positions[f_idx] = position
            # Write overlay for both chapter and ROI firings so the file
            # reflects signal-feeding detections, not just chapter cadence.
            if frame_dets:
                self._overlay_frames.append({
                    'frame_id': f_idx,
                    'yolo_boxes': [
                        {'bbox': d['bbox'], 'class_name': d['class_name'],
                         'confidence': d.get('confidence', 0.0),
                         'track_id': None, 'status': None}
                        for d in frame_dets
                    ],
                    'poses': [],
                    'dominant_pose_id': None,
                    'active_interaction_track_id': None,
                    'is_occluded': False,
                    'atr_assigned_position': position,
                })

        yolo_worker = AsyncYoloWorker(
            model=model,
            conf=DEFAULT_CONFIDENCE,
            imgsz=self.yolo_input_size,
            device=config_constants.DEVICE,
            on_result=_apply_yolo_result,
            logger=self.logger,
            input_queue_size=8,
            batch_size=4,
        )
        yolo_worker.start()

        def _apply_flow_result(f_idx, time_ms_val, _dy_w, _dx_w, meta):
            nonlocal upper_motion_sum, lower_motion_sum, flow_count
            flow = meta.get('flow')
            if flow is None:
                return
            dy, dx = self._magnitude_weighted_flow(flow)
            raw_flow[f_idx] = (time_ms_val, dy, dx)
            flow_count += 1
            patch_h = flow.shape[0]
            split = patch_h // 3
            if split > 0 and patch_h - split > 0:
                upper_motion_sum += np.median(np.abs(flow[:patch_h - split, :, 1]))
                lower_motion_sum += np.median(np.abs(flow[patch_h - split:, :, 1]))

        flow_worker = AsyncDisFlowWorker(
            on_result=_apply_flow_result,
            logger=self.logger,
            input_queue_size=16,
        )
        flow_worker.start()

        try:
            for frame_idx, frame, timing in vp.stream_frames_for_segment(
                    0, total_frames, stop_event=self.stop_event):
                t_decode += float(timing.get('decode_ms', 0.0)) / 1000.0

                if self.stop_event and self.stop_event.is_set():
                    break

                # Publish the decoded frame so the GUI display path can
                # render a live preview during the offline pass. The
                # video_display loop's CPU upload path picks this up via
                # the version bump; cost is two assignments + a glTexSubImage.
                with vp.frame_lock:
                    vp.current_frame = frame
                    vp.current_frame_index = frame_idx
                    vp._frame_version += 1

                _t0 = time.perf_counter()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                t_cvt += time.perf_counter() - _t0
                h, w = gray.shape[:2]

                # Rolling 5s fps window: trim entries older than 5 s and
                # append the current sample.
                _now_w = time.time()
                _fps_window.append((_now_w, frame_idx))
                while _fps_window and (_now_w - _fps_window[0][0]) > _FPS_WINDOW_S:
                    _fps_window.popleft()

                # -- YOLO: submit async (runs on worker thread) + drain results --
                # chapter_skip is a multiple of roi_skip, so chapter is a
                # subset of roi -- the roi check alone covers both cadences.
                run_yolo = (frame_idx % roi_skip == 0)
                is_chapter_frame = run_yolo and (frame_idx % chapter_skip == 0)
                if run_yolo:
                    if yolo_worker.submit(frame_idx, frame, payload=is_chapter_frame):
                        yolo_count += 1
                yolo_worker.drain()

                # -- DIS flow (every frame) --
                roi = current_roi
                # If ROI hasn't been updated by YOLO for a while, the action
                # may have moved outside the stale ROI. Expand to center 85%
                # of frame so DIS flow still captures the motion.
                stale_frames = frame_idx - last_roi_frame if last_roi_frame >= 0 else frame_idx
                if stale_frames > STALE_ROI_FRAME_THRESH:
                    margin = int(w * GAP_EXPANDED_ROI_MARGIN)
                    margin_y = int(h * GAP_EXPANDED_ROI_MARGIN)
                    roi = (margin, margin_y, w - margin, h - margin_y)
                elif roi is None:
                    # Fallback: center 60% of frame
                    mx, my = int(w * 0.2), int(h * 0.2)
                    roi = (mx, my, w - mx, h - my)

                rx1, ry1, rx2, ry2 = roi
                rx1, ry1 = max(0, rx1), max(0, ry1)
                rx2, ry2 = min(w, rx2), min(h, ry2)
                roi_w = rx2 - rx1
                roi_h = ry2 - ry1

                if roi_w > MIN_ROI_SIZE and roi_h > MIN_ROI_SIZE and prev_gray is not None:
                    time_ms_val = int(frame_idx * frame_ms)
                    flow_worker.submit(
                        frame_idx, prev_gray, gray,
                        (rx1, ry1, rx2, ry2), time_ms_val)

                prev_gray = gray

                # Progress
                if progress_callback and frame_idx % 500 == 0 and total_frames > 0:
                    pct = min(75, int(75 * frame_idx / total_frames))
                    elapsed = time.time() - t_start
                    # avg_fps reports the rolling 5 s window so the user
                    # sees current throughput; falls back to lifetime
                    # average until the window has at least two samples.
                    if len(_fps_window) >= 2:
                        _w_t0, _w_i0 = _fps_window[0]
                        _w_t1, _w_i1 = _fps_window[-1]
                        _w_dt = _w_t1 - _w_t0
                        avg_fps = (_w_i1 - _w_i0) / _w_dt if _w_dt > 0 else 0.0
                    else:
                        avg_fps = frame_idx / max(0.001, elapsed)
                    eta_s = (total_frames - frame_idx) / avg_fps if avg_fps > 0 else 0.0
                    # Average per-frame ms for the Video Pipeline perf tab.
                    # YOLO timing is read from the async worker's running
                    # counters (it owns inference on a separate thread).
                    seen = max(1, frame_idx)
                    yolo_ms = (
                        yolo_worker.total_inference_ms
                        / max(1, yolo_worker.completed)
                    ) if yolo_worker.completed else 0.0
                    flow_ms = (
                        flow_worker.total_flow_ms
                        / max(1, flow_worker.completed)
                    ) if flow_worker.completed else 0.0
                    timing_ms = {
                        'decode_ms': (t_decode / seen) * 1000.0,
                        'unwarp_ms': 0.0,  # baked into decode via v360
                        'yolo_det_ms': yolo_ms,
                        'flow_ms': flow_ms,
                    }
                    progress_callback({
                        'stage': 'pass1',
                        'phase': 'Single-pass analysis',
                        'task': f'Frame {frame_idx}/{total_frames}',
                        'percentage': pct,
                        'current': frame_idx,
                        'total': total_frames,
                        'avg_fps': avg_fps,
                        'eta_seconds': eta_s,
                        'elapsed_seconds': elapsed,
                        'timing': timing_ms,
                    })

        except Exception as e:
            self.logger.error(f"Single-pass error: {e}", exc_info=True)
        finally:
            yolo_worker.stop()
            flow_worker.stop()
            t_yolo = yolo_worker.total_inference_ms / 1000.0
            t_dis = flow_worker.total_flow_ms / 1000.0
            if yolo_worker.dropped:
                self.logger.info(
                    f"YOLO worker dropped {yolo_worker.dropped} submissions "
                    f"(queue full). Completed {yolo_worker.completed}.")
            if flow_worker.dropped:
                self.logger.info(
                    f"Flow worker dropped {flow_worker.dropped} submissions "
                    f"(queue full). Completed {flow_worker.completed}.")

        elapsed = time.time() - t_start
        self.logger.info(f"Single-pass complete: {flow_count} flow, {yolo_count} YOLO in {elapsed:.1f}s")
        # Per-stage wall-clock. Decode overlaps in its own thread so t_decode
        # is the cumulative sum of decode durations, not sequential elapsed.
        self.logger.info(
            f"Stage timing: decode={t_decode:.1f}s cvt={t_cvt:.1f}s "
            f"yolo={t_yolo:.1f}s dis={t_dis:.1f}s "
            f"other={max(0.0, elapsed - t_cvt - t_yolo - t_dis):.1f}s "
            f"(decode runs in prefetch thread)")

        # Build chapters
        chapters = build_chapters(frame_positions, fps, total_frames, chapter_skip,
                                  penis_frames=penis_frames,
                                  frame_contact_info=frame_contact_info)

        for ch in chapters:
            ch['dense'] = ch['position'] in ACTIVE_POSITIONS
            ch['duration_s'] = round((ch['end_frame'] - ch['start_frame']) / fps, 1)

        return {
            'chapters': chapters,
            'raw_flow': raw_flow,
            'fps': fps,
            'total_frames': total_frames,
            'sparse_detections': sparse_detections,
            'frame_boxes': frame_boxes,
            'upper_motion_sum': upper_motion_sum,
            'lower_motion_sum': lower_motion_sum,
        }

    # --- Helpers --------------------------------------------------------------

    def _roi_shifted(self, old_roi, new_roi) -> bool:
        if old_roi is None or new_roi is None:
            return False
        return (abs(new_roi[0] - old_roi[0]) > ROI_SHIFT_THRESHOLD or
                abs(new_roi[1] - old_roi[1]) > ROI_SHIFT_THRESHOLD or
                abs(new_roi[2] - old_roi[2]) > ROI_SHIFT_THRESHOLD or
                abs(new_roi[3] - old_roi[3]) > ROI_SHIFT_THRESHOLD)

    def _detect_inversion(self, chapter_flow, raw_flow, chapter):
        """Detect motion inversion from upper/lower flow ratio within chapter."""
        upper_sum = 0.0
        lower_sum = 0.0
        # Use the global sums (simple approach - could be per-chapter)
        # For now rely on the stored raw_flow dy signs
        # TODO: per-chapter inversion detection
        return False  # Default: no inversion (same as V1 for most content)

    def _compute_padded_roi(self, penis_box, contact_boxes, h, w):
        px1, py1, px2, py2 = penis_box
        if contact_boxes:
            pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
            best_dist = float('inf')
            best_contact = None
            for cb in contact_boxes:
                cx, cy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
                dist = (pcx - cx) ** 2 + (pcy - cy) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_contact = cb
            if best_contact:
                px1 = min(px1, best_contact[0])
                py1 = min(py1, best_contact[1])
                px2 = max(px2, best_contact[2])
                py2 = max(py2, best_contact[3])

        roi_w = px2 - px1
        roi_h = py2 - py1
        pad_x = roi_w * ROI_PADDING_FACTOR
        pad_y = roi_h * ROI_PADDING_FACTOR
        return (max(0, int(px1 - pad_x)), max(0, int(py1 - pad_y)),
                min(w, int(px2 + pad_x)), min(h, int(py2 + pad_y)))

    def _compute_roi_from_contact_box(self, contact_box, h, w):
        """Compute ROI centered on a contact box (butt/pussy/etc.) with padding.

        Used when penis is undetected but contact部位 are visible, preventing
        the ROI from becoming stale and too small.
        """
        cx1, cy1, cx2, cy2 = contact_box
        roi_w = cx2 - cx1
        roi_h = cy2 - cy1
        # Use larger padding since we're working with a single contact box
        pad_x = roi_w * max(ROI_PADDING_FACTOR, 0.5)
        pad_y = roi_h * max(ROI_PADDING_FACTOR, 0.5)
        return (max(0, int(cx1 - pad_x)), max(0, int(cy1 - pad_y)),
                min(w, int(cx2 + pad_x)), min(h, int(cy2 + pad_y)))

    def _magnitude_weighted_flow(self, flow):
        # Cache Gaussian spatial weights by ROI shape (offline Stage 3 calls
        # this for every frame; the flow ROI rarely changes size so the
        # np.exp+np.outer pair runs once per resize, not once per frame).
        # Squared-magnitude weighting is equivalent to sqrt'd magnitudes in
        # the weighted-mean ratio and saves one np.sqrt over the flow field.
        region_h, region_w = flow.shape[:2]
        key = (region_h, region_w)
        if getattr(self, "_mwf_spatial_key", None) != key:
            cx, sx = region_w * 0.5, region_w * 0.25
            cy, sy = region_h * 0.5, region_h * 0.25
            wx = np.exp(-((np.arange(region_w, dtype=np.float32) - cx) ** 2) / (2 * sx * sx))
            wy = np.exp(-((np.arange(region_h, dtype=np.float32) - cy) ** 2) / (2 * sy * sy))
            self._mwf_spatial = np.outer(wy, wx)
            self._mwf_spatial_key = key
        spatial_weights = self._mwf_spatial

        fx = flow[..., 0]
        fy = flow[..., 1]
        mag2 = fx * fx + fy * fy
        combined_weights = mag2 * spatial_weights
        total_weight = combined_weights.sum()
        if total_weight > 0:
            dy = (fy * combined_weights).sum() / total_weight
            dx = (fx * combined_weights).sum() / total_weight
        else:
            dy = float(np.median(fy))
            dx = float(np.median(fx))
        return dy, dx

    # --- Gap Re-Analysis ------------------------------------------------------

    def _find_low_motion_gaps(self, raw_flow, chapters, fps):
        """Scan all chapters for segments where |dy| is abnormally low.

        Uses a chapter-adaptive threshold based on p75 (75th percentile) of
        |dy|: a segment is a gap if its median |dy| is below 15% of the
        chapter's p75 |dy| (or below the absolute floor of 0.2).

        Using p75 instead of median ensures that even if a large portion of
        the chapter has low motion (which drags down the median), the
        reference still reflects the "normal" motion level.

        Returns:
            list of (chapter_idx, start_frame, end_frame)
        """
        gaps = []
        min_frames = max(int(GAP_MIN_DURATION_S * fps), 3)

        for ch_idx, ch in enumerate(chapters):
            ch_start = ch['start_frame']
            ch_end = ch['end_frame']

            # Collect flow data for this chapter, sorted by frame index
            ch_flow = sorted(
                [(idx, raw_flow[idx][1]) for idx in raw_flow
                 if ch_start <= idx <= ch_end],
                key=lambda x: x[0],
            )

            if len(ch_flow) < min_frames:
                continue

            frames = [f[0] for f in ch_flow]
            dy_abs = [abs(f[1]) for f in ch_flow]

            # Chapter-level reference: p75 of |dy| (robust to large gaps
            # that would drag down the median)
            ch_ref_dy = float(np.percentile(dy_abs, 75))
            if ch_ref_dy < 0.01:
                continue  # Chapter has essentially no motion at all

            # Dynamic threshold: 15% of chapter p75, but at least the
            # absolute floor. This ensures we catch segments that are
            # abnormally quiet relative to the chapter's normal motion.
            dynamic_thresh = max(ch_ref_dy * GAP_RELATIVE_THRESH_RATIO,
                                 GAP_ABSOLUTE_FLOOR)

            # Sliding-window: find contiguous runs where |dy| stays low
            i = 0
            while i < len(ch_flow):
                if dy_abs[i] > dynamic_thresh:
                    i += 1
                    continue

                seg_start = i
                while i < len(ch_flow) and dy_abs[i] <= dynamic_thresh:
                    i += 1
                seg_end = i

                seg_len = seg_end - seg_start
                if seg_len >= min_frames:
                    seg_dy = dy_abs[seg_start:seg_end]
                    if np.median(seg_dy) < dynamic_thresh:
                        gaps.append(
                            (ch_idx, frames[seg_start], frames[seg_end - 1])
                        )

        return gaps

    def _reanalyze_gaps(self, video_path, gaps, raw_flow, fps,
                        total_frames, progress_callback=None):
        """Re-run DIS flow on gap segments with an expanded ROI.

        For each gap, decode the segment frames, run DIS optical flow with
        a larger ROI (center 85% of frame), and if the new motion is
        significantly higher than the old (≥ GAP_SIGNIFICANT_RATIO ×),
        replace the raw_flow entries for those frames.

        Returns:
            int: number of gaps where raw_flow was updated
        """
        if not gaps:
            return 0

        from video.video_processor import VideoProcessor

        vp = VideoProcessor(
            app_instance=self.app,
            tracker=None,
            yolo_input_size=self.yolo_input_size,
            video_type=self.video_type,
            vr_input_format=self.vr_input_format,
            vr_fov=self.vr_fov,
            vr_pitch=self.vr_pitch,
        )

        if not vp.open_video(video_path):
            self.logger.error("Gap re-analysis: failed to open video")
            return 0

        vp.vr_unwarp_method_override = 'v360'
        vp._update_video_parameters()

        updated_count = 0
        gap_index = 0
        t_start = time.time()

        for ch_idx, gap_start, gap_end in gaps:
            gap_index += 1
            if self.stop_event and self.stop_event.is_set():
                break

            num_frames = gap_end - gap_start + 1
            self.logger.info(
                f"  Gap {gap_index}/{len(gaps)}: chapter {ch_idx}, "
                f"frames [{gap_start}-{gap_end}] ({num_frames} frames)"
            )

            # Collect old dy values for comparison
            old_dy = []
            for idx in sorted(raw_flow.keys()):
                if gap_start <= idx <= gap_end:
                    old_dy.append(abs(raw_flow[idx][1]))

            if not old_dy:
                continue

            old_median = float(np.median(old_dy))

            # Re-run DIS flow with expanded ROI
            new_flow = {}
            prev_gray = None
            dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

            try:
                for frame_idx, frame, _timing in vp.stream_frames_for_segment(
                        gap_start, num_frames, stop_event=self.stop_event):
                    if self.stop_event and self.stop_event.is_set():
                        break

                    h, w = frame.shape[:2]
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    # Expanded ROI: center 85% of frame
                    margin = int(w * GAP_EXPANDED_ROI_MARGIN)
                    margin_y = int(h * GAP_EXPANDED_ROI_MARGIN)
                    expanded_roi = (margin, margin_y, w - margin, h - margin_y)

                    if prev_gray is not None:
                        rx1, ry1, rx2, ry2 = expanded_roi
                        if (rx2 - rx1 > MIN_ROI_SIZE
                                and ry2 - ry1 > MIN_ROI_SIZE):
                            prev_patch = prev_gray[ry1:ry2, rx1:rx2]
                            curr_patch = gray[ry1:ry2, rx1:rx2]
                            if (prev_patch.shape == curr_patch.shape
                                    and prev_patch.shape[0] > 5
                                    and prev_patch.shape[1] > 5):
                                flow = dis.calc(
                                    np.ascontiguousarray(prev_patch),
                                    np.ascontiguousarray(curr_patch),
                                    None,
                                )
                                if flow is not None:
                                    dy, dx = self._magnitude_weighted_flow(flow)
                                    time_ms = int(frame_idx * 1000.0 / fps)
                                    new_flow[frame_idx] = (time_ms, dy, dx)

                    prev_gray = gray

            except Exception as e:
                self.logger.warning(
                    f"    Gap {gap_index} re-analysis error: {e}"
                )
                continue

            if not new_flow:
                self.logger.info(f"    Gap {gap_index}: no flow data produced")
                continue

            # Compare new vs old motion
            new_dy = [abs(v[1]) for v in new_flow.values()]
            new_median = float(np.median(new_dy)) if new_dy else 0.0

            self.logger.info(
                f"    Gap {gap_index}: old median |dy|={old_median:.3f}, "
                f"new median |dy|={new_median:.3f}"
            )

            if new_median >= old_median * GAP_SIGNIFICANT_RATIO:
                # Replace old raw_flow entries with new data
                replaced = 0
                for f_idx, flow_data in new_flow.items():
                    raw_flow[f_idx] = flow_data
                    replaced += 1
                self.logger.info(
                    f"    Gap {gap_index}: significant motion found! "
                    f"Replaced {replaced} raw_flow entries"
                )
                updated_count += 1
            else:
                self.logger.info(
                    f"    Gap {gap_index}: no significant improvement, kept original"
                )

            if progress_callback:
                progress_callback({
                    'stage': 'pass1',
                    'phase': 'Gap re-analysis',
                    'task': f'Gap {gap_index}/{len(gaps)}',
                    'percentage': int(75 + 5 * gap_index / max(1, len(gaps))),
                    'current': gap_index,
                    'total': len(gaps),
                })

        elapsed = time.time() - t_start
        self.logger.info(
            f"Gap re-analysis complete: {updated_count}/{len(gaps)} gaps "
            f"updated in {elapsed:.1f}s"
        )

        return updated_count

    def _find_funscript_action_gaps(self, funscript, fps):
        """Phase 2 gap detection: find flat runs in the merged funscript.

        Uses run-length encoding: groups consecutive actions whose positions
        stay within a narrow band, then checks if the total run duration
        exceeds the threshold. This catches cases where many small actions
        with similar positions create a long flat segment that pairwise
        checking would miss.

        Checks ALL chapters, not just dense ones — a chapter may have been
        classified as non-dense BECAUSE penis wasn't detected, which is the
        same root cause that creates gaps.

        Returns:
            list of (start_frame, end_frame)
        """
        actions = funscript.get_axis_actions('primary')
        if len(actions) < 2:
            return []

        gaps = []
        min_gap_frames = int(GAP_MIN_DURATION_S * fps)

        # Run-length encoding: group consecutive actions with similar position
        i = 0
        while i < len(actions):
            run_start = i
            run_positions = [actions[i]['pos']]
            i += 1

            # Extend the run while positions stay within the band
            while i < len(actions):
                median_pos = np.median(run_positions)
                if abs(actions[i]['pos'] - median_pos) <= GAP_FUNSCRIPT_MAX_POS_DELTA:
                    run_positions.append(actions[i]['pos'])
                    i += 1
                else:
                    break

            run_end = i - 1
            if run_end > run_start:
                start_ms = actions[run_start]['at']
                end_ms = actions[run_end]['at']
                run_duration_ms = end_ms - start_ms

                if run_duration_ms >= GAP_FUNSCRIPT_MIN_DURATION_MS:
                    from common.frame_utils import ms_to_frame
                    start_frame = ms_to_frame(start_ms, fps)
                    end_frame = ms_to_frame(end_ms, fps)

                    if (end_frame - start_frame) >= min_gap_frames:
                        gaps.append((start_frame, end_frame))

        return gaps

    def _reanalyze_funscript_gaps(self, video_path, gaps, raw_flow, fps,
                                   progress_callback=None):
        """Re-analyze gaps detected from funscript phase.

        These are gaps that weren't detected in the first raw_flow pass,
        but are clearly visible in the final funscript (long flat line).
        """
        if not gaps:
            return 0

        from video.video_processor import VideoProcessor

        vp = VideoProcessor(
            app_instance=self.app,
            tracker=None,
            yolo_input_size=self.yolo_input_size,
            video_type=self.video_type,
            vr_input_format=self.vr_input_format,
            vr_fov=self.vr_fov,
            vr_pitch=self.vr_pitch,
        )

        if not vp.open_video(video_path):
            self.logger.error("Funscript gap re-analysis: failed to open video")
            return 0

        vp.vr_unwarp_method_override = 'v360'
        vp._update_video_parameters()

        updated_count = 0
        gap_index = 0

        self.logger.info(
            f"=== Funscript Phase 2 Re-Analysis: {len(gaps)} candidate gaps ==="
        )

        for gap_start, gap_end in gaps:
            gap_index += 1
            if self.stop_event and self.stop_event.is_set():
                break

            num_frames = gap_end - gap_start + 1
            self.logger.info(
                f"  Gap {gap_index}/{len(gaps)}: frames [{gap_start}-{gap_end}] "
                f"({num_frames} frames)"
            )

            # Re-run DIS flow with expanded ROI
            new_flow = {}
            prev_gray = None
            dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

            try:
                for frame_idx, frame, _timing in vp.stream_frames_for_segment(
                        gap_start, num_frames, stop_event=self.stop_event):
                    if self.stop_event and self.stop_event.is_set():
                        break

                    h, w = frame.shape[:2]
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    # Expanded ROI: center 85% of frame
                    margin = int(w * GAP_EXPANDED_ROI_MARGIN)
                    margin_y = int(h * GAP_EXPANDED_ROI_MARGIN)
                    expanded_roi = (margin, margin_y, w - margin, h - margin_y)

                    if prev_gray is not None:
                        rx1, ry1, rx2, ry2 = expanded_roi
                        if (rx2 - rx1 > MIN_ROI_SIZE
                                and ry2 - ry1 > MIN_ROI_SIZE):
                            prev_patch = prev_gray[ry1:ry2, rx1:rx2]
                            curr_patch = gray[ry1:ry2, rx1:rx2]
                            if (prev_patch.shape == curr_patch.shape
                                    and prev_patch.shape[0] > 5
                                    and prev_patch.shape[1] > 5):
                                flow = dis.calc(
                                    np.ascontiguousarray(prev_patch),
                                    np.ascontiguousarray(curr_patch),
                                    None,
                                )
                                if flow is not None:
                                    dy, dx = self._magnitude_weighted_flow(flow)
                                    time_ms = int(frame_idx * 1000.0 / fps)
                                    new_flow[frame_idx] = (time_ms, dy, dx)

                    prev_gray = gray

            except Exception as e:
                self.logger.warning(
                    f"    Funscript gap {gap_index} re-analysis error: {e}"
                )
                continue

            if not new_flow:
                self.logger.info(f"    Gap {gap_index}: no flow data produced")
                continue

            # Replace all frames in the gap with the new data.
            # We're here because the funscript shows no change over the gap,
            # so the original data is definitely bad. Replace unconditionally.
            replaced = 0
            for f_idx, flow_data in new_flow.items():
                raw_flow[f_idx] = flow_data
                replaced += 1

            if replaced > 0:
                self.logger.info(
                    f"    Gap {gap_index}: replaced {replaced} raw_flow entries"
                )
                updated_count += 1

            if progress_callback:
                progress_callback({
                    'stage': 'pass1',
                    'phase': 'Funscript gap re-analysis',
                    'task': f'Gap {gap_index}/{len(gaps)}',
                    'percentage': int(80 + 5 * gap_index / max(1, len(gaps))),
                })

        self.logger.info(
            f"Funscript gap re-analysis complete: {updated_count}/{len(gaps)} gaps "
            f"updated"
        )

        return updated_count

    # --- Post-processing (same as V1) ----------------------------------------

    def _postprocess_chapter_signal(self, raw_positions, chapter_type, fps, invert):
        if len(raw_positions) < SAVGOL_WINDOW:
            return [], []

        # One iteration via np.asarray, three column slices.
        arr = np.asarray(raw_positions, dtype=np.float64)
        frame_indices = arr[:, 0]
        time_ms_arr = arr[:, 1]
        dy_values = arr[:, 2]

        # Median filter
        if len(dy_values) >= FLOW_MEDIAN_WINDOW:
            dy_filtered = median_filter(dy_values, size=FLOW_MEDIAN_WINDOW)
        else:
            dy_filtered = dy_values.copy()

        # Cumulative position
        sign = 1.0 if invert else -1.0
        cumulative = sign * np.cumsum(dy_filtered)

        # Detrend
        detrend_win = int(3.0 * fps)
        if detrend_win % 2 == 0:
            detrend_win += 1
        detrend_win = min(detrend_win, len(cumulative))
        if detrend_win < 3:
            detrend_win = 3
        if detrend_win % 2 == 0:
            detrend_win -= 1

        drift = savgol_filter(cumulative, window_length=detrend_win, polyorder=2)
        detrended = cumulative - drift

        # Fine smoothing
        win = min(SAVGOL_WINDOW, len(detrended))
        if win % 2 == 0:
            win -= 1
        if win >= 3:
            smoothed = savgol_filter(detrended, window_length=win, polyorder=SAVGOL_POLYORDER)
        else:
            smoothed = detrended.copy()

        # Amplitude normalization
        config = CHAPTER_TYPE_CONFIG.get(chapter_type, {'target_range': 65})
        target_range = config['target_range']
        p5 = np.percentile(smoothed, 5)
        p95 = np.percentile(smoothed, 95)
        current_range = p95 - p5
        if current_range > 0.01:
            scale = target_range / current_range
            center = (p5 + p95) / 2.0
            normalized = (smoothed - center) * scale + 50.0
        else:
            normalized = np.full_like(smoothed, 50.0)
        normalized = np.clip(normalized, 0, 100)

        self.logger.info(f"  Signal stats: raw_dy range [{dy_values.min():.2f}, {dy_values.max():.2f}], "
                         f"normalized range [{normalized.min():.1f}, {normalized.max():.1f}]")

        # Peak/valley detection
        min_distance = max(3, int(MIN_PEAK_DISTANCE_S * fps))
        peaks, _ = find_peaks(normalized, prominence=MIN_PEAK_PROMINENCE, distance=min_distance)
        valleys, _ = find_peaks(-normalized, prominence=MIN_PEAK_PROMINENCE, distance=min_distance)

        keyframe_indices = set()
        keyframe_indices.update(peaks.tolist())
        keyframe_indices.update(valleys.tolist())
        keyframe_indices.add(0)
        keyframe_indices.add(len(normalized) - 1)
        keyframe_indices = sorted(keyframe_indices)

        # Build actions
        frame_ms_val = 1000.0 / fps
        primary_actions = []
        for ki in keyframe_indices:
            if ki < len(time_ms_arr):
                t = int(round(time_ms_arr[ki] / frame_ms_val) * frame_ms_val)
                pos = max(0, min(100, int(round(normalized[ki]))))
                primary_actions.append({'at': t, 'pos': pos})

        # Deduplicate
        seen = {}
        for a in primary_actions:
            seen[a['at']] = a
        primary_actions = sorted(seen.values(), key=lambda a: a['at'])

        self.logger.info(f"  Post-process: {len(raw_positions)} raw -> {len(primary_actions)} keyframes "
                         f"({len(peaks)} peaks, {len(valleys)} valleys)")

        return primary_actions, []

    # --- Merge ----------------------------------------------------------------

    def _merge_chapter_results(self, chapters, chapter_results, fps):
        from funscript.multi_axis_funscript import MultiAxisFunscript

        all_primary = []
        all_secondary = []

        for i, ch in enumerate(chapters):
            start_ms = frame_to_ms(ch['start_frame'], fps)
            end_ms = frame_to_ms(ch['end_frame'], fps)

            if ch.get('dense') and i in chapter_results:
                result = chapter_results[i]
                if result.get('success') and result.get('primary_actions'):
                    all_primary.extend(result['primary_actions'])
                    if result.get('secondary_actions'):
                        all_secondary.extend(result['secondary_actions'])
                    continue

            # Non-dense or failed -> hold at 100
            if ch['position'] in ('Close up', 'Not Relevant') or not ch.get('dense'):
                all_primary.append({'at': start_ms, 'pos': 100})
                all_primary.append({'at': end_ms, 'pos': 100})
            else:
                all_primary.append({'at': start_ms, 'pos': 50})
                all_primary.append({'at': end_ms, 'pos': 50})

        all_primary.sort(key=lambda a: a['at'])
        all_secondary.sort(key=lambda a: a['at'])

        # Deduplicate
        all_primary = self._deduplicate_actions(all_primary)
        all_secondary = self._deduplicate_actions(all_secondary)

        funscript = MultiAxisFunscript(logger=self.logger, fps=fps)
        funscript.set_axis_actions('primary', all_primary)
        if all_secondary:
            funscript.set_axis_actions('secondary', all_secondary)

        # Set chapters
        funscript_chapters = []
        for ch in chapters:
            start_ms = frame_to_ms(ch['start_frame'], fps)
            end_ms = frame_to_ms(ch['end_frame'], fps)
            funscript_chapters.append({
                'name': ch['position'],
                'start': start_ms,
                'end': end_ms,
                'startTime': start_ms,
                'endTime': end_ms,
            })
        funscript.chapters = funscript_chapters

        self.logger.info(f"Merged funscript: {len(all_primary)} primary, "
                         f"{len(all_secondary)} secondary actions, "
                         f"{len(funscript_chapters)} chapters")

        return funscript

    def _deduplicate_actions(self, actions):
        seen = {}
        for a in actions:
            seen[a['at']] = a
        return sorted(seen.values(), key=lambda a: a['at'])
