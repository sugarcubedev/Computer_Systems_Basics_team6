"""Study Monitor v4.2.1: protect calibration when eye tracking is lost.

Based on the user's original working study_monitor.py.
Current scope:
  1. Ten seconds of person-specific LEFT/RIGHT eye-open calibration.
  2. Reliable eye reopening with normalized LEFT/RIGHT evidence after a blink or long closure.
  3. EAR smoothing (3-frame moving mean) and visible eye landmarks.
  4. Honest UNKNOWN tracking status; PERCLOS is diagnostic only.
  5. Request recalibration after 15 s of unusable tracking; wait for OPEN eyes.
     A recent CLOSED observation protects the existing profile until recovery.
  6. VIDEO face tracking by default; --face-mode image keeps the old detector mode.

MQTT and optional serial interfaces from the original are preserved.
Existing MQTT/LCD progress fields are preserved. No firmware changes are needed
for receivers that already understand those fields. No automatic identity
recognition is performed: for an immediate visitor change, press R.

Commands:
    python study_monitor.py --source 0
    python study_monitor.py --source 0 --no-display
    python study_monitor.py --source auto --mqtt-host 10.42.0.173
    python study_monitor.py --simulate
    python study_monitor.py --version
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
import time

VERSION = '4.2.1-eye-only-safe-recalibration'
EYE_LEFT = (33, 160, 158, 133, 153, 144)
EYE_RIGHT = (362, 385, 387, 263, 373, 380)


def eye_aspect_ratio(points, ids, width, height, diagnostics=None, side='Left'):
    """EAR from pixel distances, correcting non-square frame aspect ratio."""
    p = [(points[i].x * width, points[i].y * height) for i in ids]

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    horizontal = dist(p[0], p[3])
    if diagnostics is not None:
        diagnostics[f'EyeWidth_{side}Px'] = round(horizontal, 3) if math.isfinite(horizontal) else None
    if horizontal < 5.0:
        if diagnostics is not None:
            diagnostics[f'EyeIssue_{side}'] = 'EYE_WIDTH_BELOW_5PX'
        return None
    value = (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * horizontal)
    if diagnostics is not None:
        diagnostics[f'RawEAR_{side}'] = round(value, 6) if math.isfinite(value) else None
        diagnostics[f'EyeIssue_{side}'] = (
            'NON_FINITE_EAR' if not math.isfinite(value) else
            'EAR_BELOW_0.025' if value < 0.025 else
            'EAR_ABOVE_0.75' if value > 0.75 else 'OK')
    if not math.isfinite(value) or not (0.025 <= value <= 0.75):
        return None
    return value


def read_eyes(points, width, height, diagnostics=None):
    face_width = (max(pt.x for pt in points) - min(pt.x for pt in points)) * width
    if diagnostics is not None:
        diagnostics['FaceWidthPx'] = round(face_width, 3) if math.isfinite(face_width) else None
    if face_width < 85.0:
        if diagnostics is not None:
            diagnostics['TrackingDetail'] = 'FACE_WIDTH_BELOW_85PX'
        return None, None, 'FACE_TOO_SMALL'
    left = eye_aspect_ratio(points, EYE_LEFT, width, height, diagnostics, 'Left')
    right = eye_aspect_ratio(points, EYE_RIGHT, width, height, diagnostics, 'Right')
    if left is None or right is None:
        if diagnostics is not None:
            diagnostics['TrackingDetail'] = ';'.join(
                f'{side}:{diagnostics.get("EyeIssue_" + side, "UNKNOWN")}'
                for side in ('Left', 'Right')
                if diagnostics.get('EyeIssue_' + side) != 'OK')
        return None, None, 'EYE_GEOMETRY_UNRELIABLE'
    if diagnostics is not None:
        diagnostics['TrackingDetail'] = 'OK'
    return left, right, 'OK'


class EyeCalibrator:
    def __init__(self, duration=10.0, close_ratio=0.70, open_ratio=0.80,
                 min_samples=25):
        self.duration = duration
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.min_samples = min_samples
        self.started = None
        self.last_valid = None
        self.left_samples = []
        self.right_samples = []
        self.profile = None

    @property
    def ready(self):
        return self.profile is not None

    def remaining(self, t):
        if self.started is None:
            return self.duration
        return max(0.0, self.duration - (t - self.started))

    def reset(self):
        self.started = None
        self.last_valid = None
        self.left_samples.clear()
        self.right_samples.clear()
        self.profile = None

    def observe(self, t, left, right):
        if self.ready:
            return False
        if left is None or right is None:
            if self.last_valid is not None and t - self.last_valid > 1.0:
                self.reset()
            return False
        if self.last_valid is not None and t - self.last_valid > 1.0:
            self.reset()
        if self.started is None:
            self.started = t
        self.last_valid = t
        self.left_samples.append(left)
        self.right_samples.append(right)
        if self.remaining(t) > 0 or len(self.left_samples) < self.min_samples:
            return False

        # Upper-half median reduces contamination from natural blinks during setup.
        def open_baseline(values):
            sorted_values = sorted(values)
            return float(median(sorted_values[len(sorted_values) // 2:]))

        left_open = open_baseline(self.left_samples)
        right_open = open_baseline(self.right_samples)
        self.profile = {
            'version': VERSION,
            'baseline_left': round(left_open, 5),
            'baseline_right': round(right_open, 5),
            'threshold_left': round(left_open * self.close_ratio, 5),
            'threshold_right': round(right_open * self.close_ratio, 5),
            'reopen_threshold_left': round(left_open * self.open_ratio, 5),
            'reopen_threshold_right': round(right_open * self.open_ratio, 5),
            'close_ratio': self.close_ratio,
            'open_ratio': self.open_ratio,
            'calibration_seconds': self.duration,
            'valid_samples': len(self.left_samples),
            'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'note': 'Open-eye only calibration; CLOSED accuracy needs real camera validation.'
        }
        return True


class StudyMonitor:
    """Eye-only state machine. PERCLOS never drives state transitions."""

    def __init__(self, profile, closed_seconds=10.0, recovery_seconds=0.5,
                 mean_window=3, no_face_seconds=4.0,
                 recovery_mean_ratio=0.72, recovery_min_ratio=0.60):
        self.profile = profile
        self.closed_seconds = closed_seconds
        self.recovery_seconds = recovery_seconds
        self.no_face_seconds = no_face_seconds
        self.close_left = profile['threshold_left']
        self.close_right = profile['threshold_right']
        self.open_left = profile['reopen_threshold_left']
        self.open_right = profile['reopen_threshold_right']
        # Normalize each eye by its own baseline; do not require both eyes to
        # independently clear the strict (0.8x) reopen threshold.
        self.baseline_left = profile.get('baseline_left', self.close_left / 0.70)
        self.baseline_right = profile.get('baseline_right', self.close_right / 0.70)
        self.recovery_mean_ratio = recovery_mean_ratio
        self.recovery_min_ratio = recovery_min_ratio
        self.mean_left = deque(maxlen=mean_window)
        self.mean_right = deque(maxlen=mean_window)
        self.state = 'Empty'
        self.last_face_t = None
        self.last_valid_t = None
        self.last_eye_label = 'UNKNOWN'
        self.closed_duration = 0.0
        self.open_duration = 0.0
        self.blinks = 0
        self.history = deque()
        self.history_prev = None
        self.perclos = 0.0
        self.last_smoothed = (None, None)
        self.last_tracking = 'STARTING'
        self.last_reason = 'Awaiting eye measurements'

    def _get_eye_status(self, left, right):
        if left is None or right is None:
            return 'UNKNOWN', None, None
        self.mean_left.append(left)
        self.mean_right.append(right)
        avg_left = sum(self.mean_left) / len(self.mean_left)
        avg_right = sum(self.mean_right) / len(self.mean_right)
        # Strong evidence (both eyes) remains the first, conservative criterion.
        # The second OPEN criterion handles asymmetric/below-baseline eyes:
        # one eye may remain below its strict 0.8x baseline open threshold even
        # though BOTH eyes have visibly reopened. Require both eyes to be at
        # least 0.60x their individual baselines, and their normalized mean to
        # exceed 0.72. A momentary measurement does NOT recover the state;
        # the existing 0.5 s open-duration rule must still be satisfied.
        ratio_left = avg_left / self.baseline_left if self.baseline_left > 0 else 0.0
        ratio_right = avg_right / self.baseline_right if self.baseline_right > 0 else 0.0
        strong_open = avg_left >= self.open_left and avg_right >= self.open_right
        balanced_open = (min(ratio_left, ratio_right) >= self.recovery_min_ratio
                         and (ratio_left + ratio_right) / 2 >= self.recovery_mean_ratio)
        if avg_left <= self.close_left and avg_right <= self.close_right:
            label = 'CLOSED'
        elif strong_open or balanced_open:
            label = 'OPEN'
        else:
            label = 'UNCERTAIN'
        return label, avg_left, avg_right

    def _update_perclos(self, t, eye):
        if self.history_prev is not None:
            prev_t, prev_eye = self.history_prev
            dt = t - prev_t
            if 0 < dt <= 0.35 and prev_eye in ('OPEN', 'CLOSED') and eye == prev_eye:
                self.history.append((t, dt, prev_eye == 'CLOSED'))
        self.history_prev = (t, eye)
        while self.history and self.history[0][0] < t - 60.0:
            self.history.popleft()
        observed = sum(row[1] for row in self.history)
        self.perclos = sum(row[1] for row in self.history if row[2]) / observed if observed else 0.0

    def update(self, t, face_present, left=None, right=None, tracking='OK'):
        if face_present:
            self.last_face_t = t
        eye, smooth_left, smooth_right = self._get_eye_status(left, right)
        if eye == 'UNKNOWN' and self.last_valid_t is not None and t - self.last_valid_t > 0.5:
            self.mean_left.clear()
            self.mean_right.clear()
        self.last_smoothed = (smooth_left, smooth_right)
        self.last_tracking = tracking
        self._update_perclos(t, eye)

        if eye in ('OPEN', 'CLOSED'):
            # Intermittent UNKNOWN/UNCERTAIN frames <=0.35 s may be ignored,
            # but their full duration is not credited as eye-open/closed time.
            dt = 0.0 if self.last_valid_t is None else t - self.last_valid_t
            same_eyes = eye == self.last_eye_label and 0 < dt <= 0.35
            credit = min(dt, 0.15) if same_eyes else 0.0
            if eye == 'CLOSED':
                self.closed_duration = self.closed_duration + credit if same_eyes else 0.0
                self.open_duration = 0.0
            else:
                if self.last_eye_label == 'CLOSED' and 0.08 <= self.closed_duration <= 0.45:
                    self.blinks += 1
                self.open_duration = self.open_duration + credit if same_eyes else 0.0
                self.closed_duration = 0.0
            self.last_eye_label = eye
            self.last_valid_t = t

            if self.state == 'Empty':
                self.state = 'Study'
            if eye == 'CLOSED' and self.closed_duration >= self.closed_seconds:
                self.state = 'Dozzy'
                self.last_reason = 'Eyes continuously CLOSED for alert threshold'
            elif eye == 'OPEN' and self.state == 'Dozzy' and self.open_duration >= self.recovery_seconds:
                self.state = 'Study'
                self.last_reason = 'Eyes reliably OPEN for recovery threshold'
            elif self.state == 'Study':
                self.last_reason = ('Eye OPEN' if eye == 'OPEN' else 'Eyes CLOSED, alert threshold not reached')
        else:
            if self.last_valid_t is None or t - self.last_valid_t > 0.5:
                self.closed_duration = 0.0
                self.open_duration = 0.0
                self.last_eye_label = 'UNKNOWN'
            self.last_reason = f'No reliable eye decision: {tracking if eye == "UNKNOWN" else eye}'
            if not face_present and (self.last_face_t is None or t - self.last_face_t >= self.no_face_seconds):
                self.state = 'Empty'
                self.closed_duration = 0.0
                self.open_duration = 0.0
                self.last_eye_label = 'UNKNOWN'
                self.last_reason = 'No face for timeout period'

        return self.snapshot(t, eye)

    def snapshot(self, t, eye):
        smooth_left, smooth_right = self.last_smoothed
        # Important: DozeTime is the total continuous eye-closure episode duration
        # once Dozzy, NOT time since Dozzy classification. This maintains the
        # original UNO Q MCU alert rule (Dozzy and DozeTime > 10s) without
        # imposing an unintended second 10-second delay.
        doze_time = self.closed_duration if self.state == 'Dozzy' else 0.0
        valid = eye in ('OPEN', 'CLOSED')
        ratio = ((smooth_left + smooth_right) / 2 if smooth_left is not None and smooth_right is not None else None)
        return {
            'StudentState': self.state,
            'DozeTime': round(doze_time, 2),
            'BlinkCount': self.blinks,
            'EAR': round(ratio, 4) if ratio is not None else None,
            'PERCLOS': round(self.perclos, 3),
            'EAR_Left': round(smooth_left, 4) if smooth_left is not None else None,
            'EAR_Right': round(smooth_right, 4) if smooth_right is not None else None,
            'EAR_Threshold_Left': self.close_left,
            'EAR_Threshold_Right': self.close_right,
            'EAR_Reopen_Left': self.open_left,
            'EAR_Reopen_Right': self.open_right,
            'ReopenMeanRatio': self.recovery_mean_ratio,
            'ReopenMinRatio': self.recovery_min_ratio,
            'EyeStatus': eye,
            'ClosedSeconds': round(self.closed_duration, 2),
            'OpenSeconds': round(self.open_duration, 2),
            'TrackingStatus': self.last_tracking,
            'DecisionValid': valid,
            'DecisionReason': self.last_reason,
        }


class RecalibrationWatchdog:
    """Protect a possible closed-eye episode; never turn missing data into CLOSED.

    NO_FACE means the detector returned no landmarks, not proof of an empty seat.
    A CLOSED observation is remembered independently of Study/Dozzy/Empty until
    reliable OPEN recovery. Other tracking failures only queue a recalibration;
    collection cannot begin until reliable OPEN recovery has been observed.
    """

    def __init__(self, timeout=15.0, recovery_seconds=0.5):
        self.timeout = timeout
        self.recovery_seconds = recovery_seconds
        self.reset()

    def reset(self):
        self.bad_since = None
        self.no_face_since = None
        self.pending_reason = None
        self.closed_guard = False
        self.blocked = False
        self.open_duration = 0.0
        self.last_open_t = None

    def update(self, t, face_present, eye, tracking='OK', student_state='Study'):
        reliable = face_present and tracking == 'OK' and eye in ('OPEN', 'CLOSED')
        is_open = reliable and eye == 'OPEN'
        if is_open:
            dt = 0.0 if self.last_open_t is None else t - self.last_open_t
            self.open_duration = (self.open_duration + min(dt, 0.15)
                                  if 0 < dt <= 0.35 else 0.0)
            self.last_open_t = t
        else:
            self.open_duration = 0.0
            self.last_open_t = None
        open_confirmed = is_open and self.open_duration >= self.recovery_seconds

        if (reliable and eye == 'CLOSED') or student_state == 'Dozzy':
            self.closed_guard = True

        # This check MUST precede the no-face timeout. A later Empty state must
        # not erase a closed-eye episode or restart calibration while it is lost.
        if self.closed_guard:
            self.bad_since = None
            self.no_face_since = None
            self.pending_reason = None
            if open_confirmed:
                self.closed_guard = False
            self.blocked = self.closed_guard
            return None

        self.blocked = False
        if face_present:
            self.no_face_since = None
        elif self.no_face_since is None:
            self.no_face_since = t

        if reliable:
            self.bad_since = None
            if self.pending_reason is not None and open_confirmed:
                reason = self.pending_reason
                self.pending_reason = None
                return reason
            return None

        if self.bad_since is None:
            self.bad_since = t
        if self.no_face_since is not None and t - self.no_face_since >= self.timeout:
            self.pending_reason = 'NO_FACE_TIMEOUT'
        elif t - self.bad_since >= self.timeout and self.pending_reason is None:
            self.pending_reason = 'UNRELIABLE_EYES_TIMEOUT'
        return None

    def elapsed(self, t):
        starts = [s for s in (self.bad_since, self.no_face_since) if s is not None]
        return max(0.0, t - min(starts)) if starts else 0.0


class StudySession:
    """Own calibration/monitoring lifetimes without restarting camera or MQTT.

    The v4.1 EAR classifier and state machine are reused unchanged. Recalibration
    creates fresh instances, so no old means, closure timers or PERCLOS history
    can leak into the next participant's measurements.
    """

    def __init__(self, args):
        self.args = args
        self.watchdog = RecalibrationWatchdog(args.recalibrate_after, args.recovery_seconds)
        self.monitor = None
        self.calibrator = None
        self.completed_profile = None
        self.calibration_cycle = 0
        self.calibration_reason = 'SKIPPED'
        self.reference_profile = None
        self.prepare_started = None
        self.prepare_seconds = 0.0
        self.last_usable = None
        self.absent_since = None
        self.calibration_enabled = not args.no_calibration
        if args.no_calibration:
            profile = {
                'threshold_left': args.threshold,
                'threshold_right': args.threshold,
                'reopen_threshold_left': args.threshold * args.ear_open_ratio / args.ear_close_ratio,
                'reopen_threshold_right': args.threshold * args.ear_open_ratio / args.ear_close_ratio,
            }
            self.monitor = self._new_monitor(profile)
        else:
            self._begin_calibration('STARTUP')

    def _new_monitor(self, profile):
        return StudyMonitor(
            profile, self.args.closed_seconds, self.args.recovery_seconds,
            self.args.mean_window, recovery_mean_ratio=self.args.recovery_mean_ratio,
            recovery_min_ratio=self.args.recovery_min_ratio)

    def _begin_calibration(self, reason, reference_profile=None, absent_since=None):
        self.calibration_cycle += 1
        self.calibration_reason = reason
        self.calibration_enabled = True
        self.calibrator = EyeCalibrator(
            duration=self.args.calibration_seconds,
            close_ratio=self.args.ear_close_ratio,
            open_ratio=self.args.ear_open_ratio)
        self.monitor = None
        self.completed_profile = None
        self.reference_profile = reference_profile
        self.prepare_seconds = 0.0 if reason == 'STARTUP' else 2.0
        self.prepare_started = None
        self.last_usable = None
        self.absent_since = absent_since
        self.watchdog.reset()

    def request_recalibration(self, reason='MANUAL'):
        # Explicit new-user request: an old person's thresholds must not reject
        # a new participant whose naturally OPEN eyes have lower EAR values.
        self._begin_calibration(reason)

    def _monitor_record(self, record, t):
        enabled = self.calibration_enabled and not self.args.no_auto_recalibration
        elapsed = self.watchdog.elapsed(t) if enabled else 0.0
        counting = enabled and (self.watchdog.bad_since is not None or
                                self.watchdog.no_face_since is not None)
        pending = enabled and self.watchdog.pending_reason is not None
        record.update({
            'Version': VERSION,
            'CalibrationStatus': 'READY' if self.calibration_enabled else 'SKIPPED',
            'SystemStatus': 'MONITORING', 'Calibrating': False, 'CalibSec': 0,
            'CalibrationCycle': self.calibration_cycle,
            'CalibrationReason': self.calibration_reason,
            'AutoRecalibrationEnabled': enabled,
            'AutoRecalibrateAfter': self.args.recalibrate_after,
            'PoorTrackingSeconds': round(elapsed, 2),
            'RecalibrationInSeconds': round(max(0.0, self.args.recalibrate_after - elapsed), 2) if counting and not pending else None,
            'RecalibrationBlocked': self.watchdog.blocked,
            'RecalibrationPending': pending,
            'RecalibrationPendingReason': self.watchdog.pending_reason if enabled else None,
            'RecalibrationBlockReason': 'RECENT_CLOSED_EYES' if self.watchdog.blocked else None,
        })
        return record

    def _calibration_record(self, t, stage, tracking, prepare_remaining=0.0):
        remaining = self.calibrator.remaining(t)
        elapsed = self.calibrator.duration - remaining
        messages = {
            'WAIT_FACE': 'Look at camera; waiting for reliable eye landmarks',
            'WAIT_EYES_OPEN': 'Keep eyes naturally OPEN; old CLOSED-like samples are excluded',
            'PREPARE': 'New calibration: keep eyes naturally OPEN in your study posture',
            'CALIBRATING': 'Collecting a new personal OPEN-eye baseline',
        }
        return {
            'StudentState': 'Empty', 'DozeTime': 0.0, 'BlinkCount': 0,
            'EAR': None, 'PERCLOS': 0.0, 'EAR_Left': None, 'EAR_Right': None,
            'EyeStatus': 'UNKNOWN', 'ClosedSeconds': 0.0, 'OpenSeconds': 0.0,
            'TrackingStatus': tracking, 'DecisionValid': False,
            'DecisionReason': messages[stage], 'Version': VERSION,
            # Use existing UNO Q phase names. More specific information stays
            # in CalibrationStatus for the Pi overlay and JSONL diagnostics.
            'SystemStatus': 'CALIBRATING' if stage == 'CALIBRATING' else 'WAIT_FACE',
            'Calibrating': True, 'CalibSec': int(elapsed),
            'CalibrationStatus': stage,
            'CalibrationCycle': self.calibration_cycle,
            'CalibrationReason': self.calibration_reason,
            'CalibrationTotalSeconds': self.calibrator.duration,
            'CalibrationRemainingSeconds': round(remaining, 2),
            'CalibrationSamples': len(self.calibrator.left_samples),
            'PrepareRemainingSeconds': round(max(0.0, prepare_remaining), 2),
            'AutoRecalibrationEnabled': not self.args.no_auto_recalibration,
            'AutoRecalibrateAfter': self.args.recalibrate_after,
            'PoorTrackingSeconds': 0.0, 'RecalibrationInSeconds': None,
            'RecalibrationBlocked': False,
            'RecalibrationPending': False, 'RecalibrationPendingReason': None,
            'RecalibrationBlockReason': None,
        }

    def _collect_calibration(self, t, face_present, left, right, tracking):
        if face_present:
            self.absent_since = None
        else:
            if self.absent_since is None:
                self.absent_since = t
            # Missing landmarks do not prove that the participant changed.
            # Keep an automatic calibration's CLOSED-sample guard even after
            # a long absence. Only startup or explicit R bypasses the old profile.

        usable = face_present and tracking == 'OK' and left is not None and right is not None
        closed_like = (usable and self.reference_profile is not None and
                       left <= self.reference_profile['threshold_left'] and
                       right <= self.reference_profile['threshold_right'])
        if not usable or closed_like:
            self.calibrator.observe(t, None, None)
            if self.last_usable is None or t - self.last_usable > 1.0:
                self.prepare_started = None
            stage = 'WAIT_EYES_OPEN' if closed_like else 'WAIT_FACE'
            return self._calibration_record(t, stage, tracking)

        if self.last_usable is not None and t - self.last_usable > 1.0:
            self.calibrator.reset()
            self.prepare_started = None
        self.last_usable = t
        if self.prepare_started is None:
            self.prepare_started = t
        prepare_remaining = self.prepare_seconds - (t - self.prepare_started)
        if prepare_remaining > 0:
            return self._calibration_record(t, 'PREPARE', tracking, prepare_remaining)

        if self.calibrator.observe(t, left, right):
            profile = self.calibrator.profile
            profile['calibration_cycle'] = self.calibration_cycle
            profile['calibration_reason'] = self.calibration_reason
            self.completed_profile = dict(profile)
            self.monitor = self._new_monitor(profile)
            self.reference_profile = None
            self.watchdog.reset()
            record = self.monitor.update(t, face_present, left, right, tracking)
            return self._monitor_record(record, t)
        return self._calibration_record(t, 'CALIBRATING', tracking)

    def update(self, t, face_present, left=None, right=None, tracking='OK'):
        self.completed_profile = None
        if self.monitor is None:
            return self._collect_calibration(t, face_present, left, right, tracking)

        record = self.monitor.update(t, face_present, left, right, tracking)
        if self.calibration_enabled and not self.args.no_auto_recalibration:
            reason = self.watchdog.update(t, face_present, record['EyeStatus'],
                                          tracking, record['StudentState'])
            if reason is not None:
                # The watchdog confirmed OPEN before requesting this transition.
                # Retain the old CLOSED-sample guard for EVERY automatic reason.
                reference = self.monitor.profile
                absent_since = self.watchdog.no_face_since
                self._begin_calibration(reason, reference, absent_since)
                return self._collect_calibration(t, face_present, left, right, tracking)
        return self._monitor_record(record, t)


def overlay_line(cv2, frame, msg, row, color=(255, 255, 255)):
    y = 27 + row * 29
    cv2.putText(frame, msg, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.59, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, msg, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.59, color, 2, cv2.LINE_AA)


def paint_eyes(cv2, frame, points, color):
    h, w = frame.shape[:2]
    for ids in (EYE_LEFT, EYE_RIGHT):
        # Connect the measured contour and show original landmark points.
        line = [ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[0]]
        coords = [(int(points[j].x * w), int(points[j].y * h)) for j in line]
        for a, b in zip(coords, coords[1:]):
            cv2.line(frame, a, b, color, 1, cv2.LINE_AA)
        for j in ids:
            p = points[j]
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 2, color, -1)


def build_parser():
    p = argparse.ArgumentParser(description='Eye-only Study Monitor, 10 s calibration + 10 s closure alert')
    p.add_argument('--source', default='0', help='camera index, video path, or auto for USB camera detection')
    p.add_argument('--model', default='face_landmarker.task')
    p.add_argument('--face-mode', choices=('video', 'image'), default='video',
                   help='VIDEO uses frame-to-frame tracking; image keeps the previous detector mode')
    p.add_argument('--no-display', action='store_true')
    p.add_argument('--duration', type=float, default=None, help='stop after this many seconds (optional)')
    p.add_argument('--calibration-seconds', type=float, default=10.0)
    p.add_argument('--recalibrate-after', type=float, default=15.0,
                   help='seconds of unusable tracking before queuing recalibration; OPEN is required to start')
    p.add_argument('--no-auto-recalibration', action='store_true',
                   help='disable automatic retry; the camera-window R key still works')
    p.add_argument('--ear-close-ratio', type=float, default=0.70)
    p.add_argument('--ear-open-ratio', type=float, default=0.80)
    p.add_argument('--closed-seconds', type=float, default=10.0)
    p.add_argument('--recovery-seconds', type=float, default=0.5)
    p.add_argument('--mean-window', type=int, default=3)
    p.add_argument('--recovery-mean-ratio', type=float, default=0.72,
                   help='normalized two-eye mean required for OPEN; default 0.72')
    p.add_argument('--recovery-min-ratio', type=float, default=0.60,
                   help='minimum normalized value in EACH eye for OPEN; default 0.60')
    p.add_argument('--profile', default='ear_profile.json')
    p.add_argument('--log-dir', default='runs')
    p.add_argument('--no-calibration', action='store_true', help='fallback to fixed --threshold; not recommended')
    p.add_argument('--threshold', type=float, default=0.22)
    p.add_argument('--mqtt-host', default=None, help='UNO Q broker (default: MQTT OFF, original sender preserved)')
    p.add_argument('--mqtt-port', type=int, default=1883)
    p.add_argument('--mqtt-topic', default='student/monitor')
    p.add_argument('--serial', default=None)
    p.add_argument('--baud', type=int, default=115200)
    p.add_argument('--simulate', action='store_true', help='test status machine without camera or MQTT')
    p.add_argument('--version', action='version', version=f'study_monitor.py v{VERSION}')
    return p


def run_simulation(args):
    profile = {
        'threshold_left': 0.14, 'threshold_right': 0.126,
        'reopen_threshold_left': 0.16, 'reopen_threshold_right': 0.144,
    }
    mon = StudyMonitor(profile, args.closed_seconds, args.recovery_seconds,
                       args.mean_window, recovery_mean_ratio=args.recovery_mean_ratio,
                       recovery_min_ratio=args.recovery_min_ratio)
    previous = mon.state
    for i in range(200):
        t = i * 0.1
        if t < 1:
            record = mon.update(t, False, tracking='NO_FACE')
        elif t < 4 or t >= 16:
            record = mon.update(t, True, left=0.20, right=0.18)
        else:
            record = mon.update(t, True, left=0.07, right=0.065)
        if record['StudentState'] != previous:
            print(f'[SIM STATE] {previous} -> {record["StudentState"]} at {t:.1f}s, DozeTime={record["DozeTime"]}')
            previous = record['StudentState']
    print('[SIMULATION FINISHED] No camera, network, or Arduino accessed.')



def open_camera(cv2, requested, on_retry=None):
    """For --source auto, retry V4L2 capture devices until actual frames arrive.

    This handles a camera showing up late during headless boot and systems where
    /dev/video0 exists but is NOT a working capture endpoint.
    """
    if requested != 'auto':
        source = int(requested) if requested.isdigit() else requested
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open camera/video source: {requested}')
        return cap, source

    for attempt in range(1, 21):
        for index in range(8):
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
            if cap.isOpened():
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size:
                    print(f'[CAMERA] Capture detected at /dev/video{index} (attempt {attempt})', flush=True)
                    return cap, index
            cap.release()
        print(f'[CAMERA] No usable frame; retry {attempt}/20 in 2s', flush=True)
        if on_retry is not None:
            on_retry(attempt)
        time.sleep(2)
    raise RuntimeError('No working USB camera after repeated V4L2 capture attempts')


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not (0 < args.ear_close_ratio < args.ear_open_ratio < 1.0):
        parser.error('Require 0 < close ratio < open ratio < 1')
    times = (args.calibration_seconds, args.closed_seconds,
             args.recovery_seconds, args.recalibrate_after)
    if not all(math.isfinite(value) and value > 0 for value in times):
        parser.error('Time thresholds must be finite and positive')
    if not (1 <= args.mean_window <= 15):
        parser.error('--mean-window must be from 1 to 15')
    if not (0 < args.recovery_min_ratio <= args.recovery_mean_ratio < 1):
        parser.error('Require 0 < recovery-min-ratio <= recovery-mean-ratio < 1')
    if args.simulate:
        run_simulation(args)
        return

    import cv2
    import mediapipe as mp
    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f'Missing model file: {model_path}. Run from ~/mediapipe_test.')
    session = StudySession(args)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'study_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl'
    profile_path = Path(args.profile)
    sender = None
    port = None
    cap = None
    if args.mqtt_host:
        # Keep the user's current MQTT sender, including its reconnect settings.
        from mqtt_sender import MQTTSender
        sender = MQTTSender(host=args.mqtt_host, port=args.mqtt_port, topic=args.mqtt_topic)
    last_log = None
    last_state = None
    last_phase_key = None
    last_notice = None
    last_cycle = None
    start_wall = time.monotonic()
    frame_index = 0
    last_detector_timestamp_ms = -1
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=(mp.tasks.vision.RunningMode.VIDEO if args.face_mode == 'video'
                      else mp.tasks.vision.RunningMode.IMAGE),
        num_faces=1)
    print(f'[START] Study Monitor v{VERSION}', flush=True)
    print(f'[FACE TRACKING] {args.face_mode.upper()}', flush=True)
    if session.calibration_enabled:
        print(f'[CALIBRATION] Keep eyes naturally OPEN for {args.calibration_seconds:g}s; normal blinks are OK.', flush=True)
    if session.calibration_enabled and not args.no_auto_recalibration:
        print(f'[AUTO RECALIBRATION] Poor tracking for {args.recalibrate_after:g}s -> wait for OPEN; recent CLOSED blocks automatic reset.', flush=True)
    if not args.no_display:
        print('[KEYS] Focus camera window: R = new user/recalibrate; Q = quit.', flush=True)
    print(f'[LOG] {log_path}', flush=True)

    def camera_status(status):
        return {
            'StudentState': 'Empty', 'DozeTime': 0.0,
            'SystemStatus': status, 'Calibrating': status != 'CAMERA_ERROR',
            'CalibSec': 0, 'CalibrationCycle': session.calibration_cycle,
            'Version': VERSION,
        }

    try:
        if sender:
            sender.connect()
            sender.send(camera_status('STARTING'))
        if args.serial:
            import serial
            port = serial.Serial(args.serial, args.baud, timeout=0.1)
            time.sleep(2)

        def camera_retry(attempt):
            if sender:
                sender.send(camera_status('STARTING'))
        try:
            cap, source = open_camera(cv2, args.source, on_retry=camera_retry)
        except Exception:
            if sender:
                sender.send(camera_status('CAMERA_ERROR'))
                time.sleep(0.3)
            raise
        file_input = not isinstance(source, int) and not str(source).startswith('/dev/')
        fps = cap.get(cv2.CAP_PROP_FPS) if file_input else 0.0
        fps = fps if 1 <= fps <= 240 else 30.0
        with log_path.open('w', encoding='utf-8') as logfile:
            with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
                while True:
                    if args.duration is not None and time.monotonic() - start_wall >= args.duration:
                        break
                    ok, frame = cap.read()
                    if not ok:
                        print('[CAMERA] No more frames.', flush=True)
                        if sender and not file_input:
                            sender.send(camera_status('CAMERA_ERROR'))
                        break
                    t = frame_index / fps if file_input else time.monotonic()
                    frame_index += 1
                    h, w = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    if args.face_mode == 'video':
                        timestamp_ms = max(last_detector_timestamp_ms + 1, int(t * 1000))
                        result = detector.detect_for_video(mp_frame, timestamp_ms)
                        last_detector_timestamp_ms = timestamp_ms
                    else:
                        result = detector.detect(mp_frame)
                    found = bool(result.face_landmarks)
                    points = result.face_landmarks[0] if found else None
                    left = right = None
                    track = 'NO_FACE'
                    diagnostics = {
                        'TrackingDetail': 'NO_FACE_LANDMARKS',
                        'RawEAR_Left': None, 'RawEAR_Right': None,
                        'EyeWidth_LeftPx': None, 'EyeWidth_RightPx': None,
                        'EyeIssue_Left': None, 'EyeIssue_Right': None,
                        'FaceWidthPx': None,
                    }
                    if found:
                        left, right, track = read_eyes(points, w, h, diagnostics)

                    record = session.update(t, found, left, right, track)
                    record.update(diagnostics)
                    record['FaceDetected'] = found
                    record['FaceRunningMode'] = args.face_mode.upper()
                    record['LoggedAt'] = datetime.now().astimezone().isoformat(timespec='milliseconds')
                    if session.calibration_cycle != last_cycle:
                        print(f'[CALIBRATION REQUEST] cycle={session.calibration_cycle} '
                              f'reason={session.calibration_reason}; keep eyes naturally OPEN.', flush=True)
                        last_cycle = session.calibration_cycle
                        last_notice = None
                    if session.completed_profile is not None:
                        # Replace only after a complete new baseline exists.
                        temp_profile = profile_path.with_name(profile_path.name + '.tmp')
                        temp_profile.write_text(json.dumps(session.completed_profile, indent=2) + '\n', encoding='utf-8')
                        temp_profile.replace(profile_path)
                        print('[CALIBRATION OK] ' + json.dumps(session.completed_profile), flush=True)
                        last_notice = None

                    eye_status = record['EyeStatus']
                    state_changed = record['StudentState'] != last_state
                    phase_key = (record['CalibrationCycle'], record['SystemStatus'],
                                 record['CalibrationStatus'])
                    phase_changed = phase_key != last_phase_key
                    if state_changed:
                        print(f'[STATE] {last_state} -> {record["StudentState"]}  '
                              f'eye={eye_status}  closed={record["ClosedSeconds"]:.2f}s  '
                              f'open={record["OpenSeconds"]:.2f}s', flush=True)
                        last_state = record['StudentState']
                    if record['Calibrating']:
                        notice = (record['CalibrationStatus'], record['CalibSec'],
                                  int(math.ceil(record['PrepareRemainingSeconds'])))
                        if notice != last_notice:
                            print(f'[CALIBRATION] {record["CalibrationStatus"]} '
                                  f'{record["CalibSec"]}/{args.calibration_seconds:g}s; '
                                  f'samples={record["CalibrationSamples"]}; {track}', flush=True)
                            last_notice = notice
                    force = state_changed or phase_changed or last_log is None or t - last_log >= 0.5
                    if force:
                        message = json.dumps(record, ensure_ascii=False, separators=(',', ':'))
                        logfile.write(message + '\n')
                        logfile.flush()
                        print(message, flush=True)
                        if sender:
                            sender.send(record)
                        if port:
                            port.write((message + '\n').encode('ascii'))
                        last_log = t
                    last_phase_key = phase_key

                    if not args.no_display:
                        if points is not None:
                            color = ((0, 210, 0) if eye_status == 'OPEN' else
                                     (0, 0, 255) if eye_status == 'CLOSED' else (0, 210, 255))
                            paint_eyes(cv2, frame, points, color)
                        if record['Calibrating']:
                            stage = record['CalibrationStatus']
                            if stage == 'PREPARE':
                                title = f'GET READY: EYES OPEN in {record["PrepareRemainingSeconds"]:.1f}s'
                            elif stage == 'CALIBRATING':
                                elapsed = args.calibration_seconds - record['CalibrationRemainingSeconds']
                                title = f'CALIBRATING {elapsed:.1f}/{args.calibration_seconds:g}s'
                            elif stage == 'WAIT_EYES_OPEN':
                                title = 'OPEN EYES - waiting for usable samples'
                            else:
                                title = 'WAIT FOR FACE - keep eyes naturally OPEN'
                            overlay_line(cv2, frame, title, 0, (0, 255, 255))
                            overlay_line(cv2, frame, 'Keep normal study posture; blinks are OK', 1)
                            overlay_line(cv2, frame,
                                         f'Face: {track} / samples: {record["CalibrationSamples"]}', 2)
                            overlay_line(cv2, frame,
                                         f'Calibration #{record["CalibrationCycle"]}: {record["CalibrationReason"]}', 3)
                        else:
                            overlay_line(cv2, frame,
                                         f'State: {record["StudentState"]} / Eye: {eye_status}', 0,
                                         (0, 255, 0) if record['StudentState'] == 'Study' else (0, 210, 255))
                            overlay_line(cv2, frame,
                                         f'EAR L {record["EAR_Left"]} / {record["EAR_Threshold_Left"]:.3f}  '
                                         f'R {record["EAR_Right"]} / {record["EAR_Threshold_Right"]:.3f}', 1)
                            overlay_line(cv2, frame,
                                         f'Closed {record["ClosedSeconds"]:.1f}s  Open {record["OpenSeconds"]:.1f}s', 2)
                            overlay_line(cv2, frame, f'Tracking: {track}', 3)
                            countdown = record['RecalibrationInSeconds']
                            if record['RecalibrationBlocked']:
                                overlay_line(cv2, frame, 'Recent CLOSED: keeping your calibration', 4, (0, 255, 255))
                            elif record['RecalibrationPending']:
                                overlay_line(cv2, frame, 'Tracking lost: wait for OPEN, or R for new user', 4, (0, 255, 255))
                            elif countdown is not None:
                                overlay_line(cv2, frame, f'Tracking issue: recheck in {countdown:.1f}s', 4, (0, 255, 255))
                        overlay_line(cv2, frame, 'R: recalibrate / next user    Q: quit', 5)
                        cv2.imshow('Study Monitor - Eye Test', frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord('q'), ord('Q')):
                            break
                        if key in (ord('r'), ord('R')):
                            session.request_recalibration()
    except KeyboardInterrupt:
        print('[STOP] Keyboard interrupt.', flush=True)
    finally:
        if cap is not None:
            cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if port:
            port.close()
        if sender:
            sender.close()
        print(f'[LOG SAVED] {log_path}', flush=True)
        if session.calibrator is not None and session.calibrator.ready:
            print(f'[PROFILE SAVED] {profile_path}', flush=True)


if __name__ == '__main__':
    main()
