"""
SLAM Trajectory Metrics Comparison GUI
Compares absolute and relative pose errors over time across multiple SLAM runs.
Supports two CSV formats and metrics.events.jsonl batch output.
"""

import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime


class CSVFormat(Enum):
    TRACKING_BASED = "tracking"    # timestamp,tracking_ok,ate_2d,rpe_consecutive_trans,rpe_1.0s_trans
    KEYFRAME_BASED = "keyframe"    # timestamp,ate_rmse,rpe_trans_mean,rpe_rot_mean,num_keyframes
    EVENTS_JSONL   = "events_jsonl"  # metrics.events.jsonl — gps_error events


@dataclass
class TrackingGap:
    """Represents a period where tracking was lost (timestamp gap > threshold)."""
    start_time: float
    end_time: float
    duration: float


@dataclass
class TrajectoryData:
    name: str
    format: CSVFormat
    df: pd.DataFrame
    timestamps: np.ndarray
    ate: np.ndarray
    rpe_trans: np.ndarray
    rpe_rot: np.ndarray | None = None
    tracking_ok: np.ndarray | None = None
    tracking_gaps: list[TrackingGap] = field(default_factory=list)
    status_is_tracking: np.ndarray | None = None


@dataclass
class GPSData:
    name: str
    timestamps_ns: np.ndarray
    positions: np.ndarray  # Nx2 array of (x, y)
    total_distance: float
    cumulative_distance: np.ndarray


@dataclass
class MetricsSummary:
    trajectory_name: str
    duration_s: float
    max_ate: float
    final_ate: float
    mean_ate: float
    median_ate: float
    std_ate: float
    mean_rpe_trans: float
    max_rpe_trans: float
    total_distance: float | None = None
    drift_pct: float | None = None
    drift_per_km: float | None = None
    tracking_lost_count: int | None = None
    tracking_lost_pct: float | None = None
    # Gap-based tracking metrics
    num_tracking_gaps: int = 0
    total_gap_time: float = 0.0
    tracking_time_pct: float = 100.0
    longest_gap: float = 0.0


# Color palette for plots
COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
]

# Tracking gap threshold in seconds
TRACKING_GAP_THRESHOLD = 1.0


def detect_tracking_gaps(timestamps: np.ndarray, threshold: float = TRACKING_GAP_THRESHOLD) -> list[TrackingGap]:
    """Detect tracking loss periods based on timestamp gaps > threshold."""
    gaps = []
    if len(timestamps) < 2:
        return gaps

    time_diffs = np.diff(timestamps)
    gap_indices = np.where(time_diffs > threshold)[0]

    for idx in gap_indices:
        start_time = timestamps[idx]
        end_time = timestamps[idx + 1]
        duration = end_time - start_time
        gaps.append(TrackingGap(start_time=start_time, end_time=end_time, duration=duration))

    return gaps


def tracking_gaps_from_status(timestamps: np.ndarray, tracking_ok: np.ndarray) -> list[TrackingGap]:
    """Build TrackingGap list from explicit per-frame tracking_ok column (ORB_SLAM3 style)."""
    gaps = []
    if len(timestamps) < 2:
        return gaps
    in_gap = False
    gap_start = 0.0
    for i, ok in enumerate(tracking_ok):
        if not ok and not in_gap:
            in_gap = True
            gap_start = timestamps[i]
        elif ok and in_gap:
            in_gap = False
            gaps.append(TrackingGap(start_time=gap_start, end_time=timestamps[i], duration=timestamps[i] - gap_start))
    if in_gap:
        gaps.append(TrackingGap(start_time=gap_start, end_time=timestamps[-1], duration=timestamps[-1] - gap_start))
    return gaps


def load_tracking_status_file(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse an ORB_SLAM3 tracking_status.txt file.

    Format: space-separated, first line is a '#' comment header.
    Columns: timestamp  frame_id  is_tracking  state

    Returns (timestamps, is_tracking) as numpy arrays, or None if the file
    cannot be read.
    """
    try:
        df = pd.read_csv(
            path,
            sep=r'\s+',
            comment='#',
            header=None,
            names=['timestamp', 'frame_id', 'is_tracking', 'state'],
        )
        return df['timestamp'].values.astype(float), df['is_tracking'].values.astype(int)
    except Exception:
        return None


def detect_csv_format(filepath: Path) -> CSVFormat:
    """Detect CSV format by reading the header."""
    with open(filepath, 'r') as f:
        header = f.readline().strip()

    if 'tracking_ok' in header:
        return CSVFormat.TRACKING_BASED
    elif 'ate_rmse' in header:
        return CSVFormat.KEYFRAME_BASED
    else:
        raise ValueError(f"Unknown CSV format in {filepath}")


def load_trajectory_data(filepath: Path) -> TrajectoryData:
    """Load trajectory data from CSV, detecting format automatically."""
    fmt = detect_csv_format(filepath)
    df = pd.read_csv(filepath)

    timestamps = df['timestamp'].values

    if fmt == CSVFormat.TRACKING_BASED:
        ate = df['ate_2d'].values
        rpe_trans = df['rpe_consecutive_trans'].values
        rpe_rot = None
        tracking_ok = df['tracking_ok'].values

        # Prefer tracking_status.txt in the same directory for accurate gap detection.
        # ORB_SLAM3 CSVs only log frames where tracking succeeded (tracking_ok=1),
        # so the explicit per-frame status file is the authoritative source.
        status_path = filepath.parent / 'tracking_status.txt'
        status = load_tracking_status_file(status_path)
        if status is not None:
            ts_all, is_tracking = status
            tracking_gaps = tracking_gaps_from_status(ts_all, is_tracking)
            status_is_tracking = is_tracking
        else:
            tracking_gaps = detect_tracking_gaps(timestamps)
            status_is_tracking = None
    else:
        ate = df['ate_rmse'].values
        rpe_trans = df['rpe_trans_mean'].values
        rpe_rot = df['rpe_rot_mean'].values
        tracking_ok = None
        tracking_gaps = detect_tracking_gaps(timestamps)
        status_is_tracking = None

    return TrajectoryData(
        name=filepath.stem,
        format=fmt,
        df=df,
        timestamps=timestamps,
        ate=ate,
        rpe_trans=rpe_trans,
        rpe_rot=rpe_rot,
        tracking_ok=tracking_ok,
        tracking_gaps=tracking_gaps,
        status_is_tracking=status_is_tracking,
    )


def _tracking_gaps_from_frames(frame_events: list[dict]) -> list[TrackingGap]:
    """Build TrackingGap list from frame events using the explicit tracked field."""
    gaps = []
    in_gap = False
    gap_start = 0.0

    for e in frame_events:
        ts = e['frame_ts']
        if not e.get('tracked', True):
            if not in_gap:
                in_gap = True
                gap_start = ts
        else:
            if in_gap:
                in_gap = False
                gaps.append(TrackingGap(start_time=gap_start, end_time=ts, duration=ts - gap_start))

    if in_gap and frame_events:
        ts = frame_events[-1]['frame_ts']
        gaps.append(TrackingGap(start_time=gap_start, end_time=ts, duration=ts - gap_start))

    return gaps


def load_trajectory_from_jsonl(filepath: Path) -> TrajectoryData:
    """Load trajectory from metrics.events.jsonl using gps_error events for metrics
    and frame events for accurate tracking-loss detection."""
    gps_events = []
    frame_events = []
    with open(filepath) as f:
        for line in f:
            e = json.loads(line)
            t = e.get('type')
            if t == 'gps_error':
                gps_events.append(e)
            elif t == 'frame':
                frame_events.append(e)

    if not gps_events:
        raise ValueError(f"No gps_error events found in {filepath}")

    timestamps = np.array([e['kf_ts'] for e in gps_events], dtype=float)
    ate        = np.array([e['ate_m'] for e in gps_events], dtype=float)
    rpe_trans  = np.array([e['last_rpe_trans_m'] for e in gps_events], dtype=float)
    rpe_rot    = np.array([e['last_rpe_rot_deg'] for e in gps_events], dtype=float)

    df = pd.DataFrame({
        'timestamp':      timestamps,
        'ate_rmse':       ate,
        'rpe_trans_mean': rpe_trans,
        'rpe_rot_mean':   rpe_rot,
    })

    tracking_gaps = _tracking_gaps_from_frames(frame_events)

    # Per-frame tracked flag from the C++ stream. metrics.events.jsonl emits a
    # "frame" event for every input image — successful tracking sets
    # tracked=true, skipped frames (insufficient_inliers, safeguard_failure,
    # cam1_bootstrap) set tracked=false. Counting these directly gives the true
    # tracking ratio; the duration-based fallback in compute_metrics mixes
    # gps_error timestamps with per-frame timestamps and is not meaningful here.
    status_is_tracking = np.array(
        [1 if e.get('tracked', True) else 0 for e in frame_events],
        dtype=int,
    ) if frame_events else None

    return TrajectoryData(
        name=filepath.parent.name,
        format=CSVFormat.EVENTS_JSONL,
        df=df,
        timestamps=timestamps,
        ate=ate,
        rpe_trans=rpe_trans,
        rpe_rot=rpe_rot,
        tracking_ok=None,
        tracking_gaps=tracking_gaps,
        status_is_tracking=status_is_tracking,
    )


def load_any_trajectory(filepath: Path) -> TrajectoryData:
    """Dispatch to the appropriate loader based on file type."""
    if filepath.suffix == '.jsonl':
        return load_trajectory_from_jsonl(filepath)
    return load_trajectory_data(filepath)


def filter_trajectory_by_time(traj: TrajectoryData, start_pct: float, end_pct: float) -> TrajectoryData:
    """Filter trajectory data to a percentage range of the timeline."""
    n = len(traj.timestamps)
    start_idx = int(n * start_pct / 100)
    end_idx = int(n * end_pct / 100)
    
    # Ensure at least one point
    if end_idx <= start_idx:
        end_idx = start_idx + 1
    if end_idx > n:
        end_idx = n
    
    filtered_timestamps = traj.timestamps[start_idx:end_idx]

    if traj.format == CSVFormat.EVENTS_JSONL:
        # Gaps were built from frame events — clip them to the filtered range
        # rather than re-detecting from kf_ts (which has > 1s natural spacing)
        t0, t1 = filtered_timestamps[0], filtered_timestamps[-1]
        tracking_gaps = [
            TrackingGap(
                start_time=max(g.start_time, t0),
                end_time=min(g.end_time, t1),
                duration=min(g.end_time, t1) - max(g.start_time, t0),
            )
            for g in traj.tracking_gaps
            if g.start_time < t1 and g.end_time > t0
        ]
    else:
        tracking_gaps = detect_tracking_gaps(filtered_timestamps)
    
    return TrajectoryData(
        name=traj.name,
        format=traj.format,
        df=traj.df.iloc[start_idx:end_idx],
        timestamps=filtered_timestamps,
        ate=traj.ate[start_idx:end_idx],
        rpe_trans=traj.rpe_trans[start_idx:end_idx],
        rpe_rot=traj.rpe_rot[start_idx:end_idx] if traj.rpe_rot is not None else None,
        tracking_ok=traj.tracking_ok[start_idx:end_idx] if traj.tracking_ok is not None else None,
        tracking_gaps=tracking_gaps,
        status_is_tracking=traj.status_is_tracking,
    )


def load_gps_data(filepath: Path) -> GPSData:
    """Load GPS data and compute distance metrics."""
    df = pd.read_csv(filepath, comment='#', header=0, 
                     names=['timestamp_ns', 'p_x', 'p_y'])
    
    # If header row exists with the comment, re-read properly
    if df['timestamp_ns'].dtype == object:
        df = pd.read_csv(filepath, skiprows=1, header=None,
                         names=['timestamp_ns', 'p_x', 'p_y'])
    
    timestamps_ns = df['timestamp_ns'].values
    positions = df[['p_x', 'p_y']].values
    
    # Calculate distances between consecutive points
    diffs = np.diff(positions, axis=0)
    segment_distances = np.sqrt(np.sum(diffs**2, axis=1))
    
    # Cumulative distance
    cumulative = np.zeros(len(positions))
    cumulative[1:] = np.cumsum(segment_distances)
    
    total_distance = cumulative[-1]
    
    return GPSData(
        name=filepath.stem,
        timestamps_ns=timestamps_ns,
        positions=positions,
        total_distance=total_distance,
        cumulative_distance=cumulative
    )


def filter_gps_by_percentage(gps: GPSData, start_pct: float, end_pct: float) -> GPSData:
    """Filter GPS data to a percentage range."""
    n = len(gps.timestamps_ns)
    start_idx = int(n * start_pct / 100)
    end_idx = int(n * end_pct / 100)
    
    if end_idx <= start_idx:
        end_idx = start_idx + 1
    if end_idx > n:
        end_idx = n
    
    positions = gps.positions[start_idx:end_idx]
    
    # Recalculate distances for filtered range
    if len(positions) > 1:
        diffs = np.diff(positions, axis=0)
        segment_distances = np.sqrt(np.sum(diffs**2, axis=1))
        cumulative = np.zeros(len(positions))
        cumulative[1:] = np.cumsum(segment_distances)
        total_distance = cumulative[-1]
    else:
        cumulative = np.zeros(len(positions))
        total_distance = 0.0
    
    return GPSData(
        name=gps.name,
        timestamps_ns=gps.timestamps_ns[start_idx:end_idx],
        positions=positions,
        total_distance=total_distance,
        cumulative_distance=cumulative
    )


def compute_metrics(traj: TrajectoryData, gps: GPSData | None) -> MetricsSummary:
    """Compute summary metrics for a trajectory."""
    valid_ate = traj.ate[~np.isnan(traj.ate)]
    valid_rpe = traj.rpe_trans[~np.isnan(traj.rpe_trans)]
    
    duration = traj.timestamps[-1] - traj.timestamps[0] if len(traj.timestamps) > 1 else 0.0
    
    max_ate = float(np.max(valid_ate)) if len(valid_ate) > 0 else 0.0
    final_ate = float(valid_ate[-1]) if len(valid_ate) > 0 else 0.0
    mean_ate = float(np.mean(valid_ate)) if len(valid_ate) > 0 else 0.0
    median_ate = float(np.median(valid_ate)) if len(valid_ate) > 0 else 0.0
    std_ate = float(np.std(valid_ate)) if len(valid_ate) > 0 else 0.0
    
    mean_rpe = float(np.mean(valid_rpe)) if len(valid_rpe) > 0 else 0.0
    max_rpe = float(np.max(valid_rpe)) if len(valid_rpe) > 0 else 0.0
    
    total_distance = None
    drift_pct = None
    drift_per_km = None
    if gps is not None and gps.total_distance > 0:
        total_distance = gps.total_distance
        drift_pct = (max_ate / gps.total_distance) * 100
        drift_per_km = (max_ate / gps.total_distance) * 1000
    
    tracking_lost_count = None
    tracking_lost_pct = None
    if traj.tracking_ok is not None:
        tracking_lost_count = int(np.sum(traj.tracking_ok == 0))
        tracking_lost_pct = (tracking_lost_count / len(traj.tracking_ok)) * 100 if len(traj.tracking_ok) > 0 else 0.0
    
    # Gap-based tracking metrics
    num_tracking_gaps = len(traj.tracking_gaps)
    total_gap_time = sum(gap.duration for gap in traj.tracking_gaps)
    longest_gap = max((gap.duration for gap in traj.tracking_gaps), default=0.0)
    
    # Calculate tracking time percentage.
    # When tracking_status.txt was loaded, use frame-count proportion directly —
    # it now logs every frame so is_tracking==1 frames / total frames is accurate.
    # Fall back to time-gap method for formats without that file.
    if traj.status_is_tracking is not None and len(traj.status_is_tracking) > 0:
        tracking_time_pct = float(np.sum(traj.status_is_tracking == 1) / len(traj.status_is_tracking) * 100)
    elif duration > 0:
        tracking_time_pct = ((duration - total_gap_time) / duration) * 100
        tracking_time_pct = max(0.0, min(100.0, tracking_time_pct))
    else:
        tracking_time_pct = 100.0
    
    return MetricsSummary(
        trajectory_name=traj.name,
        duration_s=duration,
        max_ate=max_ate,
        final_ate=final_ate,
        mean_ate=mean_ate,
        median_ate=median_ate,
        std_ate=std_ate,
        mean_rpe_trans=mean_rpe,
        max_rpe_trans=max_rpe,
        total_distance=total_distance,
        drift_pct=drift_pct,
        drift_per_km=drift_per_km,
        tracking_lost_count=tracking_lost_count,
        tracking_lost_pct=tracking_lost_pct,
        num_tracking_gaps=num_tracking_gaps,
        total_gap_time=total_gap_time,
        tracking_time_pct=tracking_time_pct,
        longest_gap=longest_gap
    )


def add_tracking_gap_regions(fig: go.Figure, trajectories: list[TrajectoryData], 
                             normalize_time: bool, row: int | None = None) -> None:
    """Add shaded regions for tracking gaps to a figure."""
    for i, traj in enumerate(trajectories):
        if not traj.tracking_gaps:
            continue
        
        time_offset = traj.timestamps[0] if normalize_time else 0
        
        for gap in traj.tracking_gaps:
            start = gap.start_time - time_offset
            end = gap.end_time - time_offset
            
            shape_dict = dict(
                type="rect",
                x0=start,
                x1=end,
                y0=0,
                y1=1,
                yref="paper" if row is None else f"y{row} domain",
                fillcolor="rgba(255, 0, 0, 0.15)",
                line=dict(color="rgba(255, 0, 0, 0.3)", width=1),
                layer="below"
            )
            
            if row is not None:
                shape_dict["yref"] = f"y{row} domain"
            
            fig.add_shape(**shape_dict)


def create_ate_plot(trajectories: list[TrajectoryData], normalize_time: bool, 
                    show_gaps: bool = True) -> go.Figure:
    """Create ATE over time plot."""
    fig = go.Figure()
    
    for i, traj in enumerate(trajectories):
        timestamps = traj.timestamps.copy()
        if normalize_time:
            timestamps = timestamps - timestamps[0]
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=traj.ate,
            mode='lines',
            name=traj.name,
            line=dict(color=COLORS[i % len(COLORS)]),
            hovertemplate='Time: %{x:.2f}s<br>ATE: %{y:.4f}m<extra></extra>'
        ))
    
    if show_gaps:
        add_tracking_gap_regions(fig, trajectories, normalize_time)
    
    fig.update_layout(
        title='Absolute Trajectory Error (ATE) Over Time',
        xaxis_title='Time (s)',
        yaxis_title='ATE (m)',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400
    )
    
    return fig


def create_rpe_trans_plot(trajectories: list[TrajectoryData], normalize_time: bool,
                          show_gaps: bool = True) -> go.Figure:
    """Create RPE translation over time plot."""
    fig = go.Figure()
    
    for i, traj in enumerate(trajectories):
        timestamps = traj.timestamps.copy()
        if normalize_time:
            timestamps = timestamps - timestamps[0]
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=traj.rpe_trans,
            mode='lines',
            name=traj.name,
            line=dict(color=COLORS[i % len(COLORS)]),
            hovertemplate='Time: %{x:.2f}s<br>RPE: %{y:.4f}m<extra></extra>'
        ))
    
    if show_gaps:
        add_tracking_gap_regions(fig, trajectories, normalize_time)
    
    fig.update_layout(
        title='Relative Pose Error - Translation Over Time',
        xaxis_title='Time (s)',
        yaxis_title='RPE Translation (m)',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400
    )
    
    return fig


def create_rpe_rot_plot(trajectories: list[TrajectoryData], normalize_time: bool,
                        show_gaps: bool = True) -> go.Figure:
    """Create RPE rotation over time plot (only for keyframe-based format)."""
    fig = go.Figure()
    
    has_data = False
    for i, traj in enumerate(trajectories):
        if traj.rpe_rot is not None:
            has_data = True
            timestamps = traj.timestamps.copy()
            if normalize_time:
                timestamps = timestamps - timestamps[0]
            
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=traj.rpe_rot,
                mode='lines',
                name=traj.name,
                line=dict(color=COLORS[i % len(COLORS)]),
                hovertemplate='Time: %{x:.2f}s<br>RPE Rot: %{y:.4f}°<extra></extra>'
            ))
    
    if not has_data:
        fig.add_annotation(
            text="No rotation data available (tracking-based format)",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14)
        )
    elif show_gaps:
        add_tracking_gap_regions(fig, trajectories, normalize_time)
    
    fig.update_layout(
        title='Relative Pose Error - Rotation Over Time',
        xaxis_title='Time (s)',
        yaxis_title='RPE Rotation (deg)',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400
    )
    
    return fig


def create_tracking_status_plot(trajectories: list[TrajectoryData], normalize_time: bool,
                                show_gaps: bool = True) -> go.Figure:
    """Create tracking status timeline (only for tracking-based format)."""
    fig = go.Figure()
    
    has_data = False
    for i, traj in enumerate(trajectories):
        if traj.tracking_ok is not None:
            has_data = True
            timestamps = traj.timestamps.copy()
            if normalize_time:
                timestamps = timestamps - timestamps[0]
            
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=traj.tracking_ok + i * 0.1,  # Offset for visibility
                mode='lines',
                name=traj.name,
                line=dict(color=COLORS[i % len(COLORS)]),
                fill='tozeroy',
                hovertemplate='Time: %{x:.2f}s<br>Tracking: %{y}<extra></extra>'
            ))
    
    if not has_data:
        fig.add_annotation(
            text="No tracking status available (keyframe-based format)",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14)
        )
    elif show_gaps:
        add_tracking_gap_regions(fig, trajectories, normalize_time)
    
    fig.update_layout(
        title='Tracking Status Over Time',
        xaxis_title='Time (s)',
        yaxis_title='Tracking OK (1=OK, 0=Lost)',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=300
    )
    
    return fig


def create_tracking_gaps_plot(trajectories: list[TrajectoryData], normalize_time: bool) -> go.Figure:
    """Create a dedicated plot showing tracking gap periods."""
    fig = go.Figure()
    
    for i, traj in enumerate(trajectories):
        if not traj.tracking_gaps:
            continue
        
        timestamps = traj.timestamps.copy()
        time_offset = timestamps[0] if normalize_time else 0
        
        # Create a binary tracking signal: 1 = tracking, 0 = gap
        tracking_signal = np.ones(len(timestamps))
        
        for gap in traj.tracking_gaps:
            # Mark the gap period
            gap_mask = (timestamps >= gap.start_time) & (timestamps <= gap.end_time)
            tracking_signal[gap_mask] = 0
        
        display_timestamps = timestamps - time_offset
        
        fig.add_trace(go.Scatter(
            x=display_timestamps,
            y=tracking_signal + i * 1.2,
            mode='lines',
            name=f"{traj.name} ({len(traj.tracking_gaps)} gaps)",
            line=dict(color=COLORS[i % len(COLORS)], width=2),
            fill='tozeroy',
            hovertemplate='Time: %{x:.2f}s<br>Tracking: %{y}<extra></extra>'
        ))
        
        # Add gap annotations
        for j, gap in enumerate(traj.tracking_gaps):
            start = gap.start_time - time_offset
            end = gap.end_time - time_offset
            
            fig.add_shape(
                type="rect",
                x0=start,
                x1=end,
                y0=i * 1.2,
                y1=i * 1.2 + 1,
                fillcolor="rgba(255, 0, 0, 0.3)",
                line=dict(color="red", width=1),
                layer="below"
            )
    
    fig.update_layout(
        title='Tracking Gaps Detection (Red = Tracking Lost, timestamp gap > 1s)',
        xaxis_title='Time (s)',
        yaxis_title='Trajectory',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=300 + len(trajectories) * 50
    )
    
    return fig


def create_combined_comparison_plot(trajectories: list[TrajectoryData], normalize_time: bool,
                                    show_gaps: bool = True) -> go.Figure:
    """Create a combined subplot for ATE and RPE comparison."""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Absolute Trajectory Error (ATE)', 'Relative Pose Error - Translation'),
        vertical_spacing=0.12
    )
    
    for i, traj in enumerate(trajectories):
        timestamps = traj.timestamps.copy()
        if normalize_time:
            timestamps = timestamps - timestamps[0]
        
        color = COLORS[i % len(COLORS)]
        
        fig.add_trace(
            go.Scatter(
                x=timestamps, y=traj.ate,
                mode='lines', name=traj.name,
                line=dict(color=color),
                legendgroup=traj.name,
                hovertemplate='Time: %{x:.2f}s<br>ATE: %{y:.4f}m<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=timestamps, y=traj.rpe_trans,
                mode='lines', name=traj.name,
                line=dict(color=color),
                legendgroup=traj.name,
                showlegend=False,
                hovertemplate='Time: %{x:.2f}s<br>RPE: %{y:.4f}m<extra></extra>'
            ),
            row=2, col=1
        )
    
    # Add gap regions for both subplots
    if show_gaps:
        for traj in trajectories:
            if not traj.tracking_gaps:
                continue
            
            time_offset = traj.timestamps[0] if normalize_time else 0
            
            for gap in traj.tracking_gaps:
                start = gap.start_time - time_offset
                end = gap.end_time - time_offset
                
                # Add to both rows
                for row_idx in [1, 2]:
                    # yref: 'y domain' for row 1, 'y2 domain' for row 2
                    yref = "y domain" if row_idx == 1 else f"y{row_idx} domain"
                    xref = "x" if row_idx == 1 else f"x{row_idx}"
                    
                    fig.add_shape(
                        type="rect",
                        x0=start,
                        x1=end,
                        y0=0,
                        y1=1,
                        yref=yref,
                        xref=xref,
                        fillcolor="rgba(255, 0, 0, 0.15)",
                        line=dict(color="rgba(255, 0, 0, 0.3)", width=1),
                        layer="below"
                    )
    
    fig.update_xaxes(title_text='Time (s)', row=2, col=1)
    fig.update_yaxes(title_text='ATE (m)', row=1, col=1)
    fig.update_yaxes(title_text='RPE (m)', row=2, col=1)
    
    fig.update_layout(
        height=700,
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=1.02)
    )
    
    return fig


def create_gps_trajectory_plot(gps_data: list[GPSData]) -> go.Figure:
    """Create GPS trajectory visualization."""
    fig = go.Figure()
    
    for i, gps in enumerate(gps_data):
        fig.add_trace(go.Scatter(
            x=gps.positions[:, 0],
            y=gps.positions[:, 1],
            mode='lines',
            name=gps.name,
            line=dict(color=COLORS[i % len(COLORS)]),
            hovertemplate='X: %{x:.2f}m<br>Y: %{y:.2f}m<extra></extra>'
        ))
        
        # Mark start and end
        fig.add_trace(go.Scatter(
            x=[gps.positions[0, 0]],
            y=[gps.positions[0, 1]],
            mode='markers',
            name=f'{gps.name} Start',
            marker=dict(color='green', size=12, symbol='circle'),
            showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=[gps.positions[-1, 0]],
            y=[gps.positions[-1, 1]],
            mode='markers',
            name=f'{gps.name} End',
            marker=dict(color='red', size=12, symbol='x'),
            showlegend=False
        ))
    
    fig.update_layout(
        title='GPS Trajectory',
        xaxis_title='X (m)',
        yaxis_title='Y (m)',
        yaxis_scaleanchor='x',
        height=500
    )
    
    return fig


def generate_latex_report(metrics: list[MetricsSummary], gps_data: GPSData | None, 
                          time_range: tuple[float, float]) -> str:
    """Generate a LaTeX report with tables and analysis."""
    
    report = []
    report.append(r"% SLAM Trajectory Comparison Report")
    report.append(r"% Generated on " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    report.append("")
    report.append(r"\section{SLAM Trajectory Error Analysis}")
    report.append("")
    report.append(r"This report presents a comparative analysis of SLAM trajectory errors across multiple algorithm configurations.")
    report.append(f"The analysis covers {time_range[0]:.1f}\\% to {time_range[1]:.1f}\\% of the trajectory timeline.")
    report.append("")
    
    # GPS info
    if gps_data is not None:
        report.append(r"\subsection{Reference Trajectory}")
        report.append(f"GPS reference dataset: \\texttt{{{gps_data.name}}}")
        report.append(f"Total distance covered: {gps_data.total_distance:.2f} m ({gps_data.total_distance/1000:.3f} km)")
        report.append("")
    
    # Main metrics table
    report.append(r"\subsection{Error Metrics Summary}")
    report.append("")
    report.append(r"\begin{table}[htbp]")
    report.append(r"\centering")
    report.append(r"\caption{Absolute Trajectory Error (ATE) Statistics}")
    report.append(r"\label{tab:ate_metrics}")
    
    # Determine columns based on available data
    has_drift = any(m.drift_pct is not None for m in metrics)
    has_tracking = any(m.tracking_lost_count is not None for m in metrics)
    
    # Build column spec with vertical lines
    num_cols = 7  # Base columns
    if has_drift:
        num_cols += 2
    if has_tracking:
        num_cols += 1
    col_spec = "|l|" + "|".join(["r"] * (num_cols - 1)) + "|"
    
    report.append(r"\begin{tabular}{" + col_spec + "}")
    report.append(r"\hline")
    
    header = r"Trajectory & Duration & Max ATE & Final ATE & Mean ATE & Median ATE & Std ATE"
    if has_drift:
        header += r" & Drift (\%) & Drift (m/km)"
    if has_tracking:
        header += r" & Track Lost (\%)"
    header += r" \\ \hline"
    report.append(header)
    
    for m in metrics:
        # Truncate long names
        name = m.trajectory_name[:20] + "..." if len(m.trajectory_name) > 20 else m.trajectory_name
        name = name.replace("_", r"\_")
        
        row = f"{name} & {m.duration_s:.1f}s & {m.max_ate:.4f}m & {m.final_ate:.4f}m & "
        row += f"{m.mean_ate:.4f}m & {m.median_ate:.4f}m & {m.std_ate:.4f}m"
        
        if has_drift:
            if m.drift_pct is not None:
                row += f" & {m.drift_pct:.2f} & {m.drift_per_km:.2f}"
            else:
                row += r" & -- & --"
        
        if has_tracking:
            if m.tracking_lost_pct is not None:
                row += f" & {m.tracking_lost_pct:.1f}"
            else:
                row += r" & --"
        
        row += r" \\ \hline"
        report.append(row)
    
    report.append(r"\end{tabular}")
    report.append(r"\end{table}")
    report.append("")
    
    # RPE table
    report.append(r"\begin{table}[htbp]")
    report.append(r"\centering")
    report.append(r"\caption{Relative Pose Error (RPE) Statistics}")
    report.append(r"\label{tab:rpe_metrics}")
    report.append(r"\begin{tabular}{|l|r|r|}")
    report.append(r"\hline")
    report.append(r"Trajectory & Mean RPE (m) & Max RPE (m) \\ \hline")
    
    for m in metrics:
        name = m.trajectory_name[:25] + "..." if len(m.trajectory_name) > 25 else m.trajectory_name
        name = name.replace("_", r"\_")
        report.append(f"{name} & {m.mean_rpe_trans:.4f} & {m.max_rpe_trans:.4f} \\\\ \\hline")
    
    report.append(r"\end{tabular}")
    report.append(r"\end{table}")
    report.append("")
    
    # Tracking metrics table
    report.append(r"\begin{table}[htbp]")
    report.append(r"\centering")
    report.append(r"\caption{Tracking Continuity Metrics}")
    report.append(r"\label{tab:tracking_metrics}")
    report.append(r"\begin{tabular}{|l|r|r|r|r|}")
    report.append(r"\hline")
    report.append(r"Trajectory & Tracking Time (\%) & Num Gaps & Total Gap Time (s) & Longest Gap (s) \\ \hline")
    
    for m in metrics:
        name = m.trajectory_name[:25] + "..." if len(m.trajectory_name) > 25 else m.trajectory_name
        name = name.replace("_", r"\_")
        report.append(f"{name} & {m.tracking_time_pct:.1f} & {m.num_tracking_gaps} & {m.total_gap_time:.2f} & {m.longest_gap:.2f} \\\\ \\hline")
    
    report.append(r"\end{tabular}")
    report.append(r"\end{table}")
    report.append("")
    
    # Analysis section
    report.append(r"\subsection{Analysis}")
    report.append("")
    
    # Find best performing trajectory
    best_ate = min(metrics, key=lambda m: m.mean_ate)
    best_rpe = min(metrics, key=lambda m: m.mean_rpe_trans)
    best_tracking = max(metrics, key=lambda m: m.tracking_time_pct)
    
    best_ate_name = best_ate.trajectory_name.replace("_", r"\_")
    best_rpe_name = best_rpe.trajectory_name.replace("_", r"\_")
    best_tracking_name = best_tracking.trajectory_name.replace("_", r"\_")
    
    report.append(r"\begin{itemize}")
    report.append(f"  \\item \\textbf{{Best ATE performance:}} \\texttt{{{best_ate_name}}} with mean ATE of {best_ate.mean_ate:.4f} m")
    report.append(f"  \\item \\textbf{{Best RPE performance:}} \\texttt{{{best_rpe_name}}} with mean RPE of {best_rpe.mean_rpe_trans:.4f} m")
    report.append(f"  \\item \\textbf{{Best tracking continuity:}} \\texttt{{{best_tracking_name}}} with {best_tracking.tracking_time_pct:.1f}\\% tracking time")
    
    if has_drift and any(m.drift_pct is not None for m in metrics):
        valid_drift = [m for m in metrics if m.drift_pct is not None]
        best_drift = min(valid_drift, key=lambda m: m.drift_pct)
        worst_drift = max(valid_drift, key=lambda m: m.drift_pct)
        best_drift_name = best_drift.trajectory_name.replace("_", r"\_")
        worst_drift_name = worst_drift.trajectory_name.replace("_", r"\_")
        report.append(f"  \\item \\textbf{{Lowest drift:}} \\texttt{{{best_drift_name}}} at {best_drift.drift_pct:.2f}\\% ({best_drift.drift_per_km:.2f} m/km)")
        report.append(f"  \\item \\textbf{{Highest drift:}} \\texttt{{{worst_drift_name}}} at {worst_drift.drift_pct:.2f}\\% ({worst_drift.drift_per_km:.2f} m/km)")
    
    report.append(r"\end{itemize}")
    report.append("")
    
    # Comparison insights
    if len(metrics) > 1:
        report.append(r"\subsubsection{Comparative Insights}")
        
        ate_range = max(m.max_ate for m in metrics) - min(m.max_ate for m in metrics)
        report.append(f"The maximum ATE varies by {ate_range:.4f} m across the tested configurations, ")
        
        if ate_range < 0.1:
            report.append("indicating relatively consistent performance across all methods.")
        elif ate_range < 0.5:
            report.append("showing moderate variation in localization accuracy.")
        else:
            report.append("revealing significant differences in trajectory estimation quality.")
        
        # Tracking insights
        tracking_range = max(m.tracking_time_pct for m in metrics) - min(m.tracking_time_pct for m in metrics)
        if tracking_range > 5:
            report.append(f"\n\nTracking continuity varies significantly ({tracking_range:.1f}\\% difference), ")
            report.append("suggesting differences in algorithm robustness to challenging conditions.")
    
    return "\n".join(report)


def main():
    st.set_page_config(
        page_title="SLAM Trajectory Comparison",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("SLAM Trajectory Metrics Comparison")
    st.markdown("Compare absolute and relative pose errors across multiple SLAM runs")
    
    # Find data directory
    script_dir = Path(__file__).parent
    data_dir = script_dir / "data"
    gps_dir = script_dir / "gps"
    
    # Get available files
    csv_files = sorted(data_dir.glob("*.csv"))
    gps_files = sorted(gps_dir.glob("*.csv"))
    jsonl_files = sorted(script_dir.rglob("metrics.events.jsonl"))

    # Sidebar for file selection
    with st.sidebar:
        st.header("📁 File Selection")

        st.subheader("Trajectory Files")
        selected_files = []
        custom_names = {}

        for f in csv_files:
            if st.checkbox(f.name, key=f"traj_{f}"):
                selected_files.append(f)
                custom_name = st.text_input(
                    f"Label for {f.name}",
                    value=f.stem,
                    key=f"name_{f}",
                    label_visibility="collapsed",
                    placeholder=f.stem
                )
                custom_names[f] = custom_name if custom_name.strip() else f.stem

        if jsonl_files:
            st.caption("Batch runs (metrics.events.jsonl)")
        for f in jsonl_files:
            # Show as  batch_dir / run_name  so it's clear where it came from
            rel = f.relative_to(script_dir)
            label = str(rel.parent)  # e.g. batch_2026-04-27_12-28-11/p3_jan20
            default_name = f.parent.name
            if st.checkbox(label, key=f"traj_{f}"):
                selected_files.append(f)
                custom_name = st.text_input(
                    f"Label for {label}",
                    value=default_name,
                    key=f"name_{f}",
                    label_visibility="collapsed",
                    placeholder=default_name,
                )
                custom_names[f] = custom_name if custom_name.strip() else default_name
        
        st.divider()
        
        st.subheader("🛰️ GPS Reference Data")
        gps_options = ["None"] + [f.name for f in gps_files]
        selected_gps = st.selectbox("Select GPS dataset", gps_options)
        
        st.divider()
        
        st.subheader("⏱️ Timeline Range")
        st.caption("Limit analysis to a subset of the trajectory")
        time_range = st.slider(
            "Timeline (%)",
            min_value=0.0,
            max_value=100.0,
            value=(0.0, 100.0),
            step=1.0,
            format="%.0f%%"
        )
        
        st.divider()
        
        st.subheader("⚙️ Plot Options")
        normalize_time = st.checkbox("Normalize time (start from 0)", value=True)
        show_tracking_gaps = st.checkbox("Show tracking gaps in plots", value=True)
        show_combined = st.checkbox("Show combined comparison plot", value=True)
        show_individual = st.checkbox("Show individual metric plots", value=True)
        show_gap_plot = st.checkbox("Show tracking gaps timeline", value=True)
        show_tracking = st.checkbox("Show tracking status", value=True)
        show_gps_trajectory = st.checkbox("Show GPS trajectory", value=True)
    
    if not selected_files:
        st.info("👈 Select one or more trajectory files from the sidebar to begin comparison")
        return
    
    # Load data
    trajectories_raw = []
    for f in selected_files:
        try:
            traj = load_any_trajectory(f)
        except Exception as e:
            st.warning(f"Skipped **{f.name}**: {e}")
            continue
        traj.name = custom_names.get(f, f.stem)
        trajectories_raw.append(traj)
    
    if not trajectories_raw:
        st.error("No trajectory files could be loaded. Check the warnings above.")
        return

    # Filter trajectories by time range
    trajectories = [
        filter_trajectory_by_time(traj, time_range[0], time_range[1])
        for traj in trajectories_raw
    ]
    
    # Load and filter GPS data
    gps_data = None
    gps_data_filtered = None
    if selected_gps != "None":
        gps_path = gps_dir / selected_gps
        gps_data = load_gps_data(gps_path)
        gps_data_filtered = filter_gps_by_percentage(gps_data, time_range[0], time_range[1])
    
    # Compute metrics with filtered GPS
    metrics = [compute_metrics(traj, gps_data_filtered) for traj in trajectories]
    
    # Time range info
    if time_range != (0.0, 100.0):
        st.info(f"📊 Analyzing {time_range[0]:.0f}% to {time_range[1]:.0f}% of the timeline")
    
    # Display metrics summary
    st.header("📊 Summary Metrics")
    
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:    
            st.subheader(m.trajectory_name[:25] + "..." if len(m.trajectory_name) > 25 else m.trajectory_name)
            
            st.metric("Duration", f"{m.duration_s:.1f} s")
            st.metric("Max ATE", f"{m.max_ate:.4f} m")
            st.metric("Final ATE", f"{m.final_ate:.4f} m")
            st.metric("Mean ATE", f"{m.mean_ate:.4f} m")
            st.metric("Mean RPE", f"{m.mean_rpe_trans:.4f} m")
            
            if m.drift_pct is not None:
                st.metric("Drift %", f"{m.drift_pct:.2f}%")
                st.metric("Drift per km", f"{m.drift_per_km:.2f} m/km")
            
            # Tracking metrics
            st.metric("Tracking Time", f"{m.tracking_time_pct:.1f}%")
            if m.num_tracking_gaps > 0:
                st.metric("Tracking Gaps", f"{m.num_tracking_gaps} ({m.total_gap_time:.1f}s)")
                st.metric("Longest Gap", f"{m.longest_gap:.2f} s")
            
            if m.tracking_lost_count is not None:
                st.metric("Tracking Lost (flag)", f"{m.tracking_lost_count} ({m.tracking_lost_pct:.1f}%)")
    
    # GPS info
    if gps_data_filtered is not None:
        st.divider()
        st.subheader("🛰️ GPS Reference Data")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("GPS Dataset", gps_data_filtered.name)
        with col2:
            st.metric("Distance (selected)", f"{gps_data_filtered.total_distance:.2f} m")
        with col3:
            st.metric("Distance (km)", f"{gps_data_filtered.total_distance/1000:.3f} km")
        with col4:
            if gps_data is not None:
                st.metric("Total Distance (full)", f"{gps_data.total_distance:.2f} m")
    
    st.divider()
    
    # Plots
    st.header("📈 Time-Series Plots")
    st.caption("🔴 Red shaded regions indicate tracking loss (timestamp gap > 1 second)")
    
    if show_combined:
        st.plotly_chart(
            create_combined_comparison_plot(trajectories, normalize_time, show_tracking_gaps),
            width="stretch"
        )
    
    if show_individual:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                create_ate_plot(trajectories, normalize_time, show_tracking_gaps),
                width="stretch"
            )
        with col2:
            st.plotly_chart(
                create_rpe_trans_plot(trajectories, normalize_time, show_tracking_gaps),
                width="stretch"
            )
        
        # RPE rotation plot (if any trajectory has it)
        if any(traj.rpe_rot is not None for traj in trajectories):
            st.plotly_chart(
                create_rpe_rot_plot(trajectories, normalize_time, show_tracking_gaps),
                width="stretch"
            )
    
    if show_gap_plot and any(traj.tracking_gaps for traj in trajectories):
        st.plotly_chart(
            create_tracking_gaps_plot(trajectories, normalize_time),
            width="stretch"
        )
    
    if show_tracking and any(traj.tracking_ok is not None for traj in trajectories):
        st.plotly_chart(
            create_tracking_status_plot(trajectories, normalize_time, show_tracking_gaps),
            width="stretch"
        )
    
    if show_gps_trajectory and gps_data_filtered is not None:
        st.divider()
        st.header("🗺️ GPS Trajectory")
        st.plotly_chart(
            create_gps_trajectory_plot([gps_data_filtered]),
            width="stretch"
        )
    
    # Detailed metrics table
    st.divider()    
    st.header("📋 Detailed Metrics Table")
    
    table_data = []
    for m in metrics:
        row = {
            "Trajectory": m.trajectory_name,
            "Duration (s)": f"{m.duration_s:.1f}",
            "Max ATE (m)": f"{m.max_ate:.4f}",
            "Final ATE (m)": f"{m.final_ate:.4f}",
            "Mean ATE (m)": f"{m.mean_ate:.4f}",
            "Median ATE (m)": f"{m.median_ate:.4f}",
            "Std ATE (m)": f"{m.std_ate:.4f}",
            "Mean RPE (m)": f"{m.mean_rpe_trans:.4f}",
            "Max RPE (m)": f"{m.max_rpe_trans:.4f}",
            "Tracking Time (%)": f"{m.tracking_time_pct:.1f}",
            "Num Gaps": f"{m.num_tracking_gaps}",
            "Total Gap Time (s)": f"{m.total_gap_time:.2f}",
            "Longest Gap (s)": f"{m.longest_gap:.2f}",
        }
        if m.total_distance is not None:
            row["Distance (m)"] = f"{m.total_distance:.2f}"
        if m.drift_pct is not None:
            row["Drift (%)"] = f"{m.drift_pct:.2f}"
            row["Drift (m/km)"] = f"{m.drift_per_km:.2f}"
        if m.tracking_lost_count is not None:
            row["Tracking Lost"] = f"{m.tracking_lost_count}"
            row["Tracking Lost (%)"] = f"{m.tracking_lost_pct:.1f}"
        table_data.append(row)
    
    st.dataframe(pd.DataFrame(table_data), width="stretch")
    
    # Report generation
    st.divider()
    st.header("📄 Report Generation")
    
    if st.button("Generate LaTeX Report", type="primary"):
        latex_report = generate_latex_report(metrics, gps_data_filtered, time_range)
        
        st.subheader("LaTeX Report")
        st.code(latex_report, language="latex")
        
        # Download button
        st.download_button(
            label="📥 Download LaTeX Report",
            data=latex_report,
            file_name="slam_trajectory_report.tex",
            mime="text/x-tex"
        )


if __name__ == "__main__":
    main()
