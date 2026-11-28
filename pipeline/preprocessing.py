import os
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
from tslearn.preprocessing import TimeSeriesResampler


ALL_POINTS = list(range(21))
ALL_AXES = ("x", "y", "z")

# Top-K landmarks ranked by temporal 3D standard deviation in Normalized (0-9) coordinates (Notebook 03)
TOP_5_NORM_POINTS = [4, 8, 7, 6, 12]
TOP_10_NORM_POINTS = [4, 8, 7, 6, 12, 11, 10, 16, 3, 15]

# Hybrid point subsets: Point 0 (raw wrist trajectory) + Normalized (0-9) landmarks
POINTS_21 = [0] + list(range(1, 21))          # 21 points: Point 0 (raw) + 20 points (normalized 0-9)
POINTS_11 = [0] + TOP_10_NORM_POINTS          # 11 points: Point 0 (raw) + Top-10 (normalized 0-9)
POINTS_6 = [0] + TOP_5_NORM_POINTS            # 6 points:  Point 0 (raw) + Top-5 (normalized 0-9)

HYBRID_POINT_SUBSETS: Dict[int, List[int]] = {
    21: POINTS_21,
    11: POINTS_11,
    6: POINTS_6,
}


def extract_subject_id(video_path_or_name: str) -> str:
    """
    Extracts the subject/volunteer identifier from the video filename
    (e.g., '01_01_01_01.mp4' -> '01').
    """
    basename = os.path.basename(str(video_path_or_name))
    return basename.split("_")[0]


def load_base_dataset(npz_path: str) -> Dict[str, object]:
    """
    Loads a base multiclass dataset (.npz) and returns both the original Train/Test splits
    and the unified 491-video collection ('X_all', 'y_all', 'groups_all', 'videos_all', 'splits_all').
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Dataset file not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    X_train = [np.asarray(seq, dtype="float32") for seq in data["X_train"]]
    y_train = np.asarray(data["y_train"], dtype="int64")
    paths_train = [str(p) for p in data["paths_train"]]

    X_test = [np.asarray(seq, dtype="float32") for seq in data["X_test"]]
    y_test = np.asarray(data["y_test"], dtype="int64")
    paths_test = [str(p) for p in data["paths_test"]]

    feature_cols = [str(c) for c in data["feature_cols"]]
    label_names = [str(n) for n in data["label_names"]]
    points = [int(p) for p in data["points"]]

    # Unified 491 videos (411 Train + 80 Test)
    X_all = X_train + X_test
    y_all = np.concatenate([y_train, y_test], axis=0)
    paths_all = paths_train + paths_test
    videos_all = np.array([os.path.basename(p) for p in paths_all])
    groups_all = np.array([extract_subject_id(p) for p in paths_all])
    splits_all = np.array(["Train"] * len(X_train) + ["Test"] * len(X_test))

    return {
        "X_all": X_all,
        "y_all": y_all,
        "videos_all": videos_all,
        "groups_all": groups_all,
        "splits_all": splits_all,
        "paths_all": paths_all,
        "X_train": X_train,
        "y_train": y_train,
        "paths_train": paths_train,
        "X_test": X_test,
        "y_test": y_test,
        "paths_test": paths_test,
        "feature_cols": feature_cols,
        "label_names": label_names,
        "points": points,
    }


def get_feature_indices(
    points: Optional[Sequence[int]] = None,
    axes: Sequence[str] = ALL_AXES,
) -> List[int]:
    """
    Returns the column indices (out of 63) corresponding to the selected hand keypoints
    (0..20) and coordinate axes ('x', 'y', 'z').
    """
    selected_points = ALL_POINTS if points is None else list(points)
    axis_offset = {"x": 0, "y": 1, "z": 2}
    indices = []
    for p in selected_points:
        for ax in axes:
            ax_lower = ax.lower()
            if ax_lower not in axis_offset:
                raise ValueError(f"Invalid axis '{ax}'. Expected subset of ('x', 'y', 'z').")
            indices.append(int(p) * 3 + axis_offset[ax_lower])
    return indices


def filter_sequences_features(
    sequences: Sequence[np.ndarray],
    points: Optional[Sequence[int]] = None,
    axes: Sequence[str] = ALL_AXES,
) -> List[np.ndarray]:
    """
    Filters a list of variable-length sequences (frames_i, 63 or 126) to keep only
    the specified keypoints and coordinate axes. For 126-feature combined sequences
    (63 raw + 63 normalized), applies the selection symmetrically to both halves.
    """
    idx = get_feature_indices(points=points, axes=axes)
    if len(sequences) > 0 and sequences[0].shape[1] == 126:
        idx = idx + [i + 63 for i in idx]
    return [np.asarray(seq[:, idx], dtype="float32") for seq in sequences]


def combine_raw_and_normalized(
    X_raw: Sequence[np.ndarray],
    X_norm: Sequence[np.ndarray],
) -> List[np.ndarray]:
    """
    Concatenates raw and spatially normalized landmark sequences in memory along
    the feature axis, producing sequences of shape (frames_i, F_raw + F_norm).
    """
    if len(X_raw) != len(X_norm):
        raise ValueError(
            f"Sequence count mismatch: X_raw has {len(X_raw)} videos, "
            f"X_norm has {len(X_norm)} videos."
        )

    combined: List[np.ndarray] = []
    for i, (seq_r, seq_n) in enumerate(zip(X_raw, X_norm)):
        if len(seq_r) != len(seq_n):
            raise ValueError(
                f"Frame length mismatch at video index {i}: "
                f"raw={len(seq_r)} vs normalized={len(seq_n)}."
            )
        combined.append(np.concatenate([seq_r, seq_n], axis=1).astype("float32"))
    return combined


def build_hybrid_wrist_raw_sequences(
    X_raw: Sequence[np.ndarray],
    X_norm: Sequence[np.ndarray],
) -> List[np.ndarray]:
    """
    Builds a 21-landmark hybrid representation where:
    - Landmark 0 (Wrist, columns 0..2: x_0, y_0, z_0) uses RAW coordinates from X_raw.
    - Landmarks 1..20 (columns 3..62) use NORMALIZED (0-9) coordinates from X_norm.
    """
    if len(X_raw) != len(X_norm):
        raise ValueError(
            f"Sequence count mismatch: X_raw has {len(X_raw)} videos, "
            f"X_norm has {len(X_norm)} videos."
        )

    hybrid: List[np.ndarray] = []
    for i, (seq_r, seq_n) in enumerate(zip(X_raw, X_norm)):
        if len(seq_r) != len(seq_n):
            raise ValueError(
                f"Frame length mismatch at video index {i}: "
                f"raw={len(seq_r)} vs normalized={len(seq_n)}."
            )
        seq_h = np.array(seq_n, dtype="float32", copy=True)
        seq_h[:, 0:3] = seq_r[:, 0:3]
        hybrid.append(seq_h)
    return hybrid


def load_dataset_by_mode(
    data_dir: str,
    mode: str = "raw",
    points: Optional[Sequence[int]] = None,
    axes: Sequence[str] = ALL_AXES,
) -> Dict[str, object]:
    """
    Loads the multiclass dataset in one of four feature representation modes:
    - 'raw':        data/dataset_multiclasse.npz (63 features/frame)
    - 'normalized': data/dataset_multiclasse_normalized.npz (63 features/frame)
    - 'combined':   in-memory concatenation of raw + normalized (126 features/frame)
    - 'hybrid':     Point 0 (Wrist) from 'raw' + Points 1..20 from 'normalized' (0-9) (63 features/frame)

    Optionally filters keypoints ('points') and coordinate axes ('axes').
    """
    valid_modes = ("raw", "normalized", "combined", "hybrid")
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Expected one of {valid_modes}.")

    raw_path = os.path.join(data_dir, "dataset_multiclasse.npz")
    norm_path = os.path.join(data_dir, "dataset_multiclasse_normalized.npz")

    if mode == "raw":
        ds = load_base_dataset(raw_path)
        X_train, X_test = ds["X_train"], ds["X_test"]
        feat_cols = ds["feature_cols"]
    elif mode == "normalized":
        ds = load_base_dataset(norm_path)
        X_train, X_test = ds["X_train"], ds["X_test"]
        feat_cols = [f"norm_{c}" for c in ds["feature_cols"]]
    elif mode == "hybrid":
        ds_raw = load_base_dataset(raw_path)
        ds_norm = load_base_dataset(norm_path)
        ds = ds_raw
        X_train = build_hybrid_wrist_raw_sequences(ds_raw["X_train"], ds_norm["X_train"])
        X_test = build_hybrid_wrist_raw_sequences(ds_raw["X_test"], ds_norm["X_test"])
        feat_cols = [f"raw_{c}" for c in ds_raw["feature_cols"][:3]] + [
            f"norm_{c}" for c in ds_norm["feature_cols"][3:]
        ]
    else:
        ds_raw = load_base_dataset(raw_path)
        ds_norm = load_base_dataset(norm_path)
        ds = ds_raw
        X_train = combine_raw_and_normalized(ds_raw["X_train"], ds_norm["X_train"])
        X_test = combine_raw_and_normalized(ds_raw["X_test"], ds_norm["X_test"])
        feat_cols = [f"raw_{c}" for c in ds_raw["feature_cols"]] + [
            f"norm_{c}" for c in ds_norm["feature_cols"]
        ]

    selected_points = ALL_POINTS if points is None else [int(p) for p in points]
    if points is not None or tuple(axes) != ALL_AXES:
        idx = get_feature_indices(points=selected_points, axes=axes)
        if mode == "combined":
            idx = idx + [i + 63 for i in idx]
        X_train = [np.asarray(seq[:, idx], dtype="float32") for seq in X_train]
        X_test = [np.asarray(seq[:, idx], dtype="float32") for seq in X_test]
        feat_cols = [feat_cols[i] for i in idx]

    ds["X_train"] = X_train
    ds["X_test"] = X_test
    ds["X_all"] = X_train + X_test
    ds["feature_cols"] = feat_cols
    ds["points"] = selected_points
    ds["mode"] = mode
    return ds


def resample_temporal_windows(
    sequences: Sequence[np.ndarray],
    window_sizes: Union[Iterable[int], np.ndarray],
    points: Optional[Sequence[int]] = None,
    axes: Sequence[str] = ALL_AXES,
) -> Dict[int, np.ndarray]:
    """
    Resamples all video sequences (e.g., 491 videos) for each target window size 'w'
    provided in 'window_sizes' (e.g., [10, 30, 50, 75, 100]).

    Parameters
    ----------
    sequences : Sequence[np.ndarray]
        List of variable-length sequences, each of shape (frames_i, num_features).
    window_sizes : Iterable[int] or np.ndarray
        Array or list of target frame counts (e.g., [10, 30, 50, 75, 100]).
    points : Sequence[int], optional
        Subset of hand landmark indices (0..20). Defaults to all 21 points.
    axes : Sequence[str], optional
        Coordinate axes to keep ('x', 'y', 'z'). Defaults to ('x', 'y', 'z').

    Returns
    -------
    Dict[int, np.ndarray]
        Dictionary mapping each window size 'w' to a float32 array of shape
        (num_videos, w, selected_features) — e.g., (491, w, 63).
    """
    if isinstance(window_sizes, (int, np.integer)):
        window_sizes = [int(window_sizes)]
    else:
        window_sizes = [int(w) for w in window_sizes]

    if points is not None or tuple(axes) != ALL_AXES:
        sequences_to_process = filter_sequences_features(sequences, points=points, axes=axes)
    else:
        sequences_to_process = [np.asarray(seq, dtype="float32") for seq in sequences]

    resampled_by_window: Dict[int, np.ndarray] = {}
    for w in window_sizes:
        if w <= 0:
            raise ValueError(f"Window size must be a positive integer, got {w}.")
        resampler = TimeSeriesResampler(sz=w)
        X_res = resampler.fit_transform(sequences_to_process).astype("float32")
        resampled_by_window[w] = X_res

    return resampled_by_window


def pad_temporal_sequences(
    sequences: Sequence[np.ndarray],
    max_len: Optional[int] = None,
    points: Optional[Sequence[int]] = None,
    axes: Sequence[str] = ALL_AXES,
) -> np.ndarray:
    """
    Applies post-zero padding to variable-length sequences up to 'max_len' frames
    (defaults to the longest sequence in 'sequences', e.g., 833 frames).
    Returns a float32 array of shape (num_videos, max_len, selected_features).
    """
    if points is not None or tuple(axes) != ALL_AXES:
        sequences_to_process = filter_sequences_features(sequences, points=points, axes=axes)
    else:
        sequences_to_process = [np.asarray(seq, dtype="float32") for seq in sequences]

    if max_len is None:
        max_len = max(len(seq) for seq in sequences_to_process)

    num_videos = len(sequences_to_process)
    num_features = sequences_to_process[0].shape[1]
    padded = np.zeros((num_videos, max_len, num_features), dtype="float32")

    for i, seq in enumerate(sequences_to_process):
        length = min(len(seq), max_len)
        padded[i, :length, :] = seq[:length, :]

    return padded
