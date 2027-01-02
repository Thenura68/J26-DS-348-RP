"""C1 → C3 integration: a thin layer over Component 1's spike exports (MODMA, real EEG).

C1 encodes each subject's WHOLE recording with thresholds learned from that subject's own first 20%
(no labels, no fold), saves it as ``outputs/c1/spikes/<id>.npz`` and loads it again with
``c1_encoding.handover.load_exported_spikes`` → ``RecordingSpikes``:
    .spikes                [N_windows, T, 256] float32 in {0, 1}, windows in time order
    .n_calibration_windows windows [:n] = first 20%, [n:] = last 80%
This module never reads the ``.npz`` files itself; it only calls C1's loader. It adds what C3
needs on top: labels from the preprocessing manifest, the shared folds, consistency checks between
subjects, and an API that keeps every fold's test labels out of reach of anything used for
training ("leakage impossible by construction"):

    RealSpikeData            all subjects: ids, shapes, folds; ``load(id)`` one subject at a time
      .fold(repeat, fold) →  Fold
        .training_spikes(ids)  → SpikeWindowStore   training subjects only, whole recording,
                                                    no labels
        .training_labels(ids)  → {id: class}        training subjects only; a test id raises
        .held_out(id)          → HeldOutSubject     test subjects only; spikes, NO label attribute

Rules this follows (C1's usage note §4, interface contract "Validation folds"):
- Training subjects: the whole recording may be used, with labels.
- Test subjects: ``calibration`` (first 20%) may only be used WITHOUT labels (Milestone 4's
  firing-rate calibration); ``evaluation`` (last 80%) only for scoring. A test subject's label is
  not returned by any of the objects above.
- Labels come from ``manifest.json`` (``severity_target``), never from the window data.

Paths: C1's own defaults (``handover.SPIKE_DIR`` and ``handover.PREPROCESSED_DIR``, both built from
``common.paths``, i.e. ``SNN_OUTPUT_ROOT`` / ``SNN_DATA_ROOT``). Never hard-coded. C1 is imported
lazily, so ``import snn_depression.c3_adapter`` stays as light as before.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch
from torch import Tensor

from ..common.contracts import check_spike_train

MANIFEST_FILE = "manifest.json"
FOLDS_FILE = "folds.json"
SPIKES_MANIFEST_FILE = "spikes_manifest.json"


def _read_json(path: Path, what: str) -> dict:
    """Read a JSON file; if it is missing, say which file to get from C1 and where it goes."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{what} not found: {path}. Get it from C1 (Rathnayake, branch Encoding) and put it in "
            f"{path.parent} (or point SNN_DATA_ROOT / SNN_OUTPUT_ROOT at the folder that has it)."
        )
    return json.loads(path.read_text(encoding="utf-8"))


class SpikeWindowStore:
    """Spike windows of several subjects, kept compactly as uint8 [N, T, C_spk] (decision a).

    Spikes are 0/1, so uint8 is lossless and 4× smaller than float32: the training subjects of one
    fold (≈ 6,000 windows of [500, 256]) take ≈ 0.77 GB instead of ≈ 3.1 GB, which fits on an 8 GB
    laptop. ``batch(idx)`` returns float32 windows, exactly the values C1's loader gave.
    ``window_subject_ids`` names the subject of every window (used by the leakage tests).
    The store holds no labels.
    """

    def __init__(self, spikes: Tensor, window_subject_ids: Sequence[str]):
        if spikes.dtype != torch.uint8 or spikes.ndim != 3:
            raise ValueError(
                f"store needs uint8 [N, T, C], got {spikes.dtype} {tuple(spikes.shape)}"
            )
        if len(window_subject_ids) != spikes.shape[0]:
            raise ValueError(
                f"{len(window_subject_ids)} subject ids for {spikes.shape[0]} windows"
            )
        if spikes.numel() and int(spikes.max()) > 1:
            raise ValueError("store spikes must be 0 or 1")
        self._spikes = spikes
        self.window_subject_ids = tuple(str(s) for s in window_subject_ids)

    @classmethod
    def from_tensors(cls, items: Iterable[tuple[str, Tensor]]) -> "SpikeWindowStore":
        """(subject_id, float32 spikes [N_i, T, C]) pairs → store (small data and tests)."""
        parts, ids = [], []
        for subject_id, spikes in items:
            check_spike_train(spikes)
            parts.append(spikes.to(torch.uint8))
            ids += [str(subject_id)] * spikes.shape[0]
        if not parts:
            raise ValueError("no subjects given")
        return cls(torch.cat(parts), ids)

    @classmethod
    def from_subjects(cls, data: "RealSpikeData", subject_ids: Sequence[str]) -> "SpikeWindowStore":
        """Load subjects one at a time into one preallocated uint8 buffer.

        Peak memory ≈ the store plus ONE subject as float32 (C1's loader returns float32), never
        all subjects as float32 at once.
        """
        subject_ids = [str(s) for s in subject_ids]
        if not subject_ids:
            raise ValueError("no subjects given")
        counts = [data.n_windows(s) for s in subject_ids]
        buffer = torch.empty((sum(counts), data.n_steps, data.n_channels), dtype=torch.uint8)
        position, window_ids = 0, []
        for subject_id, count in zip(subject_ids, counts):
            recording = data.load(subject_id)  # checked against the manifest and the contract
            buffer[position : position + count] = recording.spikes.to(torch.uint8)
            window_ids += [subject_id] * count
            position += count
            del recording
        return cls(buffer, window_ids)

    @property
    def n_windows(self) -> int:
        return self._spikes.shape[0]

    @property
    def n_steps(self) -> int:
        return self._spikes.shape[1]

    @property
    def n_channels(self) -> int:
        return self._spikes.shape[2]

    @property
    def subjects(self) -> tuple[str, ...]:
        """Distinct subject ids, in the order they were added."""
        return tuple(dict.fromkeys(self.window_subject_ids))

    @property
    def nbytes(self) -> int:
        return self._spikes.numel() * self._spikes.element_size()

    def __len__(self) -> int:
        return self.n_windows

    def batch(self, idx) -> Tensor:
        """Windows ``idx`` (index tensor, list or slice) as float32 spikes [len(idx), T, C_spk]."""
        return self._spikes[idx].to(torch.float32)


@dataclass(frozen=True)
class HeldOutSubject:
    """A TEST subject of a fold: spikes only. There is deliberately no label attribute.

    calibration [N_cal, T, C_spk]   first 20%: label-free use only (Milestone 4 calibration)
    evaluation  [N_eval, T, C_spk]  last 80%: scoring only
    """

    subject_id: str
    calibration: Tensor
    evaluation: Tensor


class Fold:
    """One fold of the shared ``folds.json``, with leakage-safe access to its subjects.

    It is built with the labels of its TRAINING subjects only, so it cannot return a test subject's
    label: ``training_labels`` and ``training_spikes`` raise for a test id, and ``held_out`` raises
    for a training id and returns spikes without a label.
    """

    def __init__(
        self,
        data: "RealSpikeData",
        repeat: int,
        fold: int,
        train_subject_ids: Sequence[str],
        test_subject_ids: Sequence[str],
        train_labels: Mapping[str, int],
    ):
        self.repeat, self.fold = int(repeat), int(fold)
        self.train_subject_ids = tuple(sorted(str(s) for s in train_subject_ids))
        self.test_subject_ids = tuple(sorted(str(s) for s in test_subject_ids))
        overlap = set(self.train_subject_ids) & set(self.test_subject_ids)
        if overlap:
            raise ValueError(f"{self.name}: subjects in both train and test: {sorted(overlap)}")
        if set(train_labels) != set(self.train_subject_ids):
            raise ValueError(f"{self.name}: labels must be given for the training subjects only")
        self._data = data
        self._train_labels = MappingProxyType(dict(train_labels))

    @property
    def name(self) -> str:
        return f"repeat {self.repeat} fold {self.fold}"

    def _training_ids(self, subject_ids: Sequence[str] | None) -> list[str]:
        ids = list(self.train_subject_ids) if subject_ids is None else [str(s) for s in subject_ids]
        not_training = [s for s in ids if s not in self._train_labels]
        if not_training:
            raise ValueError(
                f"{self.name}: {not_training} are not training subjects of this fold; only "
                "training subjects may be used for fitting or training"
            )
        return ids

    def training_labels(self, subject_ids: Sequence[str] | None = None) -> dict[str, int]:
        """Class per TRAINING subject (all of them by default). A test subject id raises."""
        return {s: self._train_labels[s] for s in self._training_ids(subject_ids)}

    def training_spikes(self, subject_ids: Sequence[str] | None = None) -> SpikeWindowStore:
        """Whole recordings of TRAINING subjects (all by default) as a uint8 store, no labels."""
        return SpikeWindowStore.from_subjects(self._data, self._training_ids(subject_ids))

    def held_out(self, subject_id: str) -> HeldOutSubject:
        """A TEST subject's calibration (first 20%) and evaluation (last 80%) spikes, no label."""
        subject_id = str(subject_id)
        if subject_id not in self.test_subject_ids:
            raise ValueError(f"{self.name}: {subject_id} is not a test subject of this fold")
        recording = self._data.load(subject_id)
        return HeldOutSubject(subject_id, recording.calibration, recording.evaluation)


class RealSpikeData:
    """All of C1's exported subjects: metadata, consistency checks, folds and one-subject loading.

    Reads three files written by C1 and the shared preprocessing:
        <preprocessed_dir>/manifest.json    per subject: label (``label_key``), group, window counts
        <preprocessed_dir>/folds.json       shared subject-wise folds (stratified 5-fold × 5)
        <spike_dir>/spikes_manifest.json    per subject: export shape, boundary, encoder
    and checks that both manifests list the same subjects with the same labels and boundaries, and
    that every subject was exported with the same T, C_spk and encoder.
    """

    def __init__(
        self,
        spike_dir: Path | None = None,
        preprocessed_dir: Path | None = None,
        label_key: str = "severity_target",
    ):
        if spike_dir is None or preprocessed_dir is None:
            from ..c1_encoding import handover  # lazy: C1 pulls in scipy

            spike_dir = handover.SPIKE_DIR if spike_dir is None else spike_dir
            if preprocessed_dir is None:
                preprocessed_dir = handover.PREPROCESSED_DIR
        self.spike_dir = Path(spike_dir)
        self.preprocessed_dir = Path(preprocessed_dir)
        self.label_key = label_key

        manifest = _read_json(
            self.preprocessed_dir / MANIFEST_FILE, "Preprocessing manifest (manifest.json)"
        )
        spikes_manifest = _read_json(
            self.spike_dir / SPIKES_MANIFEST_FILE, "C1 spike-export manifest (spikes_manifest.json)"
        )
        folds = _read_json(self.preprocessed_dir / FOLDS_FILE, "Shared folds (folds.json)")

        rows = self._by_id(manifest["subjects"], MANIFEST_FILE)
        exports = self._by_id(spikes_manifest["subjects"], SPIKES_MANIFEST_FILE)
        if set(rows) != set(exports):
            raise ValueError(
                f"{MANIFEST_FILE} and {SPIKES_MANIFEST_FILE} list different subjects: only in the "
                f"manifest {sorted(set(rows) - set(exports))}, only in the spike export "
                f"{sorted(set(exports) - set(rows))}"
            )
        self._labels: dict[str, int] = {}
        self._n_windows: dict[str, int] = {}
        self._n_calibration: dict[str, int] = {}
        for subject_id in sorted(rows):
            row, export = rows[subject_id], exports[subject_id]
            n_cal, n_eval = int(row["n_calibration_windows"]), int(row["n_evaluation_windows"])
            if n_cal < 1 or n_eval < 1:
                raise ValueError(
                    f"{subject_id}: empty calibration or evaluation part ({n_cal}/{n_eval})"
                )
            declared = (int(export["n_calibration_windows"]), int(export["n_evaluation_windows"]))
            if declared != (n_cal, n_eval) or int(export["shape"][0]) != n_cal + n_eval:
                raise ValueError(
                    f"{subject_id}: calibration/evaluation windows differ between {MANIFEST_FILE} "
                    f"({n_cal}/{n_eval}) and {SPIKES_MANIFEST_FILE} ({declared[0]}/{declared[1]}, "
                    f"shape {export['shape']})"
                )
            label = int(row[label_key])
            if label_key in export and int(export[label_key]) != label:
                raise ValueError(
                    f"{subject_id}: {label_key} is {label} in {MANIFEST_FILE} but "
                    f"{export[label_key]} in {SPIKES_MANIFEST_FILE}"
                )
            self._labels[subject_id] = label
            self._n_windows[subject_id] = n_cal + n_eval
            self._n_calibration[subject_id] = n_cal

        formats = Counter(
            (int(e["shape"][1]), int(e["shape"][2]), str(e.get("encoder")))
            for e in exports.values()
        )
        if len(formats) != 1:
            raise ValueError(
                f"subjects were exported with different (T, C_spk, encoder): {dict(formats)}; "
                "every subject must have the same window length, channels and encoder"
            )
        (self.n_steps, self.n_channels, self.encoder), = formats
        self._folds = [self._make_fold(f) for f in folds["folds"]]
        self.fold_strategy = str(folds.get("strategy"))

    @staticmethod
    def _by_id(subjects: list[dict], source: str) -> dict[str, dict]:
        rows = {str(s["subject_id"]): s for s in subjects}
        if len(rows) != len(subjects):
            raise ValueError(f"{source}: duplicate subject ids")
        return rows

    def _make_fold(self, fold: Mapping) -> Fold:
        train = [str(s) for s in fold["train_subject_ids"]]
        test = [str(s) for s in fold["test_subject_ids"]]
        unknown = sorted(set(train + test) - set(self._labels))
        if unknown:
            raise ValueError(f"{FOLDS_FILE}: unknown subjects {unknown}")
        return Fold(
            self, fold["repeat"], fold["fold"], train, test, {s: self._labels[s] for s in train}
        )

    # --- metadata (no per-subject labels) ---------------------------------------------------------
    @property
    def subject_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._labels))

    @property
    def class_counts(self) -> dict[int, int]:
        """Subjects per class (aggregate only)."""
        return dict(sorted(Counter(self._labels.values()).items()))

    def n_windows(self, subject_id: str) -> int:
        return self._n_windows[self._known(subject_id)]

    def n_calibration_windows(self, subject_id: str) -> int:
        return self._n_calibration[self._known(subject_id)]

    def _known(self, subject_id: str) -> str:
        subject_id = str(subject_id)
        if subject_id not in self._labels:
            raise KeyError(f"unknown subject {subject_id!r} (not in {MANIFEST_FILE})")
        return subject_id

    def folds(self) -> list[Fold]:
        return list(self._folds)

    def fold(self, repeat: int, fold: int) -> Fold:
        for f in self._folds:
            if (f.repeat, f.fold) == (int(repeat), int(fold)):
                return f
        raise KeyError(f"no repeat {repeat} fold {fold} in {FOLDS_FILE}")

    def subjects_of_class(self, label: int, among: Iterable[str] | None = None) -> list[str]:
        """Sorted ids of the subjects of one class, for FIXED SELECTION RULES ONLY.

        This is study design (like the class-stratified folds, which also use every subject's
        label), e.g. "the first test subject of class 2" for the smoke test. Never pass its result
        into anything that fits or trains: use ``Fold.training_labels`` for training labels.
        """
        pool = self.subject_ids if among is None else [self._known(s) for s in among]
        return sorted(s for s in pool if self._labels[s] == int(label))

    # --- spikes ----------------------------------------------------------------------------------
    def load(self, subject_id: str):
        """One subject's whole recording via C1's ``load_exported_spikes`` → ``RecordingSpikes``.

        Checked here: the shape and the calibration boundary match the manifests, T, C_spk and the
        encoder are the same as for every other subject, and the spikes pass ``check_spike_train``
        (float32, finite, 0/1).
        """
        from ..c1_encoding.handover import load_exported_spikes  # lazy: C1 pulls in scipy

        subject_id = self._known(subject_id)
        recording = load_exported_spikes(subject_id, self.spike_dir)
        n, steps, channels = recording.spikes.shape
        if (steps, channels) != (self.n_steps, self.n_channels):
            raise ValueError(
                f"{subject_id}: spikes are [{n}, {steps}, {channels}] but every subject must be "
                f"[N, {self.n_steps}, {self.n_channels}] (T, C_spk from {SPIKES_MANIFEST_FILE})"
            )
        if n != self._n_windows[subject_id]:
            raise ValueError(
                f"{subject_id}: {n} windows in the export, {self._n_windows[subject_id]} in "
                f"{MANIFEST_FILE}"
            )
        if recording.n_calibration_windows != self._n_calibration[subject_id]:
            raise ValueError(
                f"{subject_id}: calibration boundary {recording.n_calibration_windows} in the "
                f"export, {self._n_calibration[subject_id]} in {MANIFEST_FILE}"
            )
        if recording.encoder != self.encoder:
            raise ValueError(
                f"{subject_id}: encoder {recording.encoder!r}, expected {self.encoder!r}"
            )
        check_spike_train(recording.spikes, n_channels=self.n_channels)
        return recording
