"""Timed, paired E6 candidate fits. The caller owns the study freeze and run order.

Use the same instance dictionary, or restore its saved calibration_s, across
separately timed policies and references. Only this scalar is reused. The
transferable calibration window is an inclusive disposable identity fit with
ten updates (tensor and optimizer setup included). Using its full duration as
tau preserves the budget on restart with a single stored scalar.

A non-development stage is the caller's authorization to unseal test labels.
Checkpoints and selection use only training and validation information. Scores
and relative loss changes are fractions. There are no cross-policy fit caches.
The clock checks deadlines between operations. Synchronized forward costs are
split into encoder and propagation phases, with backpropagation in optimization.
"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    import psutil
except ImportError:
    psutil = None


CHEBYSHEV = {"cheb2": 2, "cheb4": 4, "cheb8": 8}
CANDIDATES = ("identity", "heat1", "heat3", *CHEBYSHEV)
PILOT_MODES = ("search", "pilot", "enhanced", "no_local")
PILOT_UPDATES = 10
MAX_UPDATES = 200
BUDGET_MULTIPLIER = 30.0
SCORE_FRACTION = 0.10


def _heat_weights(scale):
    powers = tuple(scale**k / math.factorial(k) for k in range(9))
    return tuple(value / sum(powers) for value in powers)


HEAT = {"heat1": _heat_weights(1.0), "heat3": _heat_weights(3.0)}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _Clock:
    def __init__(self, device, wall_budget=math.inf, calibration=0.0, preprocess=0.0):
        self.device = device
        self.calibration = calibration
        self.preprocess = preprocess
        self.wall_budget = wall_budget
        self.start = time.perf_counter()
        self.phases = defaultdict(float)

    def wall(self):
        return time.perf_counter() - self.start

    def charged(self):
        return self.calibration + self.preprocess + self.wall()

    def room(self, reserve=False):
        allowed = self.wall_budget if reserve else self.wall_budget * (1 - SCORE_FRACTION)
        return self.preprocess + self.wall() < allowed

    @contextmanager
    def phase(self, name, synchronize=True):
        started = time.perf_counter()
        try:
            yield
        finally:
            try:
                if synchronize:
                    _sync(self.device)
            finally:
                self.phases[name] += time.perf_counter() - started


class _Memory:
    """Checkpoint-sampled process RSS and allocator-tracked CUDA memory."""

    def __init__(self, device):
        self.process = None
        if psutil is not None:
            try:
                self.process = psutil.Process()
            except psutil.Error:
                pass
        self.device = device
        self.peak_rss = None
        self.cuda_baseline = None
        self.cuda_ready = False

    def start(self):
        if self.device.type == "cuda":
            _sync(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.cuda_baseline = int(torch.cuda.memory_allocated(self.device))
            self.cuda_ready = True
        self.sample()

    def sample(self):
        if self.process is not None:
            try:
                rss = self.process.memory_info().rss
            except psutil.Error:
                return
            self.peak_rss = max(self.peak_rss or 0, rss)

    def result(self):
        return {
            "peak_cpu_rss_bytes": self.peak_rss,
            "peak_cuda_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(self.device)) if self.cuda_ready else None
            ),
            "peak_cuda_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(self.device)) if self.cuda_ready else None
            ),
            "cuda_baseline_allocated_bytes": self.cuda_baseline,
            "cpu_memory_method": "checkpoint RSS samples" if self.peak_rss is not None else "unavailable",
            "cuda_memory_method": "per-decision allocator peak" if self.cuda_ready else "unavailable",
        }


def _nodes(data, split):
    key = f"{split}_mask"
    return np.flatnonzero(np.asarray(data[key] if key in data else data[split], dtype=bool))


def _training_classes(data):
    nodes = _nodes(data, "train")
    labels = np.asarray(data["y"])[nodes]
    classes, encoded, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if not len(classes):
        raise ValueError("The training mask has no labels.")
    return nodes, classes, encoded, classes[int(np.argmax(counts))]


def _encode(labels, classes):
    indices = np.searchsorted(classes, labels)
    known = classes[np.minimum(indices, len(classes)-1)] == labels
    return np.where(known, indices, -1)


class _Batch:
    def __init__(self, data, device, validation=True):
        ids, self.classes, train_y, _ = _training_classes(data)
        self.x = torch.as_tensor(data["x"], dtype=torch.float32, device=device)
        self.train = torch.as_tensor(ids, dtype=torch.long, device=device)
        self.train_y = torch.as_tensor(train_y, dtype=torch.long, device=device)
        self.operator = None
        if validation:
            self.val_nodes = _nodes(data, "val")
            self.val_labels = np.asarray(data["y"])[self.val_nodes]
            val_y = _encode(self.val_labels, self.classes)
            self.val_unseen = int((val_y < 0).sum())
            self.val = torch.as_tensor(self.val_nodes, dtype=torch.long, device=device)
            self.val_y = torch.as_tensor(val_y, dtype=torch.long, device=device)

    def prepare_operator(self, data, clock):
        if self.operator is not None:
            return
        with clock.phase("operator_s"):
            edge = torch.as_tensor(data["edge_index"], dtype=torch.long, device=clock.device)
            n = self.x.shape[0]
            counts = torch.bincount(edge[0], minlength=n)
            inv = torch.where(counts > 0, counts.clamp_min(1).float().rsqrt(), 0.0)
            weights = inv[edge[0]] * inv[edge[1]]
            self.operator = torch.sparse_coo_tensor(edge, weights, (n, n)).coalesce()


class _Classifier(nn.Module):
    def __init__(self, candidate, width, classes):
        super().__init__()
        self.candidate = candidate
        self.encoder = nn.Sequential(
            nn.Linear(width, 64, dtype=torch.float32, device="cpu"),
            nn.ReLU(),
            nn.Linear(64, classes, dtype=torch.float32, device="cpu"),
        )
        self.coefficients = None
        if candidate in CHEBYSHEV:
            init = torch.zeros(CHEBYSHEV[candidate] + 1, dtype=torch.float32, device="cpu")
            init[0] = 1.0
            self.coefficients = nn.Parameter(init)

    def propagate(self, operator, logits):
        if self.candidate in HEAT:
            weights = HEAT[self.candidate]
            hop = logits
            total = weights[0] * hop
            for weight in weights[1:]:
                hop = torch.sparse.mm(operator, hop)
                total = total + weight * hop
            return total
        previous, current = logits, torch.sparse.mm(operator, logits)
        total = self.coefficients[0] * previous + self.coefficients[1] * current
        for index in range(2, len(self.coefficients)):
            previous, current = current, 2 * torch.sparse.mm(operator, current) - previous
            total = total + self.coefficients[index] * current
        return total

    def coefficient_values(self):
        if self.coefficients is not None:
            return self.coefficients.detach().cpu().tolist()
        return list(HEAT.get(self.candidate, (1.0,)))


@dataclass
class _Fit:
    model: _Classifier
    optimizer: torch.optim.Adam
    step: int = 0
    initial_loss: float | None = None
    latest: dict | None = None
    best: dict | None = None
    best_weights: dict | None = None


def _new_fit(candidate, batch, seed, clock):
    with clock.phase("model_setup_s"):
        # CPU initialization with a restored RNG pairs encoder weights across candidates.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            model = _Classifier(candidate, batch.x.shape[1], len(batch.classes))
        model.to(clock.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.0, foreach=False)
        return _Fit(model, optimizer)


def _forward(fit, batch, clock, purpose):
    with clock.phase(f"encoder_{purpose}_s"):
        logits = fit.model.encoder(batch.x)
    if fit.model.candidate == "identity":
        return logits
    with clock.phase(f"propagation_{purpose}_s"):
        return fit.model.propagate(batch.operator, logits)


def _update(fit, batch, clock):
    logits = _forward(fit, batch, clock, "train")
    with clock.phase("optimization_s"):
        fit.optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits[batch.train], batch.train_y)
        loss.backward()
        fit.optimizer.step()
    fit.step += 1


def _fresh_calibration(data, device):
    """Inclusive time for setup and ten instrumented, training-only identity updates."""
    clock = _Clock(device)
    with clock.phase("calibration_input_s"):
        batch = _Batch(data, device, validation=False)
    fit = _new_fit("identity", batch, 0, clock)
    for _ in range(PILOT_UPDATES):
        _update(fit, batch, clock)
    return clock.wall()


def _checkpoint(fit, batch, clock, memory, curve, phase):
    with torch.no_grad():
        logits = _forward(fit, batch, clock, "checkpoint")
        with clock.phase("checkpoint_metrics_s"):
            loss = float(F.cross_entropy(logits[batch.train], batch.train_y).item())
            val_loss = None
            val_acc = None
            if batch.val.numel():
                logits_v = logits[batch.val]
                val_acc = float((logits_v.argmax(dim=1) == batch.val_y).float().mean().item())
                if not batch.val_unseen:
                    val_loss = float(F.cross_entropy(logits_v, batch.val_y).item())
                if not bool(torch.isfinite(logits_v).all().item()):
                    val_acc = None
            if not math.isfinite(loss) or (val_loss is not None and not math.isfinite(val_loss)):
                loss, val_loss, val_acc = None, None, None
            coefficients = fit.model.coefficient_values() if loss is not None else None
            if coefficients is not None and not all(map(math.isfinite, coefficients)):
                loss, val_loss, val_acc, coefficients = None, None, None, None
        with clock.phase("memory_s", synchronize=False):
            memory.sample()
        better = val_acc is not None and (fit.best is None or val_acc > fit.best["val_acc"])
        weights = None
        if better and clock.room(reserve=True):
            with clock.phase("checkpoint_copy_s"):
                weights = {name: value.detach().clone() for name, value in fit.model.state_dict().items()}
        elapsed = clock.charged()
        entry = {
            "candidate": fit.model.candidate, "step": fit.step, "phase": phase,
            "elapsed_s": elapsed, "train_loss": loss, "val_loss": val_loss, "val_acc": val_acc,
            "within_budget": elapsed <= clock.calibration + clock.wall_budget,
            "within_work_budget": elapsed <= clock.calibration + clock.wall_budget * (1 - SCORE_FRACTION),
        }
        curve.append(entry)
        fit.latest = {"step": fit.step, "coefficients": coefficients}
        if weights is not None and entry["within_budget"]:
            fit.best = dict(entry, coefficients=coefficients)
            fit.best_weights = weights
        if fit.step == 0:
            fit.initial_loss = loss
        return entry


def _pilot_record(fit, point):
    initial = fit.initial_loss
    if (point["step"] != PILOT_UPDATES or not point["within_budget"] or
            point["train_loss"] is None or point["val_acc"] is None or not initial or initial <= 0):
        return None
    return {"val_acc": point["val_acc"], "loss_change": (initial - point["train_loss"]) / initial}


def _acc(prediction, truth):
    return float(np.mean(prediction == truth)) if len(truth) else None


def _macro_f1(prediction, truth):
    labels = np.union1d(prediction, truth)
    if not len(labels):
        return None
    f1s = []
    for label in labels:
        pred, actual = prediction == label, truth == label
        f1s.append(2 * np.count_nonzero(pred & actual) / (int(pred.sum()) + int(actual.sum())))
    return float(np.mean(f1s))


def _score(data, predict):
    """Access held-out labels only for the final checkpoint or fallback."""
    y = np.asarray(data["y"])
    val_nodes = _nodes(data, "val")
    val_acc = _acc(predict(val_nodes), y[val_nodes])
    if data["stage"] == "development":
        return val_acc, None, None
    nodes = _nodes(data, "test")
    predictions = predict(nodes)
    return val_acc, _acc(predictions, y[nodes]), _macro_f1(predictions, y[nodes])


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def evaluate(data, mode, chooser, seed, device):
    """Evaluate one E6 policy or one reference:candidate in its own envelope.

    Required data fields are x, y, edge_index, stage, preprocess_seconds and
    train/val/test masks (with or without the _mask suffix). In development the
    test fields are never indexed. chooser(pilots, diagnostics) selects for
    fixed/pilot/enhanced/no_local. An optional data['pilot_chooser'] provides
    the frozen pilot-only rule when enhanced diagnostics are unavailable.
    Without that adapter an unavailable diagnostic-assisted choice falls back
    to validation search over the completed pilots.

    A usable pilot is the step-10 score plus relative training loss reduction
    from step zero. A reference returns its own pilot even when it scores an
    earlier checkpoint. Missing pilots are omitted from pilots and explained
    in pilot_missing. Incomplete pilot candidates are ineligible for selection.
    Ties use the candidate order and the earliest best validation checkpoint.
    The no_local callback has the same charged computation as enhanced and
    discards keys containing "local" before the chooser sees them.
    """
    reference = mode.removeprefix("reference:") if mode.startswith("reference:") else None
    if reference is not None:
        if reference not in CANDIDATES:
            raise ValueError(f"Unknown reference candidate {reference!r}")
    elif mode not in ("fixed", "random", *PILOT_MODES):
        raise ValueError(f"Unknown E6 mode {mode!r}")

    call_start = time.perf_counter()
    device = torch.device(device)
    stage = data["stage"]
    preprocess = float(data["preprocess_seconds"])
    if not math.isfinite(preprocess) or preprocess < 0:
        raise ValueError("preprocess_seconds must be finite and nonnegative.")

    errors = []
    calibration_error = False
    calibration = data.get("calibration_s")
    calibration_source = "restored"
    if calibration is None:
        calibration_source = "measured"
        started = time.perf_counter()
        try:
            calibration = _fresh_calibration(data, device)
            data["calibration_s"] = calibration
        except (RuntimeError, MemoryError) as error:
            calibration = time.perf_counter() - started
            calibration_error = True
            errors.append({"phase": "calibration", "error": str(error)})
    calibration = float(calibration)
    if not math.isfinite(calibration) or calibration <= 0:
        raise ValueError("calibration_s must be finite and positive when supplied.")
    wall_budget = calibration * BUDGET_MULTIPLIER if not calibration_error else 0.0
    clock = _Clock(device, wall_budget, calibration, preprocess)
    memory = _Memory(device)

    batch = None
    fits = {}
    pilots = {}
    stops = {}
    curve = []
    diagnostics = {}
    fallback_path = []
    selected = reference
    pilot_seconds = 0.0
    status = "calibration_failed" if calibration_error else "ok"
    fit_errors = (RuntimeError, MemoryError, FloatingPointError)

    def log_error(phase, error, candidate=None):
        errors.append({"phase": phase, "candidate": candidate, "error": str(error)})

    def get_fit(candidate, reserve=False):
        nonlocal batch
        if candidate in fits:
            return fits[candidate]
        if not clock.room(reserve):
            return None
        if batch is None:
            with clock.phase("input_s"):
                batch = _Batch(data, device)
        if candidate != "identity" and clock.room(reserve):
            batch.prepare_operator(data, clock)
        if not clock.room(reserve):
            return None
        fit = _new_fit(candidate, batch, seed, clock)
        fits[candidate] = fit
        return fit

    def capture(fit, phase):
        point = _checkpoint(fit, batch, clock, memory, curve, phase)
        if point["train_loss"] is None:
            raise FloatingPointError("Nonfinite loss or coefficients at a checkpoint.")
        pilot = _pilot_record(fit, point)
        if pilot is not None and (point["within_work_budget"] or reference is not None):
            pilots[fit.model.candidate] = pilot
        return point

    def train(candidate, limit, phase):
        fit = get_fit(candidate)
        if fit is None:
            return "work_deadline"
        if fit.latest is None and clock.room():
            capture(fit, phase)
        while fit.step < limit and clock.room():
            _update(fit, batch, clock)
            if fit.step % PILOT_UPDATES == 0 and clock.room():
                capture(fit, phase)
        return "update_limit" if fit.step == limit else "work_deadline"

    def choose(caller, allowed, values):
        if caller is None or not clock.room(reserve=True):
            return None
        try:
            with clock.phase("selection_s", synchronize=False):
                candidate = caller({key: dict(score) for key, score in pilots.items()}, dict(values))
            if isinstance(candidate, str) and candidate in allowed:
                return candidate
            log_error("selection", f"Unavailable choice {candidate!r}")
        except Exception as error:
            log_error("selection", error)
        return None

    def best_pilot():
        with clock.phase("selection_s", synchronize=False):
            return max((candidate for candidate in CANDIDATES if candidate in pilots),
                       key=lambda candidate: pilots[candidate]["val_acc"])

    scored = None
    metrics = None
    inference_attempted = False
    if not calibration_error:
        try:
            if clock.room(reserve=True):
                with clock.phase("memory_s", synchronize=False):
                    memory.start()

            if mode in PILOT_MODES:
                pilot_start = clock.wall()
                for candidate in CANDIDATES:
                    if not clock.room():
                        break
                    try:
                        stops[candidate] = train(candidate, PILOT_UPDATES, "pilot")
                    except fit_errors as error:
                        stops[candidate] = "pilot_error"
                        log_error("pilot", error, candidate)
                pilot_seconds = clock.wall() - pilot_start

                if pilots:
                    if mode == "search":
                        selected = best_pilot()
                    else:
                        active_chooser = chooser
                        if mode in ("enhanced", "no_local"):
                            if clock.room():
                                try:
                                    with clock.phase("diagnostics_s"):
                                        diagnostics = dict(data["diagnose"]())
                                        if mode == "no_local":
                                            diagnostics = {key: value for key, value in diagnostics.items()
                                                           if "local" not in key.lower()}
                                except Exception as error:
                                    log_error("diagnostics", error)
                            if not diagnostics:
                                active_chooser = data.get("pilot_chooser")
                                if active_chooser is not None:
                                    fallback_path.append("pilot_only")
                        selected = choose(active_chooser, pilots, diagnostics)
                        if selected is None:
                            fallback_path.append("validation_search")
                            selected = best_pilot()
                else:
                    fallback_path.append("identity")
                    selected = "identity"
            elif mode == "fixed":
                selected = choose(chooser, CANDIDATES, {})
                if selected is None:
                    fallback_path.append("identity")
                    selected = "identity"
            elif mode == "random":
                with clock.phase("selection_s", synchronize=False):
                    selected = random.Random(int(seed)).choice(CANDIDATES)

            fit = get_fit(selected, reserve="identity" in fallback_path)
            if fit is not None:
                label = "reference" if reference is not None else "fit"
                try:
                    stops[selected] = train(selected, MAX_UPDATES, label)
                except fit_errors as error:
                    stops[selected] = "fit_error"
                    status = "fit_error"
                    log_error("fit", error, selected)
                # Final scoring may evaluate a last available state between the
                # ten-update checkpoints. It cannot fund additional updates.
                unmeasured = fit.latest is None or fit.latest["step"] != fit.step
                if unmeasured and clock.room(reserve=True) and stops[selected] != "fit_error":
                    try:
                        capture(fit, "terminal_checkpoint")
                    except fit_errors as error:
                        status = "fit_error"
                        stops[selected] = "fit_error"
                        log_error("terminal_checkpoint", error, selected)
                if fit.best is not None and status != "fit_error" and clock.room(reserve=True):
                    inference_attempted = True
                    with clock.phase("checkpoint_restore_s"):
                        fit.model.load_state_dict(fit.best_weights)
                    if clock.room(reserve=True):
                        with torch.inference_mode():
                            logits = _forward(fit, batch, clock, "inference")
                            with clock.phase("inference_score_s"):
                                if not bool(torch.isfinite(logits).all().item()):
                                    raise FloatingPointError("Nonfinite inference logits.")
                                predicted = batch.classes[logits.argmax(dim=1).cpu().numpy()]
                                if clock.room(reserve=True):
                                    metrics = _score(data, lambda nodes: predicted[nodes])
                        if metrics is not None and clock.room(reserve=True):
                            scored = fit.best
            elif not clock.room():
                stops[selected] = "work_deadline"
        except fit_errors as error:
            status = "fit_error"
            log_error("decision", error, selected)

    with clock.phase("memory_s", synchronize=False):
        memory.sample()
        memory_result = memory.result()
    if scored is not None and not clock.room(reserve=True):
        scored = None

    if scored is None:
        # The common majority fallback is scored even when a deadline has
        # already passed. Its measured cost remains on the policy clock.
        fallback_path.append("majority")
        if not calibration_error and not clock.room(reserve=True):
            status = "deadline"
        elif status == "ok":
            status = "no_checkpoint"
        with clock.phase("fallback_s", synchronize=False):
            _, _, _, majority = _training_classes(data)
            metrics = _score(data, lambda nodes: np.full(len(nodes), majority))
    elif fallback_path:
        status = "fallback"

    expected_pilots = (reference,) if reference is not None else CANDIDATES if mode in PILOT_MODES else ()
    pilot_missing = {}
    for candidate in expected_pilots:
        if candidate not in pilots:
            fit = fits.get(candidate)
            if fit is None or fit.step < PILOT_UPDATES:
                pilot_missing[candidate] = stops.get(candidate, "not_attempted_before_deadline")
            else:
                pilot_missing[candidate] = "no_eligible_step_10_score"
    candidate_coefficients = {}
    for candidate, fit in fits.items():
        if fit.latest is not None:
            candidate_coefficients[candidate] = {
                **fit.latest, "basis": "chebyshev" if candidate in CHEBYSHEV else "powers",
            }
    # The selected fit may be scored at an earlier validation checkpoint.
    # Retain both the last measured coefficients and those used for scoring.
    encoder_s = sum(value for key, value in clock.phases.items() if key.startswith("encoder_"))
    propagation_s = sum(value for key, value in clock.phases.items() if key.startswith("propagation_"))
    inference_s = sum(value for key, value in clock.phases.items() if "inference" in key)
    budget = None if calibration_error else calibration + wall_budget
    val_acc, test_acc, macro_f1 = metrics
    selected_fit = fits.get(selected)
    record = {
        "mode": mode, "stage": stage, "candidate": selected, "requested_candidate": reference,
        "served_candidate": selected if scored is not None else "majority",
        "val_acc": val_acc, "test_acc": test_acc, "macro_f1": macro_f1,
        "budget_s": budget, "calibration_s": 0.0 if calibration_error else calibration,
        "failed_calibration_attempt_s": calibration if calibration_error else None,
        "tau_s": None if calibration_error else calibration,
        "calibration_source": calibration_source, "preprocess_s": preprocess,
        "work_budget_s": None if calibration_error else wall_budget * (1 - SCORE_FRACTION),
        "scoring_reserve_s": None if calibration_error else wall_budget * SCORE_FRACTION,
        "updates": selected_fit.step if selected_fit is not None else 0,
        "checkpoint_step": scored["step"] if scored is not None else None,
        "checkpoint_val_loss": scored["val_loss"] if scored is not None else None,
        "fallback": fallback_path[-1] if fallback_path else None, "fallback_path": fallback_path,
        "status": status, "stop_reason": stops.get(selected), "candidate_stops": stops,
        "errors": errors, "pilots": pilots, "pilot_missing": pilot_missing,
        "diagnostics": _json_value(diagnostics), "curve": curve,
        "coefficients": scored["coefficients"] if scored is not None else None,
        "coefficient_basis": ("chebyshev" if selected in CHEBYSHEV else "powers")
        if scored is not None else None,
        "candidate_coefficients": candidate_coefficients,
        "candidate_updates": {candidate: fit.step for candidate, fit in fits.items()},
        "parameters": sum(parameter.numel() for parameter in selected_fit.model.parameters())
        if selected_fit is not None else None,
        "validation_unseen_class_rows": batch.val_unseen if batch is not None else None,
        "phase_seconds": dict(clock.phases), "pilot_s": pilot_seconds,
        "encoder_s": encoder_s, "propagation_s": propagation_s, "inference_s": inference_s,
        "diagnostics_s": clock.phases.get("diagnostics_s", 0.0),
        "selection_s": clock.phases.get("selection_s", 0.0),
        "inference_attempted": inference_attempted, **memory_result,
        "device": str(device), "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "dtype": "float32",
    }
    record["elapsed_s"] = clock.charged()
    record["actual_call_s"] = time.perf_counter() - call_start
    record["budget_overrun_s"] = None if budget is None else max(0.0, record["elapsed_s"] - budget)
    return record
