"""Web-only selection among V1 solutions. Never warp a path or constrain pen offsets."""
from copy import deepcopy
import math
import numpy as np
from .inference import refine_parameters
from .normalization import normalize_curve, rotation
from .metrics import align_curves, invariant_descriptor
from .kinematics import simulate, forward, validate, PARAMETER_NAMES


def restore_prediction(base, parameters, source, fractional=True):
    """Use V1's existing normalizer and SO(2)/phase metric to place every local point."""
    prediction = deepcopy(base)
    target = np.asarray(base["fit"]["normalized_target"])
    meta = base["normalization"]
    canonical, pmeta = normalize_curve(simulate(parameters, n=256))
    aligned, error, alignment = align_curves(canonical, target, fractional=fractional)
    angle = meta["angle"]-pmeta.angle+alignment["angle"]
    angle = float(np.arctan2(np.sin(angle), np.cos(angle)))
    scale = meta["scale"]/pmeta.scale
    origin = np.asarray(meta["center"])-np.asarray(pmeta.center) @ rotation(angle).T*scale
    m = prediction["mechanism"]
    m["parameters"] = dict(zip(PARAMETER_NAMES, map(float, parameters)))
    m["validation"] = validate(parameters, m["assembly_branch"]).to_dict()
    length = m["manufacturing"]["ground_length_mm"]
    m["manufacturing"]["links_mm"] = dict(zip(("AB", "BC", "CD", "AD"),
                                               [float(x*length) for x in parameters[:3]]+[length]))
    m["manufacturing"]["pen_offset_mm"] = {"u": float(parameters[3]*length), "v": float(parameters[4]*length)}
    prediction["placement"].update(origin_input=origin.tolist(), angle_rad=angle,
                                   input_units_per_ground=float(scale),
                                   phase_shift_samples=float(alignment["shift"]+alignment.get("fractional_shift", 0)),
                                   traversal_reversed_for_comparison=alignment["reversed"])
    prediction["fit"].update(trajectory_rmse=error, fit_score=max(0., 1-error/.2),
                             normalized_simulation_aligned=aligned.tolist(), selected_source=source)
    return prediction


def footprint(prediction, width=1000., height=900.):
    """Soft viewport preference; this never changes admissible parameter bounds."""
    m = prediction["mechanism"]
    p = [m["parameters"][key] for key in PARAMETER_NAMES]
    sample = forward(p, np.linspace(0, 2*np.pi, 65), m["assembly_branch"])
    points = np.r_[sample["B"], sample["C"], sample["P"], [[0, 0], [1, 0]]]
    placement = prediction["placement"]
    points = points @ rotation(placement["angle_rad"]).T*placement["input_units_per_ground"]
    points += placement["origin_input"]
    points[:, 1] *= -1
    lo, hi = points.min(0), points.max(0)
    overflow = max(0., -lo[0]+20, -lo[1]+20, hi[0]-width+20, hi[1]-height+20)
    return float(overflow), float(np.linalg.norm(hi-lo))


def choose_visible_solution(model, prediction):
    """If a good fit is outside the paper, try compact training candidates with V1 refinement."""
    original_overflow, _ = footprint(prediction)
    if prediction["status"] != "SUCCESS" or original_overflow < 1:
        return prediction, {"selection": "best_v1_fit", "overflow_svg_units": original_overflow,
                            "extra_candidates": 0}
    target = np.asarray(prediction["fit"]["normalized_target"])
    _, ids = model.tree.query(invariant_descriptor(target), k=min(2048, len(model.bank["parameters"])))
    ranked = []
    choices = [prediction]
    for i in np.atleast_1d(ids):
        p = model.bank["parameters"][i].astype(float)
        candidate = restore_prediction(prediction, p, "training_candidate", fractional=False)
        error = candidate["fit"]["trajectory_rmse"]
        overflow, size = footprint(candidate)
        if error <= prediction["fit"]["acceptance_threshold"]:
            choices.append(candidate)
        # Geometry is only a soft ordering preference; all V1 lengths/u/v remain allowed.
        ranked.append((error+overflow*.00015+size*.000005, p))
    attempts = []
    for _, p in sorted(ranked, key=lambda item: item[0])[:6]:
        refined, error, info = refine_parameters(p, target, max_nfev=80)
        if not info["valid"] or not math.isfinite(error):
            continue
        candidate = restore_prediction(prediction, refined, "training_candidate_optimized")
        attempts.append({"source": "training_candidate", **info})
        if candidate["fit"]["trajectory_rmse"] <= prediction["fit"]["acceptance_threshold"]:
            choices.append(candidate)

    def key(candidate):
        overflow, size = footprint(candidate)
        return (overflow > 1, overflow, candidate["fit"]["trajectory_rmse"]+size*.000001)

    best = min(choices, key=key)
    best = restore_prediction(best, [best["mechanism"]["parameters"][name] for name in PARAMETER_NAMES],
                              best["fit"]["selected_source"])
    best["fit"]["optimization_attempts"] += attempts
    return best, {"selection": "fit_threshold_then_viewport", "overflow_svg_units": footprint(best)[0],
                  "extra_candidates": len(attempts), "original_rmse": prediction["fit"]["trajectory_rmse"],
                  "chosen_rmse": best["fit"]["trajectory_rmse"],
                  "note": "Preference among valid V1 solutions only; no new parameter restrictions or trajectory deformation."}
