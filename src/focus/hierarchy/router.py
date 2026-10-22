from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence


@dataclass
class SlidePrediction:
    final_label_id: str
    path_ids: List[str]
    model_outputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    decisions: Dict[str, str] = field(default_factory=dict)


class HierarchicalRouter:
    def __init__(
        self,
        thresholds: Mapping[str, float] | None = None,
        strategy: str = "path_probability",
        entry_mode: str = "primary_only",
    ) -> None:
        self.thresholds = dict(thresholds or {})
        if strategy not in {"path_probability", "hard"}:
            raise ValueError("routing strategy must be one of: path_probability, hard")
        if entry_mode not in {"full", "primary_only"}:
            raise ValueError("entry mode must be one of: full, primary_only")
        self.strategy = strategy
        self.entry_mode = entry_mode

    def threshold(self, model_name: str) -> float:
        return float(self.thresholds.get(model_name, 0.5))

    def binary_pred(self, output: Mapping[str, Any], model_name: str) -> int:
        return int(float(output["prob_class_1"]) >= self.threshold(model_name))

    def route(self, predict_model: Callable[[str], Dict[str, Any]]) -> SlidePrediction:
        if self.strategy == "path_probability":
            return self._route_by_path_probability(predict_model)
        return self._route_hard(predict_model)

    def _route_hard(self, predict_model: Callable[[str], Dict[str, Any]]) -> SlidePrediction:
        model_outputs: Dict[str, Dict[str, Any]] = {}
        decisions: Dict[str, str] = {}

        def get(model_name: str) -> Dict[str, Any]:
            if model_name not in model_outputs:
                model_outputs[model_name] = predict_model(model_name)
            return model_outputs[model_name]

        path = self._hard_entry_path(get, model_outputs, decisions)
        if path[-1] != "primary_tumor":
            return SlidePrediction(path[-1], path, model_outputs, decisions)

        m3 = get("model3")

        if self.binary_pred(m3, "model3") == 1:
            path.append("non_neuroepithelial_tumor")
            decisions["layer2"] = "non_neuroepithelial_tumor"

            m6 = get("model6")
            if self.binary_pred(m6, "model6") == 0:
                path.append("meningioma")
                decisions["layer3"] = "meningioma"
                return SlidePrediction(path[-1], path, model_outputs, decisions)

            m7 = get("model7")
            leaf = str(m7["pred_node_id"])
            path.append(leaf)
            decisions["layer3"] = leaf
            return SlidePrediction(path[-1], path, model_outputs, decisions)

        path.append("neuroepithelial_tumor")
        decisions["layer2"] = "neuroepithelial_tumor"

        m4 = get("model4")
        m4_leaf = str(m4["pred_node_id"])
        if m4_leaf in {"embryonal_tumor", "ependymoma"}:
            path.append(m4_leaf)
            decisions["layer3"] = m4_leaf
            return SlidePrediction(path[-1], path, model_outputs, decisions)

        m5 = get("model5")
        if self.binary_pred(m5, "model5") == 1:
            leaf = "glioneuronal_tumor"
            path.append(leaf)
            decisions["layer3"] = leaf
            return SlidePrediction(path[-1], path, model_outputs, decisions)

        path.append("glioma")
        decisions["layer3"] = "glioma"

        m8 = get("model8")
        if self.binary_pred(m8, "model8") == 0:
            decisions["glioma_group"] = "diffuse_glioma"
            m9 = get("model9")
            leaf = str(m9["pred_node_id"])
            path.append(leaf)
            decisions["layer4"] = leaf
            return SlidePrediction(path[-1], path, model_outputs, decisions)

        decisions["glioma_group"] = "circumscribed_glioma"
        m10 = get("model10")
        leaf = str(m10["pred_node_id"])
        path.append(leaf)
        decisions["layer4"] = leaf
        return SlidePrediction(path[-1], path, model_outputs, decisions)

    def _route_by_path_probability(
        self, predict_model: Callable[[str], Dict[str, Any]]
    ) -> SlidePrediction:
        model_start = 1 if self.entry_mode == "full" else 3
        model_outputs = {f"model{idx}": predict_model(f"model{idx}") for idx in range(model_start, 11)}

        def binary(model_name: str) -> tuple[float, float]:
            class_1 = _clamp_probability(model_outputs[model_name]["prob_class_1"])
            return 1.0 - class_1, class_1

        def multiclass(model_name: str) -> Sequence[float]:
            return [_clamp_probability(value) for value in model_outputs[model_name]["probs"]]

        primary_probability = 1.0
        candidates: list[tuple[List[str], float]] = []
        if self.entry_mode == "full":
            m1_0, m1_1 = binary("model1")
            m2_0, m2_1 = binary("model2")
            candidates.extend(
                [
                    (["brain_tissue"], m1_0),
                    (["metastasis"], m1_1 * m2_0),
                ]
            )
            primary_probability = m1_1 * m2_1

        m3_0, m3_1 = binary("model3")
        m4 = multiclass("model4")
        m5_0, m5_1 = binary("model5")
        m6_0, m6_1 = binary("model6")
        m7 = multiclass("model7")
        m8_0, m8_1 = binary("model8")
        m9 = multiclass("model9")
        m10_0, m10_1 = binary("model10")

        neuroepithelial = primary_probability * m3_0
        non_neuroepithelial = primary_probability * m3_1
        glioma_or_glioneuronal = neuroepithelial * m4[0]
        glioma = glioma_or_glioneuronal * m5_0

        candidates.extend(
            [
                (
                    ["primary_tumor", "non_neuroepithelial_tumor", "meningioma"],
                    non_neuroepithelial * m6_0,
                ),
                (
                    ["primary_tumor", "neuroepithelial_tumor", "embryonal_tumor"],
                    neuroepithelial * m4[1],
                ),
                (
                    ["primary_tumor", "neuroepithelial_tumor", "ependymoma"],
                    neuroepithelial * m4[2],
                ),
                (
                    ["primary_tumor", "neuroepithelial_tumor", "glioneuronal_tumor"],
                    glioma_or_glioneuronal * m5_1,
                ),
            ]
        )
        for node_id, probability in zip(
            ("pitnet", "sft_mesenchymal_tumor", "lymphoma", "craniopharyngioma", "schwannoma"),
            m7,
        ):
            candidates.append(
                (["primary_tumor", "non_neuroepithelial_tumor", node_id], non_neuroepithelial * m6_1 * probability)
            )
        for node_id, probability in zip(("A", "O", "GBM", "DHG", "DMG"), m9):
            candidates.append(
                (
                    ["primary_tumor", "neuroepithelial_tumor", "glioma", node_id],
                    glioma * m8_0 * probability,
                )
            )
        for node_id, probability in (("PA", m10_0), ("PXA", m10_1)):
            candidates.append(
                (
                    ["primary_tumor", "neuroepithelial_tumor", "glioma", node_id],
                    glioma * m8_1 * probability,
                )
            )

        best_path, best_probability = max(candidates, key=lambda item: item[1])
        ranked = sorted(candidates, key=lambda item: item[1], reverse=True)
        decisions = {f"layer{idx}": node_id for idx, node_id in enumerate(best_path, start=1)}
        decisions["entry_mode"] = self.entry_mode
        decisions["routing_strategy"] = "path_probability"
        decisions["path_probability"] = f"{best_probability:.12g}"
        decisions["runner_up_path"] = ">".join(ranked[1][0])
        decisions["runner_up_probability"] = f"{ranked[1][1]:.12g}"
        decisions["log_probability_margin"] = f"{_log_margin(ranked[0][1], ranked[1][1]):.12g}"
        if len(best_path) == 4 and best_path[2] == "glioma":
            decisions["glioma_group"] = (
                "diffuse_glioma"
                if best_path[3] in {"A", "O", "GBM", "DHG", "DMG"}
                else "circumscribed_glioma"
            )
        return SlidePrediction(best_path[-1], best_path, model_outputs, decisions)

    def _hard_entry_path(
        self,
        get: Callable[[str], Dict[str, Any]],
        model_outputs: Dict[str, Dict[str, Any]],
        decisions: Dict[str, str],
    ) -> List[str]:
        if self.entry_mode == "primary_only":
            decisions["layer1"] = "primary_tumor"
            decisions["entry_mode"] = "primary_only"
            return ["primary_tumor"]

        m1 = get("model1")
        if self.binary_pred(m1, "model1") == 0:
            decisions["layer1"] = "brain_tissue"
            decisions["entry_mode"] = "full"
            return ["brain_tissue"]

        m2 = get("model2")
        if self.binary_pred(m2, "model2") == 0:
            decisions["layer1"] = "metastasis"
            decisions["entry_mode"] = "full"
            return ["metastasis"]

        decisions["layer1"] = "primary_tumor"
        decisions["entry_mode"] = "full"
        return ["primary_tumor"]


def _clamp_probability(value: Any) -> float:
    return min(max(float(value), 1e-12), 1.0 - 1e-12)


def _log_margin(best: float, runner_up: float) -> float:
    return math.log(max(best, 1e-300)) - math.log(max(runner_up, 1e-300))
