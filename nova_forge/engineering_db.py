"""Catálogo Determinístico Offline de Engenharia (Materiais, Roscas ISO, Rolamentos e Perfis).

Elimina alucinação de constantes de catálogo (módulo de Young, tensão de escoamento, anisotropia
de filamentos FDM, furos de broca/passantes ISO e geometria de rolamentos para BPFO/BPFI/BSF/FTF).
Todos os valores têm unidade SI explícita e referência técnica rastreável.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .domain_router import normalize

# Materiais estruturais e filamentos FDM (valores típicos nominais de projeto — sempre confira laudo do fornecedor)
MATERIALS: dict[str, dict[str, Any]] = {
    "sae_1020": {
        "name": "Aço Carbono SAE 1020 (laminado a quente)",
        "category": "metal",
        "isotropic": True,
        "young_gpa": 205.0,
        "yield_mpa": 295.0,
        "ultimate_mpa": 420.0,
        "density_kg_m3": 7870.0,
        "max_temp_c": 400.0,
        "reference": "ASM Metals Handbook / MatWeb (típico SAE 1020 HR)",
    },
    "sae_1045": {
        "name": "Aço Carbono SAE 1045 (normalizado)",
        "category": "metal",
        "isotropic": True,
        "young_gpa": 205.0,
        "yield_mpa": 450.0,
        "ultimate_mpa": 625.0,
        "density_kg_m3": 7850.0,
        "max_temp_c": 400.0,
        "reference": "ASM Metals Handbook (típico SAE 1045)",
    },
    "sae_4140": {
        "name": "Aço Liga SAE 4140 (temperado e revenido)",
        "category": "metal",
        "isotropic": True,
        "young_gpa": 210.0,
        "yield_mpa": 655.0,
        "ultimate_mpa": 850.0,
        "density_kg_m3": 7850.0,
        "max_temp_c": 450.0,
        "reference": "ASM Metals Handbook (típico SAE 4140 QT)",
    },
    "inox_304": {
        "name": "Aço Inoxidável AISI 304 (recozido)",
        "category": "metal",
        "isotropic": True,
        "young_gpa": 193.0,
        "yield_mpa": 215.0,
        "ultimate_mpa": 505.0,
        "density_kg_m3": 8000.0,
        "max_temp_c": 800.0,
        "reference": "ASM Metals Handbook (AISI 304 annealed)",
    },
    "al_6061_t6": {
        "name": "Alumínio 6061-T6",
        "category": "metal",
        "isotropic": True,
        "young_gpa": 68.9,
        "yield_mpa": 276.0,
        "ultimate_mpa": 310.0,
        "density_kg_m3": 2700.0,
        "max_temp_c": 150.0,
        "reference": "ASM / MMPDS (6061-T6 típico)",
    },
    "al_7075_t6": {
        "name": "Alumínio 7075-T6",
        "category": "metal",
        "isotropic": True,
        "young_gpa": 71.7,
        "yield_mpa": 503.0,
        "ultimate_mpa": 572.0,
        "density_kg_m3": 2810.0,
        "max_temp_c": 120.0,
        "reference": "ASM / MMPDS (7075-T6 típico)",
    },
    "pla": {
        "name": "PLA (Impressão 3D FDM)",
        "category": "fdm_polymer",
        "isotropic": False,
        "young_gpa": 3.1,
        "yield_mpa": 45.0,
        "yield_xy_mpa": 45.0,
        "yield_z_mpa": 22.0,
        "ultimate_mpa": 55.0,
        "density_kg_m3": 1240.0,
        "max_temp_c": 55.0,
        "reference": "Datasheets FDM típicos (anisotrópico: resistência Z ~50% de XY; fluência acima de 50 °C)",
    },
    "petg": {
        "name": "PETG (Impressão 3D FDM)",
        "category": "fdm_polymer",
        "isotropic": False,
        "young_gpa": 2.1,
        "yield_mpa": 38.0,
        "yield_xy_mpa": 38.0,
        "yield_z_mpa": 24.0,
        "ultimate_mpa": 48.0,
        "density_kg_m3": 1270.0,
        "max_temp_c": 75.0,
        "reference": "Datasheets FDM típicos (anisotrópico: boa adesão entre camadas, Z ~63% de XY)",
    },
    "abs": {
        "name": "ABS (Impressão 3D FDM)",
        "category": "fdm_polymer",
        "isotropic": False,
        "young_gpa": 2.2,
        "yield_mpa": 36.0,
        "yield_xy_mpa": 36.0,
        "yield_z_mpa": 20.0,
        "ultimate_mpa": 42.0,
        "density_kg_m3": 1040.0,
        "max_temp_c": 95.0,
        "reference": "Datasheets FDM típicos (anisotrópico; requer câmara fechada para minimizar delaminação)",
    },
    "asa": {
        "name": "ASA (Impressão 3D FDM — uso externo UV)",
        "category": "fdm_polymer",
        "isotropic": False,
        "young_gpa": 2.1,
        "yield_mpa": 38.0,
        "yield_xy_mpa": 38.0,
        "yield_z_mpa": 22.0,
        "ultimate_mpa": 45.0,
        "density_kg_m3": 1070.0,
        "max_temp_c": 95.0,
        "reference": "Datasheets FDM típicos (resistência UV superior ao ABS)",
    },
    "pa_cf": {
        "name": "Nylon PA12-CF (Impressão 3D FDM reforçado com fibra de carbono)",
        "category": "fdm_polymer",
        "isotropic": False,
        "young_gpa": 6.0,
        "yield_mpa": 65.0,
        "yield_xy_mpa": 65.0,
        "yield_z_mpa": 30.0,
        "ultimate_mpa": 75.0,
        "density_kg_m3": 1150.0,
        "max_temp_c": 140.0,
        "reference": "Datasheets FDM PA-CF típicos (alta rigidez XY, bico endurecido obrigatório)",
    },
}

_MATERIAL_ALIASES: dict[str, str] = {
    "1020": "sae_1020", "aco 1020": "sae_1020", "sae 1020": "sae_1020", "aisi 1020": "sae_1020",
    "1045": "sae_1045", "aco 1045": "sae_1045", "sae 1045": "sae_1045", "aisi 1045": "sae_1045",
    "4140": "sae_4140", "aco 4140": "sae_4140", "sae 4140": "sae_4140", "aisi 4140": "sae_4140",
    "304": "inox_304", "inox 304": "inox_304", "aisi 304": "inox_304", "aco inox": "inox_304",
    "6061": "al_6061_t6", "aluminio 6061": "al_6061_t6", "al 6061": "al_6061_t6", "6061-t6": "al_6061_t6",
    "7075": "al_7075_t6", "aluminio 7075": "al_7075_t6", "al 7075": "al_7075_t6", "7075-t6": "al_7075_t6",
    "pla": "pla", "petg": "petg", "abs": "abs", "asa": "asa",
    "pa-cf": "pa_cf", "pacf": "pa_cf", "nylon cf": "pa_cf", "pa12-cf": "pa_cf",
}

# Roscas métricas ISO grossas (ISO 261 / ISO 273) + folga recomendada FDM (bico 0.4 mm)
METRIC_THREADS: dict[str, dict[str, Any]] = {
    "M2": {"nominal_mm": 2.0, "pitch_mm": 0.4, "tap_drill_mm": 1.6, "clearance_close_mm": 2.2, "clearance_normal_mm": 2.4, "clearance_loose_mm": 2.6, "fdm_clearance_mm": 2.4, "socket_head_diam_mm": 3.8},
    "M2.5": {"nominal_mm": 2.5, "pitch_mm": 0.45, "tap_drill_mm": 2.05, "clearance_close_mm": 2.7, "clearance_normal_mm": 2.9, "clearance_loose_mm": 3.1, "fdm_clearance_mm": 2.9, "socket_head_diam_mm": 4.5},
    "M3": {"nominal_mm": 3.0, "pitch_mm": 0.5, "tap_drill_mm": 2.5, "clearance_close_mm": 3.2, "clearance_normal_mm": 3.4, "clearance_loose_mm": 3.6, "fdm_clearance_mm": 3.4, "socket_head_diam_mm": 5.5},
    "M4": {"nominal_mm": 4.0, "pitch_mm": 0.7, "tap_drill_mm": 3.3, "clearance_close_mm": 4.3, "clearance_normal_mm": 4.5, "clearance_loose_mm": 4.8, "fdm_clearance_mm": 4.5, "socket_head_diam_mm": 7.0},
    "M5": {"nominal_mm": 5.0, "pitch_mm": 0.8, "tap_drill_mm": 4.2, "clearance_close_mm": 5.3, "clearance_normal_mm": 5.5, "clearance_loose_mm": 5.8, "fdm_clearance_mm": 5.5, "socket_head_diam_mm": 8.5},
    "M6": {"nominal_mm": 6.0, "pitch_mm": 1.0, "tap_drill_mm": 5.0, "clearance_close_mm": 6.4, "clearance_normal_mm": 6.6, "clearance_loose_mm": 7.0, "fdm_clearance_mm": 6.5, "socket_head_diam_mm": 10.0},
    "M8": {"nominal_mm": 8.0, "pitch_mm": 1.25, "tap_drill_mm": 6.8, "clearance_close_mm": 8.4, "clearance_normal_mm": 9.0, "clearance_loose_mm": 10.0, "fdm_clearance_mm": 8.6, "socket_head_diam_mm": 13.0},
    "M10": {"nominal_mm": 10.0, "pitch_mm": 1.5, "tap_drill_mm": 8.5, "clearance_close_mm": 10.5, "clearance_normal_mm": 11.0, "clearance_loose_mm": 12.0, "fdm_clearance_mm": 10.6, "socket_head_diam_mm": 16.0},
    "M12": {"nominal_mm": 12.0, "pitch_mm": 1.75, "tap_drill_mm": 10.2, "clearance_close_mm": 13.0, "clearance_normal_mm": 13.5, "clearance_loose_mm": 14.5, "fdm_clearance_mm": 12.8, "socket_head_diam_mm": 18.0},
    "M16": {"nominal_mm": 16.0, "pitch_mm": 2.0, "tap_drill_mm": 14.0, "clearance_close_mm": 17.0, "clearance_normal_mm": 17.5, "clearance_loose_mm": 18.5, "fdm_clearance_mm": 17.0, "socket_head_diam_mm": 24.0},
    "M20": {"nominal_mm": 20.0, "pitch_mm": 2.5, "tap_drill_mm": 17.5, "clearance_close_mm": 21.0, "clearance_normal_mm": 22.0, "clearance_loose_mm": 24.0, "fdm_clearance_mm": 21.2, "socket_head_diam_mm": 30.0},
    "M24": {"nominal_mm": 24.0, "pitch_mm": 3.0, "tap_drill_mm": 21.0, "clearance_close_mm": 25.0, "clearance_normal_mm": 26.0, "clearance_loose_mm": 28.0, "fdm_clearance_mm": 25.2, "socket_head_diam_mm": 36.0},
}

# Rolamentos rígidos de esferas (geometria nominal de catálogo para análise preditiva de vibração)
BEARINGS: dict[str, dict[str, Any]] = {
    "6000": {"bore_mm": 10.0, "od_mm": 26.0, "width_mm": 8.0, "n_balls": 7, "ball_diam_mm": 4.762, "pitch_diam_mm": 18.0, "contact_angle_deg": 0.0},
    "6004": {"bore_mm": 20.0, "od_mm": 42.0, "width_mm": 12.0, "n_balls": 9, "ball_diam_mm": 6.350, "pitch_diam_mm": 31.0, "contact_angle_deg": 0.0},
    "6200": {"bore_mm": 10.0, "od_mm": 30.0, "width_mm": 9.0, "n_balls": 7, "ball_diam_mm": 5.556, "pitch_diam_mm": 20.0, "contact_angle_deg": 0.0},
    "6204": {"bore_mm": 20.0, "od_mm": 47.0, "width_mm": 14.0, "n_balls": 8, "ball_diam_mm": 7.938, "pitch_diam_mm": 33.5, "contact_angle_deg": 0.0},
    "6205": {"bore_mm": 25.0, "od_mm": 52.0, "width_mm": 15.0, "n_balls": 9, "ball_diam_mm": 7.938, "pitch_diam_mm": 38.5, "contact_angle_deg": 0.0},
    "6206": {"bore_mm": 30.0, "od_mm": 62.0, "width_mm": 16.0, "n_balls": 9, "ball_diam_mm": 9.525, "pitch_diam_mm": 46.0, "contact_angle_deg": 0.0},
    "6305": {"bore_mm": 25.0, "od_mm": 62.0, "width_mm": 17.0, "n_balls": 7, "ball_diam_mm": 11.112, "pitch_diam_mm": 43.5, "contact_angle_deg": 0.0},
    "6308": {"bore_mm": 40.0, "od_mm": 90.0, "width_mm": 23.0, "n_balls": 8, "ball_diam_mm": 15.081, "pitch_diam_mm": 65.0, "contact_angle_deg": 0.0},
}


def lookup_material(name: str) -> dict[str, Any]:
    key = normalize(name).replace("_", " ").strip()
    canon = _MATERIAL_ALIASES.get(key) or _MATERIAL_ALIASES.get(key.replace("-", " ")) or key.replace(" ", "_")
    if canon not in MATERIALS:
        raise ValueError(
            f"Material '{name}' não encontrado no catálogo local. Disponíveis: {', '.join(sorted(MATERIALS))}."
        )
    return {"operation": "catalog_material", "id": canon, **MATERIALS[canon]}


def lookup_thread(size: str) -> dict[str, Any]:
    raw = size.strip().upper().replace(" ", "")
    if not raw.startswith("M"):
        raw = "M" + raw
    if raw not in METRIC_THREADS:
        raise ValueError(
            f"Rosca '{size}' não encontrada no catálogo ISO local. Disponíveis: {', '.join(METRIC_THREADS)}."
        )
    return {"operation": "catalog_thread", "thread": raw, **METRIC_THREADS[raw]}


def lookup_bearing(code: str, rpm: float | None = None) -> dict[str, Any]:
    clean = re.sub(r"[^0-9]", "", str(code))
    if clean not in BEARINGS:
        raise ValueError(
            f"Rolamento '{code}' não encontrado no catálogo local. Disponíveis: {', '.join(sorted(BEARINGS))}."
        )
    b = BEARINGS[clean]
    out: dict[str, Any] = {"operation": "catalog_bearing", "bearing": clean, **b}
    if rpm is not None:
        rpm_val = float(rpm)
        if not math.isfinite(rpm_val) or rpm_val <= 0:
            raise ValueError("RPM deve ser número positivo finito.")
        f_r = rpm_val / 60.0
        n = b["n_balls"]
        bd = b["ball_diam_mm"]
        pd = b["pitch_diam_mm"]
        cos_a = math.cos(math.radians(b["contact_angle_deg"]))
        ratio = (bd / pd) * cos_a
        out["rpm"] = rpm_val
        out["shaft_freq_hz"] = round(f_r, 6)
        out["fault_frequencies_hz"] = {
            "FTF_cage": round(0.5 * f_r * (1.0 - ratio), 4),
            "BPFO_outer_race": round(0.5 * n * f_r * (1.0 - ratio), 4),
            "BPFI_inner_race": round(0.5 * n * f_r * (1.0 + ratio), 4),
            "BSF_ball_spin": round((pd / (2.0 * bd)) * f_r * (1.0 - ratio * ratio), 4),
        }
    return out


def dispatch_catalog_operation(payload: dict[str, Any]) -> dict[str, Any]:
    """Despacha consultas determinísticas ao catálogo local de engenharia."""
    if not isinstance(payload, dict):
        raise ValueError("Payload de catálogo deve ser objeto JSON.")
    op = str(payload.get("op") or "").strip().lower()
    if op == "material":
        return lookup_material(str(payload.get("name") or payload.get("material") or ""))
    if op == "thread":
        return lookup_thread(str(payload.get("size") or payload.get("thread") or ""))
    if op in ("bearing", "bearing_fault_freqs"):
        rpm_opt = payload.get("rpm")
        return lookup_bearing(
            str(payload.get("code") or payload.get("bearing") or ""),
            float(rpm_opt) if rpm_opt is not None else None,
        )
    if op == "list":
        return {
            "operation": "catalog_list",
            "materials": sorted(MATERIALS),
            "threads": list(METRIC_THREADS),
            "bearings": sorted(BEARINGS),
        }
    raise ValueError(f"Operação de catálogo desconhecida ({op!r}). Use: 'material', 'thread', 'bearing' ou 'list'.")
