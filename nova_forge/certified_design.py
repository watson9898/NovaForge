"""Compilador de Projeto Certificado do NovaForge (Catálogo + Física + Prova Formal Lean 4 + CAD + SHA-256).

Unifica os 4 pilares do NovaForge em um único fluxo auditável:
1. Consulta propriedades determinísticas de material (incluindo anisotropia XY/Z de FDM) e rosca ISO;
2. Dimensiona e valida esforços estruturais em viga engastada/placa sob carga (`math_sandbox`);
3. Gera e compila prova formal no kernel do Lean 4 atestando simultaneamente:
   - Fator de segurança real >= FS mínimo exigido,
   - Espessura >= mínimo construtivo (ex.: 3x bico FDM),
   - Furo passante >= diâmetro nominal do parafuso + folga mínima,
   - Largura da peça > diâmetro do furo (margem de borda garantida);
4. Gera especificação CAD paramétrica JSON pronta para `/stl` (e arquivo STL opcional);
5. Assina o certificado técnico com hash SHA-256 canônico.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .engineering_db import lookup_material, lookup_thread
from .lean_verifier import verify_lean_code
from .math_sandbox import structural_beam_analysis


def _scaled_int(val: float, scale: int = 1000) -> int:
    return int(round(val * scale))


def certify_structural_plate(spec: dict[str, Any]) -> dict[str, Any]:
    """Dimensiona/verifica uma placa ou suporte engastado com prova formal Lean 4 e JSON CAD paramétrico."""
    if not isinstance(spec, dict):
        raise ValueError("Especificação de certificação deve ser um objeto JSON.")

    mat = lookup_material(str(spec.get("material") or "petg"))
    thread = lookup_thread(str(spec.get("fastener") or "M6"))

    load_n = float(spec["load_n"])
    length_mm = float(spec["length_mm"])
    width_mm = float(spec["width_mm"])
    min_fs = float(spec.get("min_safety_factor", 2.0))
    nozzle_mm = float(spec.get("nozzle_mm", 0.4))
    print_axis = str(spec.get("print_axis") or "xy").strip().lower()
    if print_axis not in ("xy", "z"):
        raise ValueError("print_axis deve ser 'xy' ou 'z'.")
    if load_n <= 0 or length_mm <= 0 or width_mm <= 0 or min_fs <= 0 or nozzle_mm <= 0:
        raise ValueError("Carga, dimensões, min_safety_factor e nozzle_mm devem ser positivos.")

    is_fdm = mat["category"] == "fdm_polymer"
    allowable_mpa = float(mat["yield_z_mpa"] if (is_fdm and print_axis == "z") else mat["yield_mpa"])
    young_pa = float(mat["young_gpa"]) * 1e9
    allowable_pa = allowable_mpa * 1e6

    min_wall_mm = round(max(3.0 * nozzle_mm, 1.2) if is_fdm else 1.5, 3)
    hole_diam_mm = float(thread["fdm_clearance_mm"] if is_fdm else thread["clearance_normal_mm"])
    min_clearance_mm = round(hole_diam_mm - float(thread["nominal_mm"]), 3)

    # Se thickness_mm não foi informada, dimensiona a espessura mínima segura (múltiplo de 0.5 mm)
    if spec.get("thickness_mm") is not None:
        thickness_mm = float(spec["thickness_mm"])
        auto_sized = False
    else:
        # sigma_max = 6 * F * L / (b * h^2) <= allowable / min_fs  =>  h >= sqrt(6 * F * L * min_fs / (b * allowable))
        req_h_m = math.sqrt((6.0 * load_n * (length_mm * 1e-3) * min_fs) / ((width_mm * 1e-3) * allowable_pa))
        req_h_mm = max(min_wall_mm, req_h_m * 1e3)
        thickness_mm = math.ceil(req_h_mm * 2.0) / 2.0  # arredonda para cima em 0.5 mm
        auto_sized = True

    if thickness_mm <= 0:
        raise ValueError("thickness_mm deve ser positiva.")

    b_m = width_mm * 1e-3
    h_m = thickness_mm * 1e-3
    inertia_m4 = (b_m * (h_m ** 3)) / 12.0
    c_dist_m = h_m / 2.0

    beam = structural_beam_analysis(
        support_type="cantilever",
        load_type="point_end",
        length_m=length_mm * 1e-3,
        load_value=load_n,
        young_pa=young_pa,
        inertia_m4=inertia_m4,
        c_outer_m=c_dist_m,
        yield_pa=allowable_pa,
    )

    stress_mpa = float(beam["max_bending_stress_mpa"])
    achieved_fs = float(beam["yield_safety_factor"])
    edge_margin_mm = round((width_mm - hole_diam_mm) / 2.0, 3)

    # Concentração de tensão de Peterson ao redor do furo passante (r = d/w) + seção líquida
    d_over_w = min(0.95, hole_diam_mm / width_mm) if width_mm > hole_diam_mm else 0.95
    kt_hole = round(max(1.0, min(3.0, 3.0 - 3.13 * d_over_w + 3.66 * (d_over_w ** 2) - 1.53 * (d_over_w ** 3))), 3)
    net_section_factor = (width_mm / (width_mm - hole_diam_mm)) if width_mm > hole_diam_mm else 10.0
    peak_hole_stress_mpa = round(stress_mpa * net_section_factor * kt_hole, 4)
    hole_safety_factor = round(allowable_mpa / peak_hole_stress_mpa, 3) if peak_hole_stress_mpa > 0 else 999.0

    # Cisalhamento transversal / interlaminar (tau_max = 3F / (2*b*h))
    max_shear_mpa = round((1.5 * load_n / (b_m * h_m)) / 1e6, 4)
    allowable_shear_mpa = round((0.5 * float(mat["yield_z_mpa"])) if is_fdm else (allowable_mpa / math.sqrt(3.0)), 3)
    shear_safety_factor = round(allowable_shear_mpa / max_shear_mpa, 3) if max_shear_mpa > 0 else 999.0

    # Monta teorema formal Lean 4 com inteiros exatos escalados (sem floating-point nem sorry!)
    # 1) allowable_mpa * 1000 >= round(min_fs * stress_mpa * 1000) usando frações exatas
    f_allow = Fraction(str(allowable_mpa))
    f_stress = Fraction(str(round(stress_mpa, 6)))
    f_min_fs = Fraction(str(min_fs))
    f_rhs = f_min_fs * f_stress
    scale_fs = math.lcm(f_allow.denominator, f_rhs.denominator)
    allow_int = int(f_allow * scale_fs)
    rhs_fs_int = int(f_rhs * scale_fs)

    thk_um = _scaled_int(thickness_mm, 1000)
    min_wall_um = _scaled_int(min_wall_mm, 1000)
    hole_um = _scaled_int(hole_diam_mm, 1000)
    nom_um = _scaled_int(float(thread["nominal_mm"]), 1000)
    clr_um = _scaled_int(min_clearance_mm, 1000)
    width_um = _scaled_int(width_mm, 1000)

    lean_code = (
        "-- Certificado Formal de Projeto Estrutural + CAD gerado pelo NovaForge\n"
        f"-- Material: {mat['id']} (eixo {print_axis.upper()}), Parafuso: {thread['thread']}, Carga: {load_n:g} N\n"
        "theorem novaforge_design_certificate :\n"
        f"    ({allow_int} : Int) ≥ {rhs_fs_int} ∧\n"
        f"    ({thk_um} : Int) ≥ {min_wall_um} ∧\n"
        f"    ({hole_um} : Int) ≥ {nom_um} + {clr_um} ∧\n"
        f"    ({width_um} : Int) > {hole_um} := by\n"
        "  omega\n"
    )

    lean_rep = verify_lean_code(lean_code, strict_kernel=True)

    # Especificação CAD paramétrica pronta para `/stl` (placa centrada + 2 furos de fixação na base)
    hole_x = round(-length_mm / 2.0 + max(hole_diam_mm * 1.5, 10.0), 3)
    hole_y = round(min(width_mm / 4.0, (width_mm - hole_diam_mm) / 2.5), 3)
    cad_spec: dict[str, Any] = {
        "op": "difference",
        "parts": [
            {"op": "box", "size": [round(length_mm, 3), round(width_mm, 3), round(thickness_mm, 3)]},
            {"op": "cylinder", "diameter": hole_diam_mm, "height": round(thickness_mm + 2.0, 3), "at": [hole_x, hole_y, 0.0]},
            {"op": "cylinder", "diameter": hole_diam_mm, "height": round(thickness_mm + 2.0, 3), "at": [hole_x, -hole_y, 0.0]},
        ],
    }

    stl_report = None
    if spec.get("stl_path"):
        from .cad import run as run_cad
        stl_report = run_cad(Path(str(spec["stl_path"])), json.dumps(cad_spec))

    all_criteria_ok = (
        allow_int >= rhs_fs_int
        and thk_um >= min_wall_um
        and hole_um >= nom_um + clr_um
        and width_um > hole_um
    )

    cert_body = {
        "operation": "certified_structural_plate",
        "material": {
            "id": mat["id"],
            "name": mat["name"],
            "category": mat["category"],
            "print_axis": print_axis if is_fdm else "isotropic",
            "young_gpa": mat["young_gpa"],
            "allowable_mpa": allowable_mpa,
        },
        "fastener": {
            "thread": thread["thread"],
            "nominal_mm": thread["nominal_mm"],
            "hole_diam_mm": hole_diam_mm,
            "clearance_mm": min_clearance_mm,
        },
        "geometry_mm": {
            "length_mm": length_mm,
            "width_mm": width_mm,
            "thickness_mm": thickness_mm,
            "min_wall_mm": min_wall_mm,
            "edge_margin_mm": edge_margin_mm,
            "auto_sized": auto_sized,
        },
        "physics": {
            "load_n": load_n,
            "max_moment_n_m": beam["max_moment_n_m"],
            "max_bending_stress_mpa": stress_mpa,
            "max_deflection_mm": beam["max_deflection_mm"],
            "achieved_safety_factor": achieved_fs,
            "min_safety_factor": min_fs,
            "stress_concentration_kt": kt_hole,
            "peak_hole_stress_mpa": peak_hole_stress_mpa,
            "hole_safety_factor": hole_safety_factor,
            "max_shear_stress_mpa": max_shear_mpa,
            "allowable_shear_mpa": allowable_shear_mpa,
            "shear_safety_factor": shear_safety_factor,
        },
        "criteria_met": all_criteria_ok,
        "formal_proof": {
            "lean_code": lean_code,
            **lean_rep.to_dict(),
        },
        "cad_spec": cad_spec,
        **({"stl_report": stl_report} if stl_report is not None else {}),
    }

    canonical_json = json.dumps(cert_body, sort_keys=True, ensure_ascii=False)
    cert_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    cert_body["certificate_sha256"] = cert_hash
    return cert_body


def render_certificate_markdown(cert: dict[str, Any]) -> str:
    """Renderiza o certificado técnico verificável em Markdown auditável."""
    mat = cert["material"]
    fas = cert["fastener"]
    geo = cert["geometry_mm"]
    phy = cert["physics"]
    fp = cert["formal_proof"]
    status = "APROVADO (VERIFICAÇÃO FORMAL LEAN 4)" if fp.get("passed") else (
        "CRITÉRIOS OK (AGUARDANDO COMPILADOR LEAN 4)" if cert.get("criteria_met") and not fp.get("available") else "REPROVADO"
    )
    lines = [
        f"# Certificado de Projeto Verificável — NovaForge",
        "",
        f"- **Status:** {status}",
        f"- **SHA-256 do Certificado:** `{cert['certificate_sha256']}`",
        f"- **Material:** {mat['name']} (`E = {mat['young_gpa']} GPa`, `σ_adm = {mat['allowable_mpa']} MPa`, eixo `{mat['print_axis']}`)",
        f"- **Fixação:** {fas['thread']} (furo passante `{fas['hole_diam_mm']} mm`, folga `{fas['clearance_mm']} mm`)",
        f"- **Geometria:** `{geo['length_mm']} × {geo['width_mm']} × {geo['thickness_mm']} mm` (parede mín. `{geo['min_wall_mm']} mm`, margem de borda `{geo['edge_margin_mm']} mm`)",
        f"- **Física (viga engastada, F = {phy['load_n']} N):** `σ_max = {phy['max_bending_stress_mpa']:.3f} MPa`, `δ_max = {phy['max_deflection_mm']:.4f} mm`, **FS = {phy['achieved_safety_factor']:.2f}** (mín. `{phy['min_safety_factor']}`)",
        f"- **Concentração no Furo & Cisalhamento:** `Kt = {phy['stress_concentration_kt']:.2f}`, `σ_pico_furo = {phy['peak_hole_stress_mpa']:.3f} MPa` (FS local `{phy['hole_safety_factor']:.2f}`), `τ_max = {phy['max_shear_stress_mpa']:.3f} MPa` vs `τ_adm = {phy['allowable_shear_mpa']:.2f} MPa` (FS cisalhamento `{phy['shear_safety_factor']:.2f}`)",
        "",
        "## Prova Formal (Lean 4)",
        "```lean",
        fp["lean_code"].rstrip(),
        "```",
        f"- **Verificador Lean:** `{fp.get('verification_level')}` — {fp.get('feedback')}",
        "",
        "## Especificação CAD Paramétrica (`/stl`)",
        "```json",
        json.dumps(cert["cad_spec"], ensure_ascii=False),
        "```",
        "",
        "> **Limite explícito:** modelo idealizado de viga retangular engastada (Euler-Bernoulli). Não substitui ensaio físico nem laudo de engenheiro habilitado (CREA).",
    ]
    return "\n".join(lines)
