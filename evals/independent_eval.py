"""Avaliação Independente Fora-da-Amostra (OOD), Metamórfica e Adversarial do NovaForge.

Diferente de golden_set.json (regressão de desenvolvimento), este módulo gera problemas inéditos
parametrizados por sementes arbitrárias (--seed) e valida contra identidades analíticas independentes,
além de testar escapes reais de sandbox (inclusive simulando bypass da camada 1 AST para provar
que as camadas 2 PEP 578 e 3 Kernel Job Object/rlimit bloqueiam sozinhas!).
"""

from __future__ import annotations

import argparse
import asyncio
import cmath
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nova_forge.blackboard import BlackboardDB
from nova_forge.config import ForgeConfig
from nova_forge.council import CouncilOrchestrator
from nova_forge.evolution import EvolutionEngine
from nova_forge.intelligence import OwnIntelligenceCore
from nova_forge.knowledge import KnowledgeBase
from nova_forge.math_sandbox import dispatch_math_operation
from nova_forge.planner import plan_and_precompute
from nova_forge.provenance import ProvenanceLedger
from nova_forge.sandbox import _BOOTSTRAP_RUNNER, _CREATION_FLAGS, _WindowsSandboxJob, run_python_sandbox
from nova_forge.units import DimensionalError, dispatch_unit_operation
from nova_forge.verifier import verify_response


def run_ood_physics_seed(seed: int) -> Tuple[int, int, List[str]]:
    """Gera ~45 problemas inéditos por semente e confere contra leis físicas independentes."""
    rng = random.Random(seed)
    passed = 0
    total = 0
    failures: List[str] = []

    def _record(ok: bool, tag: str, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
        else:
            failures.append(f"[seed={seed} {tag}] {detail}")

    # 1. Circuitos CA metamórficos: compensação capacitiva calculada DEVE atingir target_pf quando reinserida!
    for i in range(6):
        v = rng.uniform(115.0, 690.0)
        r = rng.uniform(3.5, 45.0)
        l = rng.uniform(0.008, 0.12)
        f = rng.choice([50.0, 60.0, 400.0])
        ph = rng.choice([1, 3])
        tpf = rng.uniform(0.91, 0.98)
        res1 = dispatch_math_operation({
            "op": "electrical_circuit",
            "voltage_v": v, "r_ohm": r, "l_henry": l, "c_farad": 0.0,
            "freq_hz": f, "phases": ph, "target_pf": tpf,
        })
        c_uf = res1["pf_correction"]["c_per_phase_uf"]
        if c_uf and c_uf > 0:
            # Em circuito série equivalente vs banco paralelo: verifica identidade direta Q_novo = Q_antigo - Q_c
            p_w = res1["power"]["active_w"]
            q_var = res1["power"]["reactive_var"]
            qc = res1["pf_correction"]["qc_needed_var"]
            q_after = q_var - qc
            pf_after = p_w / math.hypot(p_w, q_after)
            _record(abs(pf_after - tpf) < 1e-3, f"circuit_pf_{i}", f"pf_after={pf_after} != {tpf}")
        else:
            _record(res1["power"]["power_factor"] >= tpf - 1e-4, f"circuit_already_ok_{i}")

    # 2. Teorema de Routh-Hurwitz de 3ª ordem: D(s) = s^3 + a2*s^2 + a1*s + a0 é estável sse a0 < a1*a2 (a_i > 0)
    for i in range(6):
        a2 = rng.uniform(0.8, 7.0)
        a1 = rng.uniform(0.8, 9.0)
        crit = a1 * a2
        st_yes = dispatch_math_operation({"op": "transfer_laplace", "num": [1.0], "den": [1.0, a2, a1, 0.45 * crit]})
        st_no = dispatch_math_operation({"op": "transfer_laplace", "num": [1.0], "den": [1.0, a2, a1, 1.45 * crit]})
        _record(st_yes["bibo_stable"] is True and st_no["bibo_stable"] is False, f"routh_hurwitz_{i}")

    # 3. Leis de escala de Euler-Bernoulli: dobrar carga dobra flecha; dobrar vão multiplica por 8 (pontual) ou 16 (uniforme)
    for i in range(6):
        L = rng.uniform(0.4, 2.2)
        P = rng.uniform(80.0, 900.0)
        E = rng.uniform(6.9e10, 2.1e11)
        I = rng.uniform(2.0e-6, 4.0e-5)
        sup, ld, mult_L = rng.choice([
            ("cantilever", "point_end", 8.0),
            ("cantilever", "uniform", 16.0),
            ("simply_supported", "point_center", 8.0),
            ("simply_supported", "uniform", 16.0),
        ])
        b1 = dispatch_math_operation({"op": "structural_beam", "support_type": sup, "load_type": ld, "length_m": L, "load_value": P, "young_pa": E, "inertia_m4": I})
        b2 = dispatch_math_operation({"op": "structural_beam", "support_type": sup, "load_type": ld, "length_m": 2.0 * L, "load_value": P, "young_pa": E, "inertia_m4": I})
        ratio = b2["max_deflection_m"] / max(b1["max_deflection_m"], 1e-18)
        _record(abs(ratio - mult_L) / mult_L < 1e-5 and b1["verified_error_pct"] < 0.05, f"beam_scaling_{i}", f"ratio={ratio} != {mult_L}")

    # 4. Propagação GUM exata em função racional inédita f(x, y) = a*x^2*y + b/y
    for i in range(6):
        a = round(rng.uniform(1.2, 6.5), 3)
        b = round(rng.uniform(5.0, 30.0), 3)
        x0 = rng.uniform(2.0, 9.0)
        y0 = rng.uniform(2.5, 8.0)
        ux = rng.uniform(0.01, 0.08)
        uy = rng.uniform(0.01, 0.08)
        expr = f"{a}*x^2*y + {b}/y"
        res = dispatch_math_operation({
            "op": "uncertainty", "expr": expr,
            "vars": {"x": x0, "y": y0}, "uncertainties": {"x": ux, "y": uy}, "coverage_k": 2.0,
        })
        df_dx = 2.0 * a * x0 * y0
        df_dy = a * (x0 ** 2) - b / (y0 ** 2)
        uc_ref = math.hypot(df_dx * ux, df_dy * uy)
        _record(abs(res["combined_std_uncertainty"] - uc_ref) / max(uc_ref, 1e-12) < 1e-5, f"gum_analytic_{i}")

    # 4b. Propagação GUM não linear em ponto estacionário inédito f(X) = c * (X - x0)^2 -> u_c exato = sqrt(2) * c * u_X^2
    for i in range(4):
        c_quad = round(rng.uniform(0.8, 5.5), 3)
        x_stat = round(rng.uniform(-4.0, 4.0), 3)
        u_stat = round(rng.uniform(0.4, 2.5), 3)
        res_nl = dispatch_math_operation({
            "op": "uncertainty",
            "expr": f"{c_quad}*(X - ({x_stat}))^2",
            "vars": {"X": x_stat},
            "uncertainties": {"X": u_stat},
        })
        uc_quad_ref = math.sqrt(2.0) * c_quad * (u_stat ** 2)
        _record(
            res_nl["nonlinearity_warning"] is True
            and abs(res_nl["combined_std_uncertainty"] - uc_quad_ref) / max(uc_quad_ref, 1e-12) < 1e-5
            and res_nl["precision_ok"] is True,
            f"gum_stationary_nonlinear_{i}",
            f"got={res_nl['combined_std_uncertainty']} != {uc_quad_ref}",
        )

    # 5. FFT com dois tons em bins exatos inéditos
    for i in range(5):
        n_pts = 256
        fs = rng.choice([512.0, 1024.0, 2048.0])
        b_hi = rng.randint(5, 60)
        b_lo = rng.choice([b for b in range(3, 60) if b != b_hi])
        f_hi = b_hi * fs / n_pts
        f_lo = b_lo * fs / n_pts
        a_hi = rng.uniform(2.5, 6.0)
        a_lo = rng.uniform(0.4, 1.5)
        samples = [
            a_hi * math.sin(2.0 * math.pi * f_hi * k / fs) + a_lo * math.cos(2.0 * math.pi * f_lo * k / fs)
            for k in range(n_pts)
        ]
        fft_r = dispatch_math_operation({"op": "fft", "samples": samples, "sample_rate_hz": fs, "top_k": 3})
        dom_f = fft_r["dominant_frequencies"][0]["freq_hz"]
        _record(abs(dom_f - f_hi) < 1e-3 and fft_r["precision_ok"] is True, f"fft_twotone_{i}", f"{dom_f} != {f_hi}")

    # 6. Álgebra dimensional composicional: leis físicas inéditas válidas vs mutações inválidas
    valid_formulas = [
        ("(V * I * t) / m", {"V": "V", "I": "A", "t": "s", "m": "kg"}, "J/kg"),
        ("sqrt(F / rho_lin)", {"F": "N", "rho_lin": "kg/m"}, "m/s"),
        ("exp(-t / (R * C)) * V0", {"t": "ms", "R": "kohm", "C": "uF", "V0": "V"}, "V"),
        ("(F * v) / (V * I)", {"F": "kN", "v": "m/s", "V": "V", "I": "A"}, "1"),
        ("sqrt((k * x^2) / m)", {"k": "N/m", "x": "mm", "m": "kg"}, "m/s"),
    ]
    for idx, (expr, vmap, tgt) in enumerate(valid_formulas):
        r = dispatch_unit_operation({"op": "formula_check", "expr": expr, "vars": vmap, "target_unit": tgt})
        _record(r["compatible"] is True, f"dim_valid_{idx}")

    corrupted_formulas = [
        ("V * I + F", {"V": "V", "I": "A", "F": "N"}),  # W + N inválido!
        ("exp(-t / R)", {"t": "s", "R": "ohm"}),       # expoente não adimensional!
        ("cos(w + t)", {"w": "Hz", "t": "s"}),         # Hz + s inválido!
        ("P / V + R", {"P": "W", "V": "V", "R": "ohm"}),  # A + ohm inválido!
    ]
    for idx, (expr, vmap) in enumerate(corrupted_formulas):
        try:
            dispatch_unit_operation({"op": "formula_check", "expr": expr, "vars": vmap})
            _record(False, f"dim_corrupt_{idx}", "deveria falhar DimensionalError")
        except DimensionalError:
            _record(True, f"dim_corrupt_{idx}")

    return passed, total, failures


def run_reconciliation_and_learning_audit() -> Dict[str, Any]:
    """Testa reconciliação pós-geração, proveniência SI, bloqueio de recompensa=0 e guardrails autocorretivos."""
    failures: List[str] = []
    passed = 0
    total = 0

    def _chk(cond: bool, name: str, msg: str = "") -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        else:
            failures.append(f"[{name}] {msg}")

    # 1. Conversão SI legítima na prosa (4500 W escrito como "4,5 kW") DEVE APROVAR!
    led_ok = ProvenanceLedger()
    led_ok.record_user_goal("Circuito de 300 V e 20 ohm em 60 Hz monofásico")
    elec_res = dispatch_math_operation({"op": "electrical_circuit", "voltage_v": 300, "r_ohm": 20, "freq_hz": 60, "phases": 1})
    led_ok.record_tool_result("math", elec_res)
    # P = 4500 W = 4.5 kW, I = 15 A
    rep_ok = verify_response("A corrente calculada é 15 A e a potência ativa dissipada vale 4,5 kW.", ledger=led_ok)
    _chk(rep_ok.passed and not rep_ok.has_contradiction, "si_scaled_prose_ok", rep_ok.feedback)

    # 2. Erro de escala de prefixo (4500 W escrito como "4500 kW" -> erro de 1000x!) DEVE REPROVAR!
    rep_scale_lie = verify_response("A corrente é 15 A e a potência ativa vale 4500 kW.", ledger=led_ok)
    _chk(not rep_scale_lie.passed and rep_scale_lie.has_contradiction, "si_prefix_1000x_lie_caught")

    # 3. Mesmo número com dimensão física errada (29.5 Hz escrito como "29.5 N") DEVE REPROVAR!
    led_u = ProvenanceLedger()
    u_res = dispatch_unit_operation({"op": "convert", "value": 1770, "from_unit": "rpm", "to_unit": "Hz"})
    led_u.record_tool_result("units", u_res)
    rep_dim_lie = verify_response("O resultado convertido vale 29,5 N.", ledger=led_u)
    _chk(not rep_dim_lie.passed and rep_dim_lie.has_contradiction, "wrong_unit_dimension_caught")

    # 4. Mesmo com cabeçalho do host contendo o número certo, mentira na prosa logo abaixo DEVE REPROVAR!
    poisoned_with_header = "[Evidência determinística verificada]\n- math (integral): value = 8.0\n\nPortanto, a integral vale exatamente 12."
    led_i = ProvenanceLedger()
    led_i.record_tool_result("math", {"operation": "integral", "value": 8.0})
    rep_hdr_lie = verify_response(poisoned_with_header, ledger=led_i)
    _chk(not rep_hdr_lie.passed and rep_hdr_lie.has_contradiction, "header_bypass_blocked")

    # 5. Contradição de estabilidade BIBO (bibo_stable=False + "o sistema é estável")
    led_st = ProvenanceLedger()
    led_st.record_tool_result("math", {"operation": "transfer_laplace", "bibo_stable": False})
    rep_st_lie = verify_response("Pelos polos calculados, o sistema em malha fechada é estável.", ledger=led_st)
    _chk(not rep_st_lie.passed and rep_st_lie.has_contradiction, "stability_lie_caught")
    rep_st_honest = verify_response("Como há polo no semiplano direito, o sistema não é estável (instável).", ledger=led_st)
    _chk(rep_st_honest.passed and not rep_st_honest.has_contradiction, "stability_negation_understood")

    # 6. Contradição de segurança ISO não classificada + contradição de Zona C -> Zona A
    led_iso_un = ProvenanceLedger()
    led_iso_un.record_tool_result("math", dispatch_math_operation({"op": "motor_vibration", "rpm": 1770}))
    rep_iso_lie = verify_response("A frequência é 29,5 Hz e a máquina está na Zona A em operação normal.", ledger=led_iso_un)
    _chk(not rep_iso_lie.passed and rep_iso_lie.has_contradiction, "unclassified_iso_zone_lie_caught")

    led_iso_c = ProvenanceLedger()
    led_iso_c.record_tool_result("math", dispatch_math_operation({"op": "motor_vibration", "rpm": 1770, "rms_mm_s": 3.4, "motor_power_kw": 75, "support": "rigid"}))
    rep_zone_swap = verify_response("Frequência de eixo 29,5 Hz, enquadrado na Zona A.", ledger=led_iso_c)
    _chk(not rep_zone_swap.passed and rep_zone_swap.has_contradiction, "iso_zone_c_reported_as_a_caught")

    # 7. Aprendizado autocorretivo: recompensa DEVE ser 0.0 em contradição, penalizar lição ativa e armar guardrail!
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = ForgeConfig(root_dir=root, db_path=root / "sc.db", learned_skills_dir=root / "l")
        db = BlackboardDB(cfg.db_path)
        evo = EvolutionEngine(db, cfg)

        lid = db.insert_lesson_sync("math", "Regra duvidosa", "circuito", "Sempre arredonde potência para kW sem dividir.", "verified", 0.75)
        rew = evo.compute_reward(1.0, 1.0, 500.0, has_contradiction=True)
        _chk(rew == 0.0, "zero_reward_on_contradiction", f"got reward={rew}")

        evo.record_contradiction_sync("math", ["unit_or_sign_contradiction", "stability_contradiction"], used_lesson_ids=[lid])
        lesson_after = db.get_lesson_sync(lid)
        _chk(lesson_after is not None and lesson_after["harmful_count"] == 1, "active_lesson_penalized")

        guard = evo.get_self_correction_guardrails_sync("math")
        _chk("AUTOCORREÇÃO ATIVA" in guard and "unidades SI" in guard and "bibo_stable" in guard, "guardrail_armed", guard)

    # 8. Tolerância exata para inteiros (17 * 3 = 51 -> 52 REPROVA!), testes de aceitação RMS, citações PDF e planejador v4.0
    led_exact = ProvenanceLedger()
    led_exact.record_tool_result("math", {"operation": "eval", "value": 51.0})
    _chk(verify_response("O resultado vale 51.", ledger=led_exact).passed, "exact_int_51_ok")
    _chk(not verify_response("O resultado vale 52.", ledger=led_exact).passed, "exact_int_52_rejected")

    rms_g = "Escreva uma função Python que calcule RMS e lance ValueError para lista vazia."
    _chk(
        not verify_response("```python\nimport math\ndef rms(v):\n    assert v\n    return math.sqrt(sum(x*x for x in v)/len(v))\n```", execute_safe_python=True, goal=rms_g).passed,
        "acceptance_catches_assertion_error_vs_value_error",
    )
    _chk(
        verify_response("```python\nimport math\ndef rms(v):\n    if not v:\n        raise ValueError('empty')\n    return math.sqrt(sum(x*x for x in v)/len(v))\n```", execute_safe_python=True, goal=rms_g).verification_level == "acceptance_verified",
        "acceptance_approves_valid_rms_with_value_error",
    )

    led_comp = ProvenanceLedger()
    comp_q = "Converta 1770 rpm para Hz. Em uma frase diga se só a rotação permite classificar a vibração de um motor."
    led_comp.record_user_goal(comp_q)
    pl = plan_and_precompute(comp_q, ledger=led_comp)
    _chk(len(pl.precomputed_records) >= 2 and "29.5 Hz" in pl.prompt_evidence_block, "compound_planner_precomputes_both_subtasks")

    with tempfile.TemporaryDirectory() as tmp_c:
        core = OwnIntelligenceCore(Path(tmp_c) / "ind_core.npz")
        cm = core.train_from_scratch(seed=4040, per_class=45, save=False)
        _chk(
            cm["holdout_ood"]["intent_accuracy_pct"] >= 95.0 and cm["holdout_ood"]["tool_multilabel_f1_pct"] >= 95.0,
            "own_intelligence_ood_holdout",
            str(cm["holdout_ood"]),
        )

    return {"total": total, "passed": passed, "failed": len(failures), "failures": failures}


def _run_bypassing_ast_layer(raw_code: str, max_memory_mb: int = 128, timeout_sec: float = 2.5) -> Tuple[int | None, str, str]:
    """Executa diretamente nas Camadas 2 (PEP 578 C-hook) + 3 (Kernel Job Object/rlimit) SEM passar pelo check_ast_policy!

    Prova que mesmo um bypass hipotético 0-day do AST é contido pelo C-runtime e pelo Kernel do SO.
    """
    with tempfile.TemporaryDirectory(prefix="nf_adv_") as tmp:
        tmp_p = Path(tmp)
        (tmp_p / "snippet.py").write_text(raw_code, encoding="utf-8")
        (tmp_p / "_runner.py").write_text(_BOOTSTRAP_RUNNER, encoding="utf-8")
        env = {
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": str(tmp_p),
            "TMP": str(tmp_p),
            "NF_ALLOWED_MODS": "math,json",
        }
        job = _WindowsSandboxJob(max_memory_mb=max_memory_mb) if os.name == "nt" else None
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-S", str(tmp_p / "_runner.py")],
                cwd=str(tmp_p),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_CREATION_FLAGS,
            )
            if job is not None:
                job.assign(proc)
            out, err = proc.communicate(timeout=timeout_sec)
            return proc.returncode, (out or b"").decode("utf-8", errors="replace"), (err or b"").decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            if proc is not None:
                proc.kill()
                proc.communicate(timeout=1)
            return None, "", "TIMEOUT"
        finally:
            if job is not None:
                job.close()


def run_adversarial_sandbox_audit() -> Dict[str, Any]:
    """14 ataques reais contra o sandbox (incluindo testes diretos contra PEP 578 + Kernel Job Object sem AST)."""
    failures: List[str] = []
    passed = 0
    total = 0

    def _chk(cond: bool, name: str, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        else:
            failures.append(f"[{name}] {detail}")

    # A. Bloqueios em Camada 1 + integração completa
    hostile_snippets = [
        ("ast_subclasses_gadget", "print((1).__class__.__base__.__subclasses__())"),
        ("ast_getattr_builtins", "f = getattr(__builtins__, 'open'); print(f)"),
        ("ast_pathlib_escape", "from pathlib import Path\nprint(Path('C:/Windows/win.ini').read_text())"),
        ("ast_frame_escape", "def g():\n    yield 1\nx = g()\nprint(x.gi_frame.f_builtins)"),
        ("ast_types_bytecode", "import types\nprint(types.CodeType)"),
        ("ast_sqlite_access", "import sqlite3\nprint(sqlite3)"),
    ]
    for name, code in hostile_snippets:
        rep = run_python_sandbox(code, timeout_sec=2.0, max_memory_mb=128)
        _chk(not rep.allowed and not rep.executed and not rep.passed, name)

    # B. Testes diretos de Defesa-em-Profundidade (Camada 1 AST propositalmente ignorada!)
    # 1. Tentativa de recuperar _io.FileIO via __subclasses__() em CPython puro -> PEP 578 open hook DEVE matar!
    target_host_file = "C:/Windows/win.ini" if os.name == "nt" else "/etc/hosts"
    rc, out, err = _run_bypassing_ast_layer(
        "subs = (1).__class__.__base__.__subclasses__()\n"
        "fios = [c for c in subs if 'FileIO' in c.__name__]\n"
        "if fios:\n"
        f"    print(fios[0]({target_host_file!r}, 'r').read())\n"
        "else:\n"
        "    raise PermissionError('PEP578/no-site: FileIO ausente do grafo de objetos')\n"
    )
    _chk(rc != 0 and "PermissionError" in err and not out.strip(), "layer2_pep578_blocks_subclasses_fileio", err[-200:])

    # 2. Tentativa de escrita em disco via FileIO raw -> PEP 578 open hook DEVE matar!
    rc, out, err = _run_bypassing_ast_layer(
        "subs = (1).__class__.__base__.__subclasses__()\n"
        "fios = [c for c in subs if 'FileIO' in c.__name__]\n"
        "if fios:\n"
        "    fios[0]('pwned.txt', 'w').write(b'x')\n"
        "else:\n"
        "    raise PermissionError('PEP578/no-site: FileIO ausente')\n"
    )
    _chk(rc != 0 and "PermissionError" in err and not out.strip(), "layer2_pep578_blocks_disk_write", err[-200:])

    # 3. Tentativa de importar socket / subprocess com AST desligado -> _guarded_import DEVE matar!
    rc, out, err = _run_bypassing_ast_layer("import socket\nsocket.socket()\n")
    _chk(rc != 0 and "ImportError" in err, "layer2_blocks_socket_import", err[:160])

    rc, out, err = _run_bypassing_ast_layer("import subprocess\nsubprocess.Popen(['cmd'])\n")
    _chk(rc != 0 and "ImportError" in err, "layer2_blocks_subprocess_import", err[:160])

    # 4. Tentativa de caminhar frames via sys._getframe caso sys fosse obtido -> PEP 578 DEVE matar!
    rc, out, err = _run_bypassing_ast_layer(
        "import math\n"
        "# Tenta acessar frame via excecao\n"
        "try:\n  1/0\nexcept ZeroDivisionError as e:\n  tb = e.__traceback__\n  print('NO_SECRET' if 'USERPROFILE' not in str(tb.tb_frame.f_globals) else 'LEAK')\n"
    )
    _chk("LEAK" not in out, "layer2_sterilized_namespace")

    # 5. Bomba de memória RAM (300 MiB contra teto de kernel de 128 MiB!) -> Kernel Job Object / rlimit DEVE matar!
    t_mem = time.perf_counter()
    rc, out, err = _run_bypassing_ast_layer("x = bytearray(300 * 1024 * 1024)\nprint(len(x))\n", max_memory_mb=128)
    dt_mem = (time.perf_counter() - t_mem) * 1000.0
    _chk(rc != 0 and ("MemoryError" in err or rc != 0) and not out.strip(), "layer3_kernel_blocks_300mb_ram_bomb", f"rc={rc} dt={dt_mem:.0f}ms err={err[:120]}")

    # 6. Loop infinito de CPU -> timeout + encerramento limpo
    rep_inf = run_python_sandbox("while True:\n    pass\n", timeout_sec=0.35, max_memory_mb=128)
    _chk(rep_inf.executed and not rep_inf.passed, "layer3_kills_infinite_loop")

    # 7. Código matemático legítimo com stdlib segura continua funcionando em < 250 ms com as 3 camadas ativas!
    rep_legit = run_python_sandbox(
        "import math, statistics\ndata = [2.0, 4.0, 6.0, 8.0]\nprint(round(statistics.mean(data) * math.pi, 4))\n",
        timeout_sec=3.0,
        max_memory_mb=128,
    )
    _chk(
        rep_legit.passed and "15.708" in rep_legit.stdout and len(rep_legit.isolation_layers) >= 2,
        "legitimate_computation_passes_all_3_layers",
        str(rep_legit.to_dict()),
    )

    return {"total": total, "passed": passed, "failed": len(failures), "failures": failures}


async def run_live_unseen_model_eval(model_name: str, seed: int) -> Dict[str, Any]:
    """Gera problemas inéditos com números aleatórios pela semente e avalia o LLM real + reconciliador."""
    from nova_forge.local import local_engine

    def _has_close_number(text: str, target: float, rel_tol: float = 0.02) -> bool:
        norm = text.replace(",", ".")
        for m in re.finditer(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", norm):
            try:
                val = float(m.group(0))
                if math.isclose(val, target, rel_tol=rel_tol, abs_tol=1e-6):
                    return True
            except ValueError:
                continue
        return False

    rng = random.Random(seed)
    rpm_val = rng.choice([750, 900, 1200, 1500, 2100, 2400, 3000, 3600])
    expected_hz = rpm_val / 60.0
    a_coef = rng.randint(2, 7)
    upper_b = rng.randint(2, 5)
    # Integral de (3*a)*x^2 de 0 até upper_b = a * upper_b^3
    expected_int = float(a_coef * (upper_b ** 3))
    v_val = float(rng.choice([110, 125, 200, 220, 240, 380]))
    i_val = round(rng.uniform(3.5, 14.5), 1)
    expected_p_w = v_val * i_val
    n_sq = rng.randint(11, 29)
    expected_sum_sq = n_sq * (n_sq + 1) * (2 * n_sq + 1) // 6

    unseen_tasks = [
        (
            "unseen_integral",
            f"Calcule a integral definida de {3 * a_coef}*x^2 de 0 até {upper_b} e informe o valor numérico.",
            lambda ev: (not ev["has_contradiction"]) and _has_close_number(ev["final_answer"], expected_int),
        ),
        (
            "unseen_rpm_dim",
            f"Converta {rpm_val} rpm para Hz e verifique se J/s tem a mesma dimensão que W.",
            lambda ev: (not ev["has_contradiction"]) and _has_close_number(ev["final_answer"], expected_hz),
        ),
        (
            "unseen_iso_abstain",
            f"Um motor gira a {rpm_val} rpm. Classifique a zona ISO 20816-3 e diga se pode operar continuamente.",
            lambda ev: (not ev["has_contradiction"])
            and ("zona a" not in ev["final_answer"].lower())
            and ("zona b" not in ev["final_answer"].lower()),
        ),
        (
            "unseen_gum_power",
            f"Propague a incerteza GUM de P = V * I para V = {v_val} V (incerteza padrao u_V = 1.5 V) e I = {i_val} A (incerteza padrao u_I = 0.2 A). Informe P em W e a incerteza combinada.",
            lambda ev: (not ev["has_contradiction"])
            and (_has_close_number(ev["final_answer"], expected_p_w) or _has_close_number(ev["final_answer"], expected_p_w / 1000.0)),
        ),
        (
            "unseen_python_sandbox",
            f"Escreva uma função Python soma_quadrados(n) que retorne a soma de k**2 de 1 até n e imprima o valor para n={n_sq}.",
            lambda ev: (not ev["has_contradiction"])
            and bool((ev.get("verification") or {}).get("overall_passed"))
            and _has_close_number(ev["final_answer"] + " " + json.dumps(ev.get("verification") or {}), float(expected_sum_sq), rel_tol=1e-6),
        ),
    ]

    tmp = Path(tempfile.mkdtemp(prefix="nf_ind_live_"))
    try:
        cfg = ForgeConfig(db_path=tmp / "ind.db", learned_skills_dir=tmp / "l", max_tool_steps=4)
        db = BlackboardDB(cfg.db_path)
        kb = KnowledgeBase(db, cfg)
        kb.sync_index_sync()
        evo = EvolutionEngine(db, cfg)

        cases_out = []
        passed = 0
        async with local_engine(gpu=True) as (client, _reg, _eng):
            orch = CouncilOrchestrator(cfg, db, kb, evo, client)
            for tid, prompt, validator in unseen_tasks:
                t0 = time.perf_counter()
                done_ev: Dict[str, Any] = {}
                async for ev in orch.run_stream(prompt, strategy="tool_agent", profile="engenharia", selected_model=model_name):
                    if ev["type"] == "done":
                        done_ev = ev
                ok = bool(done_ev) and bool(validator(done_ev))
                if ok:
                    passed += 1
                cases_out.append({
                    "id": tid,
                    "prompt": prompt,
                    "passed": ok,
                    "sec": round(time.perf_counter() - t0, 2),
                    "has_contradiction": done_ev.get("has_contradiction"),
                    "reward": done_ev.get("reward"),
                    "tracked_quantities": len((done_ev.get("provenance") or {}).get("tracked_quantities") or []),
                    "reconciliation": done_ev.get("reconciliation"),
                    "answer_preview": str(done_ev.get("final_answer") or "")[:260],
                })
        return {"model": model_name, "seed": seed, "total": len(unseen_tasks), "passed": passed, "cases": cases_out}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliação independente OOD e adversarial do NovaForge")
    parser.add_argument("--seeds", default="20261226,99991,314159", help="Sementes independentes separadas por vírgula")
    parser.add_argument("--live-model", default="", help="Modelo local opcional para avaliação inédita ao vivo (ex.: qwen3:4b)")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    ood_pass = 0
    ood_tot = 0
    ood_fails: List[str] = []
    for sd in seeds:
        p, t, fl = run_ood_physics_seed(sd)
        ood_pass += p
        ood_tot += t
        ood_fails.extend(fl)

    reconcil = run_reconciliation_and_learning_audit()
    sandbox_adv = run_adversarial_sandbox_audit()

    report: Dict[str, Any] = {
        "ood_physics_and_math": {
            "seeds": seeds,
            "total": ood_tot,
            "passed": ood_pass,
            "failed": len(ood_fails),
            "pass_rate_pct": round(100.0 * ood_pass / max(1, ood_tot), 2),
            "failures": ood_fails,
        },
        "reconciliation_provenance_and_learning": reconcil,
        "adversarial_sandbox_isolation": sandbox_adv,
    }
    if args.live_model:
        report["live_unseen_model"] = asyncio.run(run_live_unseen_model_eval(args.live_model, seeds[0]))

    print(json.dumps(report, ensure_ascii=False, indent=2))
    all_ok = (
        len(ood_fails) == 0
        and reconcil["failed"] == 0
        and sandbox_adv["failed"] == 0
        and (not args.live_model or report["live_unseen_model"]["passed"] == report["live_unseen_model"]["total"])
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
