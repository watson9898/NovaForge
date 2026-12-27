"""Testes de segurança metrológica e rigor acadêmico para cálculos de engenharia do NovaForge."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nova_forge.math_sandbox import (  # noqa: E402
    dispatch_math_operation,
    electrical_circuit_analysis,
    motor_vibration_analysis,
)


class TestMotorVibrationSafety(unittest.TestCase):
    def test_missing_rms_never_classifies_excellent_or_recommends(self) -> None:
        res = dispatch_math_operation(
            {
                "op": "motor_vibration",
                "rpm": 1770,
                "motor_power_kw": 45,
                "support": "rigid",
                "line_freq_hz": 60,
            }
        )
        iso = res["iso_20816_3"]
        self.assertFalse(iso["classified"])
        self.assertEqual(iso["status"], "unclassified_missing_inputs")
        self.assertEqual(iso["missing_fields"], ["rms_mm_s"])
        self.assertIsNone(iso["zone"])
        self.assertIsNone(iso["recommendation"])
        self.assertIsNone(iso["limits_mm_s"])
        self.assertIsNone(iso["rms_mm_s"])
        self.assertFalse(res["normative_compliance_guaranteed"])
        self.assertAlmostEqual(res["shaft_freq_hz"], 29.5, places=4)

    def test_zero_rms_on_spinning_motor_never_classifies_excellent_or_recommends(self) -> None:
        res = dispatch_math_operation(
            {
                "op": "motor_vibration",
                "rpm": 1770,
                "rms_mm_s": 0.0,
                "motor_power_kw": 45,
                "support": "rigid",
            }
        )
        iso = res["iso_20816_3"]
        self.assertFalse(iso["classified"])
        self.assertEqual(iso["status"], "unclassified_zero_rms_reading")
        self.assertIsNone(iso["zone"])
        self.assertIsNone(iso["recommendation"])
        self.assertIsNone(iso["limits_mm_s"])

    def test_never_invents_rpm_power_support_or_line_freq(self) -> None:
        # Sem rpm: deve rejeitar explicitamente (nunca assumir 1770 RPM)
        with self.assertRaises(ValueError):
            dispatch_math_operation({"op": "motor_vibration"})
        with self.assertRaises(ValueError):
            dispatch_math_operation(
                {"op": "motor_vibration", "rms_mm_s": 1.2, "motor_power_kw": 45, "support": "rigid"}
            )

        # Sem motor_power_kw: não pode inventar 30 kW nem classificar
        no_kw = dispatch_math_operation(
            {"op": "motor_vibration", "rpm": 1770, "rms_mm_s": 1.2, "support": "rigid"}
        )
        self.assertFalse(no_kw["iso_20816_3"]["classified"])
        self.assertIn("motor_power_kw", no_kw["iso_20816_3"]["missing_fields"])
        self.assertIsNone(no_kw["iso_20816_3"]["zone"])
        self.assertIsNone(no_kw["iso_20816_3"]["recommendation"])
        self.assertIsNone(no_kw["diagnostic_frequencies_hz"]["2x_line_electrical"])

        # Sem support: não pode inventar 'rigid' nem classificar
        no_sup = dispatch_math_operation(
            {"op": "motor_vibration", "rpm": 1770, "rms_mm_s": 1.2, "motor_power_kw": 45}
        )
        self.assertFalse(no_sup["iso_20816_3"]["classified"])
        self.assertIn("support", no_sup["iso_20816_3"]["missing_fields"])
        self.assertIsNone(no_sup["iso_20816_3"]["zone"])
        self.assertIsNone(no_sup["iso_20816_3"]["recommendation"])

        # Suporte inválido não pode cair silenciosamente para 'rigid'
        for bad_support in ("", "unknown", "medium", 123, True):
            with self.subTest(support=bad_support), self.assertRaises(ValueError):
                dispatch_math_operation(
                    {
                        "op": "motor_vibration",
                        "rpm": 1770,
                        "rms_mm_s": 1.2,
                        "motor_power_kw": 45,
                        "support": bad_support,
                    }
                )

    def test_out_of_scope_iso_20816_3_does_not_classify(self) -> None:
        # Potência <= 15 kW está fora do escopo da ISO 20816-3
        small_motor = dispatch_math_operation(
            {"op": "motor_vibration", "rpm": 1770, "rms_mm_s": 1.0, "motor_power_kw": 15.0, "support": "rigid"}
        )
        self.assertFalse(small_motor["iso_20816_3"]["classified"])
        self.assertEqual(small_motor["iso_20816_3"]["status"], "out_of_scope_iso_20816_3")
        self.assertIsNone(small_motor["iso_20816_3"]["zone"])
        self.assertIsNone(small_motor["iso_20816_3"]["recommendation"])

        # Rotação fora de 120..15000 RPM está fora do escopo da ISO 20816-3
        for out_rpm in (90.0, 20000.0):
            with self.subTest(rpm=out_rpm):
                res = dispatch_math_operation(
                    {
                        "op": "motor_vibration",
                        "rpm": out_rpm,
                        "rms_mm_s": 1.0,
                        "motor_power_kw": 45.0,
                        "support": "flexible",
                    }
                )
                self.assertFalse(res["iso_20816_3"]["classified"])
                self.assertEqual(res["iso_20816_3"]["status"], "out_of_scope_iso_20816_3")
                self.assertIsNone(res["iso_20816_3"]["zone"])
                self.assertIsNone(res["iso_20816_3"]["recommendation"])

    def test_valid_classification_explicit_limits_and_no_normative_guarantee(self) -> None:
        # Alias power_kw aceito quando consistente; conflito rejeitado
        ok = dispatch_math_operation(
            {
                "op": "motor_vibration",
                "rpm": 1770,
                "rms_mm_s": 1.1,
                "power_kw": 45,
                "support": "rígido",
                "line_freq_hz": 60,
                "bearing": {
                    "n_balls": 9,
                    "ball_dia_mm": 12.7,
                    "pitch_dia_mm": 72.0,
                    "contact_angle_deg": 0.0,
                },
            }
        )
        self.assertTrue(ok["iso_20816_3"]["classified"])
        self.assertEqual(ok["iso_20816_3"]["support"], "rigid")
        self.assertEqual(ok["iso_20816_3"]["group"], "Group 2 (15-300 kW)")
        self.assertTrue(ok["iso_20816_3"]["zone"].startswith("A"))
        self.assertFalse(ok["normative_compliance_guaranteed"])
        self.assertGreaterEqual(len(ok["applicability_limits"]), 3)
        self.assertGreaterEqual(len(ok["uncertainty_notes"]), 3)
        self.assertTrue(any("escorregamento" in note.lower() for note in ok["uncertainty_notes"]))

        with self.assertRaises(ValueError):
            dispatch_math_operation(
                {
                    "op": "motor_vibration",
                    "rpm": 1770,
                    "rms_mm_s": 1.1,
                    "motor_power_kw": 45,
                    "power_kw": 75,
                    "support": "rigid",
                }
            )

    def test_rejects_nan_inf_and_invalid_bearing_fields(self) -> None:
        bad_vals = (float("nan"), float("inf"), float("-inf"), True)
        for bad in bad_vals:
            with self.subTest(field="rpm", bad=bad), self.assertRaises(ValueError):
                motor_vibration_analysis(rpm=bad, rms_mm_s=1.0, motor_power_kw=45.0, support="rigid")
            with self.subTest(field="rms_mm_s", bad=bad), self.assertRaises(ValueError):
                motor_vibration_analysis(rpm=1770.0, rms_mm_s=bad, motor_power_kw=45.0, support="rigid")
            with self.subTest(field="motor_power_kw", bad=bad), self.assertRaises(ValueError):
                motor_vibration_analysis(rpm=1770.0, rms_mm_s=1.0, motor_power_kw=bad, support="rigid")
            with self.subTest(field="line_freq_hz", bad=bad), self.assertRaises(ValueError):
                motor_vibration_analysis(
                    rpm=1770.0, rms_mm_s=1.0, motor_power_kw=45.0, support="rigid", line_freq_hz=bad
                )
            with self.subTest(field="bearing.ball_dia_mm", bad=bad), self.assertRaises(ValueError):
                motor_vibration_analysis(
                    rpm=1770.0,
                    bearing={"n_balls": 9, "ball_dia_mm": bad, "pitch_dia_mm": 72.0, "contact_angle_deg": 0.0},
                )


class TestElectricalCircuitSafety(unittest.TestCase):
    def test_requires_explicit_core_parameters_and_rejects_invalid_phases(self) -> None:
        # Não pode inventar tensão, resistência, frequência ou fases
        with self.assertRaises(ValueError):
            dispatch_math_operation({"op": "electrical_circuit"})
        for missing_key in ("voltage_v", "r_ohm", "freq_hz", "phases"):
            payload = {"op": "electrical_circuit", "voltage_v": 220, "r_ohm": 10, "freq_hz": 60, "phases": 1}
            del payload[missing_key]
            with self.subTest(missing=missing_key), self.assertRaises(ValueError):
                dispatch_math_operation(payload)

        # Fases inválidas jamais podem cair silenciosamente em monofásico
        for bad_phase in (0, 2, 4, -1, -3, 1.5, 3.2, float("nan"), float("inf"), True, False, "2", "trifasico", None):
            with self.subTest(phases=bad_phase), self.assertRaises(ValueError):
                dispatch_math_operation(
                    {"op": "electrical_circuit", "voltage_v": 380, "r_ohm": 12, "freq_hz": 60, "phases": bad_phase}
                )

    def test_rejects_nan_inf_and_invalid_target_pf(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(field="voltage_v", bad=bad), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=bad, r_ohm=10.0, freq_hz=60.0, phases=1)
            with self.subTest(field="r_ohm", bad=bad), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=220.0, r_ohm=bad, freq_hz=60.0, phases=1)
            with self.subTest(field="l_henry", bad=bad), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=220.0, r_ohm=10.0, l_henry=bad, freq_hz=60.0, phases=1)
            with self.subTest(field="c_farad", bad=bad), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=220.0, r_ohm=10.0, c_farad=bad, freq_hz=60.0, phases=1)
            with self.subTest(field="freq_hz", bad=bad), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=220.0, r_ohm=10.0, freq_hz=bad, phases=1)
            with self.subTest(field="target_pf", bad=bad), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=220.0, r_ohm=10.0, freq_hz=60.0, phases=1, target_pf=bad)

        for bad_pf in (-0.5, 0.0, 1.01, 2.0):
            with self.subTest(target_pf=bad_pf), self.assertRaises(ValueError):
                electrical_circuit_analysis(voltage_v=220.0, r_ohm=10.0, freq_hz=60.0, phases=1, target_pf=bad_pf)

    def test_optional_target_pf_and_applicability_disclosures(self) -> None:
        res = dispatch_math_operation(
            {"op": "electrical_circuit", "voltage_v": 220, "r_ohm": 10, "l_henry": 0.02, "freq_hz": 60, "phases": 1}
        )
        self.assertEqual(res["phases"], 1)
        self.assertIsNone(res["pf_correction"]["target_pf"])
        self.assertIsNone(res["pf_correction"]["compliant_now"])
        self.assertIsNone(res["pf_correction"]["qc_needed_var"])
        self.assertFalse(res["normative_compliance_guaranteed"])
        self.assertGreaterEqual(len(res["applicability_limits"]), 3)
        self.assertGreaterEqual(len(res["uncertainty_notes"]), 3)
        self.assertTrue(res["precision_ok"])
        self.assertLess(res["verified_error_pct"], 0.01)

        # Carga puramente indutiva (P = 0 W): não deve explodir tan(pi/2) nem inventar banco capacitivo
        pure_l = dispatch_math_operation(
            {"op": "electrical_circuit", "voltage_v": 220, "r_ohm": 0, "l_henry": 0.1, "freq_hz": 60, "phases": 1, "target_pf": 0.92}
        )
        self.assertEqual(pure_l["power"]["nature"], "indutivo")
        self.assertIsNone(pure_l["pf_correction"]["qc_needed_var"])
        self.assertIn("reason", pure_l["pf_correction"])


class TestNonFiniteRejectionAcrossMathOps(unittest.TestCase):
    def test_non_finite_inputs_rejected_globally(self) -> None:
        cases = [
            {"op": "eval", "expr": "x + 1", "vars": {"x": float("nan")}},
            {"op": "eval", "expr": "x + 1", "vars": {"x": float("inf")}},
            {"op": "derivative", "expr": "x^2", "var": "x", "point": float("nan")},
            {"op": "integral", "expr": "x^2", "var": "x", "lower": 0.0, "upper": float("inf")},
            {"op": "taylor_series", "expr": "sin(x)", "x0": float("nan")},
            {"op": "ode_solve", "rhs_expr": "-y", "t0": 0.0, "y0": float("inf"), "t_end": 1.0},
            {"op": "transfer_laplace", "num": [1.0], "den": [1.0, float("nan")]},
            {"op": "bode_response", "num": [1.0], "den": [1.0, 1.0], "w_min": float("nan"), "w_max": 10.0},
            {"op": "fft", "samples": [0.0, float("nan"), 1.0], "sample_rate_hz": 100.0},
            {"op": "linear_algebra", "matrix": [[1.0, float("inf")], [0.0, 1.0]]},
            {"op": "svd_pca", "matrix": [[1.0, float("nan")], [0.0, 1.0]]},
            {"op": "stats_prob", "values": [1.0, 2.0, float("-inf")]},
        ]
        for payload in cases:
            with self.subTest(op=payload["op"]), self.assertRaises(ValueError):
                dispatch_math_operation(payload)

        # Garantir que cálculos finitos válidos continuam funcionando sem regressão
        ok = dispatch_math_operation({"op": "eval", "expr": "sin(x)", "vars": {"x": math.pi / 2.0}})
        self.assertAlmostEqual(ok["value"], 1.0, places=9)
        self.assertTrue(ok["precision_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
