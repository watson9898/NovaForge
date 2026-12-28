"""Distribuição por lista positiva, validação anti-vazamento e manifesto SHA-256."""
from __future__ import annotations

import hashlib
import os
import re
from io import BytesIO
from pathlib import Path
from typing import List
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
VERSION = "5.2.0"

FILES = """
LICENSE assets/terminal.png assets/unidades.png assets/malha.png
examples/flange.stl examples/flange.json examples/flange.png
evals/compare_rpm.py evals/rpm.json
NovaForge.exe README.md pyproject.toml .gitignore
Instalar.cmd tools/windows.ps1 assets/novaforge_icon.ico assets/novaforge_icon.svg
evals/RESULTS.md evals/run_ood.py evals/human_ood.jsonl evals/human_ood_dev.jsonl evals/human_ood_test.jsonl
skills/learned/README.md
models/LEIA_AQUI.txt
evals/golden_set.json evals/run_eval.py evals/independent_eval.py
tools/package.py tools/NovaForge.ico tools/build.ps1 tools/Launcher.cs
lean/lean-toolchain lean/lakefile.toml lean/lake-manifest.json lean/NovaForge.lean
lean/NovaForge/Units.lean lean/NovaForge/Safety.lean lean/NovaForge/Control.lean lean/NovaForge/Foundations.lean
""".split()

for directory, suffix, names in (
    ("nova_forge", ".py", """__init__ __main__ acceptance blackboard cli config council
        cad certified_design claims collab engineering_db fs_code_tools gbnf lean_verifier
        memory_graph normalizer onnx_router openrouter_bridge pot_engine rlvr_distill router
        doctor domain_router evolution intelligence knowledge llm_client local math_sandbox mcp_server
        planner proc_lock provenance report sandbox terminal tool_agent units verifier"""),
    ("nova_forge/runtime", ".py", "__init__ engine gguf registry server"),
    ("tests", ".py", """test_e2e_live test_engineering test_lean test_offline test_product test_runtime test_unit test_v3
        test_cad test_v5_claims test_v5_collab test_v5_integrations test_v5_router test_v52_capabilities"""),
    ("skills", ".md", """ai-foundations-canon cad-parametric-and-software-patterns electrical-engineering-power-systems
        engineering-math-handbook lean4-formal-verification math-engineering-phd-curriculum metodo-experimental
        workflow-clean-minimal-code workflow-systematic-debugging workflow-verification-discipline
        motor-vibration-predictive-iso20816 programming-languages-canon software-bambu-studio-a1-fdm
        software-hardware-architecture software-openscad-parametric-3d"""),
):
    FILES.extend(f"{directory}/{n}{suffix}" for n in names.split())

SENSITIVE = re.compile(
    r"(?i)(?:[A-Z]:[/\\]+Users[/\\]+|/(?:home|Users)/[^/\n]+/|"
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:sk-|ghp_|AIza)[a-z0-9_-]{24,})"
)


def load_denylist() -> List[str]:
    """Lê termos proibidos externos via NOVAFORGE_DENYLIST (caminho de arquivo ou lista separada por vírgula/ponto-e-vírgula).

    Nenhum termo pessoal deve ser gravado dentro deste script ou no repositório.
    """
    raw = os.environ.get("NOVAFORGE_DENYLIST", "").strip()
    if not raw:
        return []
    candidate = Path(raw)
    if candidate.is_file():
        lines = candidate.read_text(encoding="utf-8", errors="ignore").splitlines()
        return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    return [item.strip() for item in re.split(r"[,;\n]+", raw) if item.strip()]


def scan_bytes(name: str, body: bytes, denylist: List[str]) -> None:
    """Falha fechado se encontrar identificador sensível ou termo da deny-list externa."""
    for encoding in ("utf-8", "utf-16-le"):
        # Não juntar fragmentos de texto separados por bytes inválidos de arquivos binários.
        text = body.decode(encoding, errors="replace")
        if SENSITIVE.search(text):
            raise ValueError(f"Possível identificador sensível em {name}. Revise antes de distribuir.")
        low = text.casefold()
        for term in denylist:
            if term.casefold() in low:
                raise ValueError(f"Termo da deny-list externa detectado em {name}. (valor omitido por privacidade)")


def package() -> Path:
    out = ROOT / "dist"
    out.mkdir(exist_ok=True)
    if out.resolve() != out:
        raise ValueError("Destino externo")
    denylist = load_denylist()
    target = out / f"NovaForge-{VERSION}.zip"
    buffer = BytesIO()
    manifest_lines: List[str] = []

    with ZipFile(buffer, "w") as z:
        for name in sorted(dict.fromkeys(FILES)):
            file = ROOT / name
            if file.resolve() != file or not file.is_file():
                raise ValueError(f"Arquivo obrigatório ausente ou link externo: {name}")
            body = file.read_bytes()
            scan_bytes(name, body, denylist)
            manifest_lines.append(f"{hashlib.sha256(body).hexdigest()}  NovaForge/{name}")
            info = ZipInfo("NovaForge/" + name)
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, body)
        manifest_bytes = ("\n".join(manifest_lines) + "\n").encode("utf-8")
        info = ZipInfo("NovaForge/MANIFEST.sha256")
        info.compress_type = ZIP_DEFLATED
        z.writestr(info, manifest_bytes)

    with ZipFile(buffer) as z:
        if z.testzip() is not None:
            raise ValueError("Falha de CRC na validação do ZIP")
        expected = len(set(FILES)) + 1
        if len(z.namelist()) != expected:
            raise ValueError(f"Contagem inesperada no ZIP: {len(z.namelist())} != {expected}")

    raw_zip = buffer.getvalue()
    digest = hashlib.sha256(raw_zip).hexdigest()
    pending = target.with_suffix(".tmp")
    with pending.open("wb") as stream:
        stream.write(raw_zip)
    pending.replace(target)
    (out / f"{target.name}.sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    print(f"{target.name} {len(set(FILES))} arquivos (+ MANIFEST.sha256) sha256={digest} denylist={len(denylist)}")
    return target


if __name__ == "__main__":
    package()
