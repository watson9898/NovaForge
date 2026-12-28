"""Servidor MCP stdio completo (Tools + Resources + Prompts, JSON-RPC 2.0, zero dependências extras).

Compatível com Gemini CLI, Claude Code e Codex CLI sem abrir portas de rede.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .blackboard import BlackboardDB
from .config import EVIDENCE, PROFILES, ForgeConfig
from .doctor import run_doctor
from .domain_router import classify_domain
from .knowledge import KnowledgeBase
from .math_sandbox import dispatch_math_operation
from .planner import plan_and_precompute
from .provenance import ProvenanceLedger
from .report import build_report, render_report_markdown
from .sandbox import run_python_sandbox
from .units import dispatch_unit_operation

PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "novaforge_math",
        "description": (
            "Cálculo determinístico fail-closed (SymPy/SciPy/NumPy) com cross-check independente: "
            "eval, derivative, integral, taylor_series, ode_solve, laplace, inverse_laplace, "
            "transfer_laplace, transfer_z, bode_response, control_margins, fft, linear_algebra, "
            "svd_pca, stats_prob, electrical_circuit, motor_vibration, structural_beam, uncertainty. "
            "Nunca inventa parâmetros ausentes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "payload": {"type": "object", "description": "Objeto JSON da operação matemática."}
            },
            "required": ["payload"],
        },
    },
    {
        "name": "novaforge_units",
        "description": (
            "Conversão exata SI, checagem dimensional de equações e propagação dimensional em fórmulas "
            "(op='convert', 'check' ou 'formula_check'). Detecta somas incompatíveis (ex.: R + L) e transcendentais inválidas."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "payload": {"type": "object", "description": "Ex.: {'op':'formula_check','expr':'1/(2*pi*sqrt(L*C))','vars':{'L':'H','C':'F'},'target_unit':'Hz'}."}
            },
            "required": ["payload"],
        },
    },
    {
        "name": "novaforge_search_kb",
        "description": "Busca local na biblioteca e guias técnicos (FTS5 + vetores float32 se indexados) com número de página em PDF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Consulta técnica."},
                "max_tokens": {"type": "integer", "description": "Orçamento máximo aproximado de tokens (default 900)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "novaforge_verify_code",
        "description": "Auditoria AST + política de segurança e execução isolada opcional (sem rede, timeout rígido) de trecho Python.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Código Python para verificar."},
                "execute": {"type": "boolean", "description": "Se true, executa no sandbox isolado."},
                "timeout_sec": {"type": "number", "description": "Limite de tempo em segundos (0.2..15)."},
            },
            "required": ["code"],
        },
    },
    {
        "name": "novaforge_report",
        "description": "Executa operação em math_sandbox e gera laudo técnico reproduzível com hashes SHA-256, limites e incertezas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "payload": {"type": "object"},
                "format": {"type": "string", "enum": ["markdown", "json"]},
            },
            "required": ["title", "payload"],
        },
    },
    {
        "name": "novaforge_doctor",
        "description": "Autodiagnóstico determinístico do NovaForge (SQLite/FTS5, cobertura float32 BLOB, libs científicas, RAM/VRAM).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "novaforge_reconcile",
        "description": (
            "Confronta uma resposta textual candidata contra resultados determinísticos (math/units), "
            "rastreando proveniência (grandeza física + unidade SI + origem) e detectando contradições."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Texto final candidato para auditar."},
                "tool_result": {"type": "object", "description": "Objeto JSON retornado por novaforge_math ou novaforge_units."},
                "user_goal": {"type": "string", "description": "Pedido original opcional para rastrear entradas do usuário."},
            },
            "required": ["text", "tool_result"],
        },
    },
    {
        "name": "novaforge_plan",
        "description": (
            "Decompõe um pedido complexo em subtarefas, consulta os micro-modelos locais da Inteligência Própria "
            "(intenção, ferramentas multi-label, confiança/abstenção) e pré-executa cálculos/conversões determinísticas."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Solicitação natural (simples ou composta) do usuário."},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "novaforge_lean_verify",
        "description": (
            "Verificação formal matemática e de invariantes de engenharia em Lean 4 (fail-closed: bloqueia sorry, "
            "admit, axiom customizado e unsafe). Aceita código Lean direto (`code`) ou `payload` estruturado "
            "(op='verify', 'safety_factor', 'rpm_to_hz', 'bounds_check')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Código Lean 4 completo para verificar no kernel."},
                "payload": {"type": "object", "description": "Payload estruturado opcional (ex.: {'op':'safety_factor','allowable':250,'actual':100,'min_fs':1.5})."},
                "timeout_sec": {"type": "number", "description": "Timeout máximo em segundos (1..60, padrão 15)."},
                "allow_axioms": {"type": "boolean", "description": "Permite declarações `axiom` (padrão false)."},
            },
        },
    },
    {
        "name": "novaforge_engineering_catalog",
        "description": (
            "Consulta determinística offline de materiais (metais + filamentos FDM anisotrópicos), "
            "roscas métricas ISO (furo de broca e passante FDM) e rolamentos (com BPFO/BPFI/BSF/FTF)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "payload": {"type": "object", "description": "Ex.: {'op':'material','name':'petg'} ou {'op':'thread','size':'M6'} ou {'op':'bearing','code':'6205','rpm':1770}."},
            },
            "required": ["payload"],
        },
    },
    {
        "name": "novaforge_certify_design",
        "description": (
            "Compilador de Projeto Certificado: combina Catálogo + Física (viga/placa) + Prova Formal Lean 4 + "
            "CAD Paramétrico JSON + hash SHA-256."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {"type": "object", "description": "Ex.: {'material':'petg','fastener':'M6','load_n':80,'length_mm':70,'width_mm':40,'min_safety_factor':2.0}."},
                "format": {"type": "string", "enum": ["json", "markdown"]},
            },
            "required": ["spec"],
        },
    },
    {
        "name": "novaforge_pot_physics",
        "description": (
            "Executa script curto Program-of-Thought de engenharia em sandbox isolado com SymPy + Pint pré-injetados "
            "(guarda dimensional SI automática; deve atribuir resultado a RESULT)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Código Python usando ureg/Q_/sp/math atribuindo a RESULT."},
                "timeout_sec": {"type": "number", "description": "Timeout em segundos (0.5..15)."},
            },
            "required": ["code"],
        },
    },
]


class NovaForgeMCPServer:
    def __init__(self, config: Optional[ForgeConfig] = None) -> None:
        self.config = config or ForgeConfig()
        self._db: Optional[BlackboardDB] = None
        self._kb: Optional[KnowledgeBase] = None

    def _get_kb(self) -> KnowledgeBase:
        if self._kb is None:
            self._db = BlackboardDB(self.config.db_path)
            self._kb = KnowledgeBase(self._db, self.config)
            self._kb.sync_index_sync(force=False)
        return self._kb

    def list_resources(self) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = [
            {
                "uri": "novaforge://system/doctor",
                "name": "NovaForge System Health",
                "description": "Autodiagnóstico SQLite/FTS5, cobertura vetorial float32, pacotes e memória.",
                "mimeType": "application/json",
            }
        ]
        if self.config.skills_dir.is_dir():
            root = self.config.skills_dir.resolve()
            for md in sorted(self.config.skills_dir.glob("*.md")):
                try:
                    res = md.resolve()
                    res.relative_to(root)
                except (OSError, ValueError):
                    continue
                resources.append({
                    "uri": f"novaforge://skill/{md.stem}",
                    "name": md.stem,
                    "description": f"Guia técnico local: {md.stem}",
                    "mimeType": "text/markdown",
                })
        return resources

    def read_resource(self, uri: str) -> Dict[str, Any]:
        if uri == "novaforge://system/doctor":
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(run_doctor(self.config), ensure_ascii=False, indent=2),
                }]
            }
        prefix = "novaforge://skill/"
        if uri.startswith(prefix) and self.config.skills_dir.is_dir():
            stem = uri[len(prefix):].strip()
            if "/" in stem or "\\" in stem or ".." in stem:
                raise ValueError("URI de skill inválida.")
            root = self.config.skills_dir.resolve()
            target = (root / f"{stem}.md").resolve()
            target.relative_to(root)
            if target.is_file():
                return {
                    "contents": [{
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": target.read_text(encoding="utf-8", errors="replace"),
                    }]
                }
        raise ValueError(f"Recurso MCP não encontrado: {uri}")

    def list_prompts(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": f"perfil_{name}",
                "description": desc,
                "arguments": [
                    {"name": "objetivo", "description": "Problema técnico ou hipótese a analisar.", "required": True}
                ],
            }
            for name, desc in PROFILES.items()
        ]

    def get_prompt(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        key = name[len("perfil_"):] if name.startswith("perfil_") else name
        if key not in PROFILES:
            raise ValueError(f"Prompt MCP desconhecido: {name}")
        objetivo = str(arguments.get("objetivo") or "").strip()
        if not objetivo:
            raise ValueError("Argumento 'objetivo' é obrigatório.")
        return {
            "description": PROFILES[key],
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": f"[CONTRATO NOVAFORGE · {key.upper()}]\n{EVIDENCE.strip()}\n{PROFILES[key]}\n\n[OBJETIVO]\n{objetivo}",
                    },
                }
            ],
        }

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "novaforge_math":
            res = dispatch_math_operation(args["payload"])
            return {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_units":
            res = dispatch_unit_operation(args["payload"])
            return {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_search_kb":
            query = str(args.get("query") or "").strip()
            max_tok = int(args.get("max_tokens") or self.config.ctx_budget_tokens)
            kb = self._get_kb()
            bundle = kb.retrieve_sync(query, classify_domain(query), max_tokens=max(100, min(max_tok, 4000)))
            return {"content": [{"type": "text", "text": json.dumps(bundle.skills, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_verify_code":
            code = str(args.get("code") or "")
            if args.get("execute"):
                rep = run_python_sandbox(code, timeout_sec=float(args.get("timeout_sec") or 4.0))
                out = rep.to_dict()
            else:
                from .verifier import verify_python_code

                checks = [c.to_dict() for c in verify_python_code(code)]
                out = {"executed": False, "passed": all(c["passed"] for c in checks), "checks": checks}
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_report":
            payload = args["payload"]
            res = dispatch_math_operation(payload)
            rep = build_report(str(args.get("title") or "Análise Técnica"), payload, res)
            fmt = str(args.get("format") or "markdown").lower()
            text = json.dumps(rep, ensure_ascii=False, indent=2) if fmt == "json" else render_report_markdown(rep)
            return {"content": [{"type": "text", "text": text}]}
        if name == "novaforge_doctor":
            return {"content": [{"type": "text", "text": json.dumps(run_doctor(self.config), ensure_ascii=False, indent=2)}]}
        if name == "novaforge_reconcile":
            led = ProvenanceLedger()
            if args.get("user_goal"):
                led.record_user_goal(str(args["user_goal"]))
            led.record_tool_result("verified_tool", args["tool_result"])
            rec = led.audit_final_text(str(args.get("text") or ""))
            out = {"provenance": led.to_summary(), "reconciliation": rec.to_dict()}
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_plan":
            led = ProvenanceLedger()
            goal_txt = str(args.get("goal") or "")
            led.record_user_goal(goal_txt)
            plan = plan_and_precompute(goal_txt, ledger=led)
            out = {
                "plan": plan.to_summary(),
                "precomputed_results": [r["result"] for r in plan.precomputed_records],
                "prompt_evidence_block": plan.prompt_evidence_block,
                "provenance": led.to_summary(),
            }
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_lean_verify":
            from .lean_verifier import synthesize_engineering_proof, verify_lean_code

            if isinstance(args.get("payload"), dict):
                payload = dict(args["payload"])
                if "timeout_sec" in args and "timeout_sec" not in payload:
                    payload["timeout_sec"] = args["timeout_sec"]
                if "allow_axioms" in args and "allow_axioms" not in payload:
                    payload["allow_axioms"] = args["allow_axioms"]
                out = synthesize_engineering_proof(payload)
            else:
                code = str(args.get("code") or "")
                rep = verify_lean_code(
                    code,
                    timeout_sec=float(args.get("timeout_sec") or 15.0),
                    allow_axioms=bool(args.get("allow_axioms", False)),
                )
                out = rep.to_dict()
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_engineering_catalog":
            from .engineering_db import dispatch_catalog_operation
            out = dispatch_catalog_operation(args["payload"])
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]}
        if name == "novaforge_certify_design":
            from .certified_design import certify_structural_plate, render_certificate_markdown
            cert = certify_structural_plate(args["spec"])
            fmt = str(args.get("format") or "json").lower()
            text = render_certificate_markdown(cert) if fmt == "markdown" else json.dumps(cert, ensure_ascii=False, indent=2)
            return {"content": [{"type": "text", "text": text}]}
        if name == "novaforge_pot_physics":
            from .pot_engine import run_pot_engineering
            rep = run_pot_engineering(str(args.get("code") or ""), timeout_sec=float(args.get("timeout_sec") or 5.0))
            return {"content": [{"type": "text", "text": json.dumps(rep.to_dict(), ensure_ascii=False, indent=2)}]}
        raise ValueError(f"Ferramenta MCP desconhecida: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if msg_id is None:
            return None

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                        "serverInfo": {"name": "novaforge", "version": __version__},
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_SPEC}}
            if method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = params.get("arguments") or {}
                if not isinstance(tool_args, dict):
                    raise ValueError("arguments deve ser um objeto JSON.")
                return {"jsonrpc": "2.0", "id": msg_id, "result": self.call_tool(tool_name, tool_args)}
            if method == "resources/list":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": self.list_resources()}}
            if method == "resources/read":
                return {"jsonrpc": "2.0", "id": msg_id, "result": self.read_resource(str(params.get("uri") or ""))}
            if method == "prompts/list":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"prompts": self.list_prompts()}}
            if method == "prompts/get":
                p_args = params.get("arguments") or {}
                if not isinstance(p_args, dict):
                    raise ValueError("arguments deve ser um objeto JSON.")
                return {"jsonrpc": "2.0", "id": msg_id, "result": self.get_prompt(str(params.get("name") or ""), p_args)}
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Método não suportado: {method}"},
            }
        except Exception as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": str(exc)}],
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": str(exc)},
            }


def serve_stdio(config: Optional[ForgeConfig] = None) -> int:
    server = NovaForgeMCPServer(config)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("Mensagem JSON-RPC deve ser objeto.")
        except (ValueError, json.JSONDecodeError) as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        else:
            resp = server.handle_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
