"""Gramáticas GBNF (GGML Backus-Naur Form) para decodificação 100% restrita no `llama-server`.

Elimina erros de JSON malformado ou ferramentas inexistentes em modelos pequenos (ex.: Qwen2.5-3B
na GTX 1650 de 4 GB VRAM), forçando a saída token a token dentro do contrato do NovaForge.
"""

from __future__ import annotations

from typing import Any

# Gramática GBNF estrita para o Roteador F2 ({"subtasks":[...],"missing_info":[...]})
ROUTER_GBNF = r'''
root   ::= "{" ws "\"subtasks\"" ws ":" ws subtask-list "," ws "\"missing_info\"" ws ":" ws string-list ws "}" ws
subtask-list ::= "[" ws (subtask ("," ws subtask)*)? "]" ws
subtask ::= "{" ws "\"tool\"" ws ":" ws tool-name "," ws "\"args\"" ws ":" ws object ws "}" ws
tool-name ::= "\"units_convert\"" | "\"units_check\"" | "\"calc\"" | "\"formula_eval\"" | "\"uncertainty\"" | "\"iso20816\"" | "\"beam\"" | "\"control\"" | "\"code_test\"" | "\"kb_search\"" | "\"lean\"" | "\"catalog\"" | "\"none\""
string-list ::= "[" ws (string ("," ws string)*)? "]" ws
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array  ::= "[" ws (value ("," ws value)*)? "]" ws
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws     ::= [ \t\n\r]*
'''

# Gramática GBNF estrita para o loop ReAct do tool_agent (tool | tools | final)
TOOL_AGENT_GBNF = r'''
root ::= tool-call | tools-call | final-call
tool-call  ::= "{" ws "\"action\"" ws ":" ws "\"tool\"" ws "," ws "\"name\"" ws ":" ws agent-tool "," ws "\"args\"" ws ":" ws object ws "}" ws
tools-call ::= "{" ws "\"action\"" ws ":" ws "\"tools\"" ws "," ws "\"calls\"" ws ":" ws "[" ws call-item ("," ws call-item)* "]" ws "}" ws
call-item  ::= "{" ws "\"name\"" ws ":" ws agent-tool "," ws "\"args\"" ws ":" ws object ws "}" ws
final-call ::= "{" ws "\"action\"" ws ":" ws "\"final\"" ws "," ws "\"answer\"" ws ":" ws string ws "}" ws
agent-tool ::= "\"math\"" | "\"units\"" | "\"kb_search\"" | "\"verify_code\"" | "\"lean\"" | "\"pot\"" | "\"catalog\""
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array  ::= "[" ws (value ("," ws value)*)? "]" ws
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws     ::= [ \t\n\r]*
'''


def attach_gbnf_grammar(options: dict[str, Any], grammar_name: str = "router") -> dict[str, Any]:
    """Anexa a gramática GBNF correspondente às opções enviadas ao `llama-server` sem mutar o original."""
    opts = dict(options)
    if grammar_name == "router":
        opts["grammar"] = ROUTER_GBNF.strip()
    elif grammar_name == "tool_agent":
        opts["grammar"] = TOOL_AGENT_GBNF.strip()
    else:
        raise ValueError(f"Gramática GBNF desconhecida: {grammar_name!r}")
    return opts
