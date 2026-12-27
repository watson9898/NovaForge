import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from nova_forge.blackboard import BlackboardDB
from nova_forge.config import ForgeConfig, infer_operation
from nova_forge.council import classify_domain, CouncilOrchestrator
from nova_forge.evolution import EvolutionEngine
from nova_forge.knowledge import KnowledgeBase
from nova_forge.terminal import choose, clean


class ProductTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.cfg = ForgeConfig(db_path=root/"db.sqlite", academic_dir=root/"library",
                               skills_dir=root/"guides", learned_skills_dir=root/"learned")
        self.cfg.academic_dir.mkdir()
        self.db = BlackboardDB(self.cfg.db_path)
        self.kb = KnowledgeBase(self.db, self.cfg)

    def test_no_personal_context(self):
        self.assertIsNone(self.cfg.user_skills_dir)
        marker = "CANARY_a21fcb"
        sid = self.db.create_session_sync(marker, "math", "single_fast")
        self.db.add_turn_sync(sid, 1, "coder", marker, marker, marker, {"x":marker})
        self.db.add_verification_sync(sid, 1, True, 1, [{"message":marker}], marker)
        self.db.finish_session_sync(sid,"completed",marker,1,10)
        with closing(sqlite3.connect(self.cfg.db_path)) as conn:
            self.assertNotIn(marker, "\n".join(conn.iterdump()))
        evo = EvolutionEngine(self.db, self.cfg)
        evo.apply_session_feedback_sync(sid, True)
        evo.apply_session_feedback_sync(sid, True)
        self.assertEqual(self.db.get_bandit_stats_sync()[0]["pulls"], 1)

    def test_search_regression(self):
        self.cfg.skills_dir = ForgeConfig().skills_dir
        self.kb.sync_index_sync()
        for query, target in (
            ("Analise a vibração de um motor de 1770 rpm", "motor-vibration"),
            ("Calcule o fator de potência de um circuito trifásico", "electrical-engineering"),
            ("Modele uma peça no OpenSCAD", "software-openscad"),
            ("sensor esp32 temperatura", "metodo-experimental"),
            ("qual fatiador usar no bambu studio", "software-bambu"),
        ):
            with self.subTest(query=query):
                found = self.kb.retrieve_sync(query, classify_domain(query))
                self.assertTrue(found.skills[0]["title"].startswith(target), found.skills[0]["title"])
        self.assertFalse(self.kb.retrieve_sync("de um com para", "general").skills)

    def test_reindex_removes_stale_and_preserves_long_sections(self):
        p = self.cfg.academic_dir/"x.md"
        p.write_text("## Inicio\n" + "amostra " * 11000 + " marcadorfinal", encoding="utf8")
        self.kb.sync_index_sync()
        self.assertTrue(self.kb.retrieve_sync("marcadorfinal","general").skills)
        p.unlink()
        self.kb.sync_index_sync()
        self.assertFalse(self.kb.retrieve_sync("marcadorfinal","general").skills)

    def test_pdf_physical_page(self):
        import pymupdf
        with pymupdf.open() as doc:
            for _ in range(83):
                doc.new_page()
            doc[82].insert_text((40,40),"termoteste")
            doc.save(self.cfg.academic_dir/"guia.pdf")
        self.kb.sync_index_sync()
        self.assertIn("p. 83",self.kb.retrieve_sync("termoteste","general").skills[0]["title"])

    def test_vector_without_lexical_overlap(self):
        (self.cfg.academic_dir/"a.txt").write_text("máquina",encoding="utf8")
        self.kb.sync_index_sync()
        client = AsyncMock()
        client.embed.return_value = [[1,0]]
        asyncio.run(self.kb.index_embeddings_batch(client,"mock"))
        found = self.kb.retrieve_sync("motor","general",query_embedding=[1,0],embed_model="mock")
        self.assertTrue(found.skills)
        self.assertFalse(self.kb.retrieve_sync("motor","general",query_embedding=[1,0],embed_model="other").skills)

    def test_missing_measurements_stop_before_inference(self):
        client = AsyncMock()
        client.list_models.return_value = ["qwen2.5:3b"]
        council = CouncilOrchestrator(self.cfg,self.db,self.kb,EvolutionEngine(self.db,self.cfg),client)
        async def collect():
            return [e async for e in council.run_stream("teste",math_op={"op":"motor_vibration","rpm":1770})]
        events = asyncio.run(collect())
        self.assertEqual(events[-1]["type"],"error")
        client.chat_stream.assert_not_called()
        self.assertFalse(self.db.get_bandit_stats_sync())

    def test_route_and_machine(self):
        self.assertIsNone(infer_operation("calcule o motor com 1770 rpm"))
        self.assertEqual(infer_operation("1770 rpm em Hz")["expr"], "1770/60")
        self.assertEqual(infer_operation("quanto é 2+2?")["expr"], "2+2")
        models = [SimpleNamespace(name=n,size_bytes=m*2**20) for n,m in
                  [("large",4500),("nomic-embed-text",250),("tiny",700)]]
        self.assertEqual(choose(models,2600),"tiny")
        self.assertIsNone(choose(models[1:2],2600))
        self.assertNotIn("\x1b",clean("\x1b[31m"))
