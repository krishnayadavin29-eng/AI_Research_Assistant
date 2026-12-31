"""Credential-free regression tests for Gemini and index compatibility."""
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

import config
from chains import qa_chain, summary_chain
from memory.chat_memory import ChatMemory
from pipeline import ResearchPipeline
from retrieval import vector_store

rewrite_query = importlib.import_module("retrieval.rewrite_query")


class SyntheticEmbeddings(Embeddings):
    """Deterministic vectors; no remote embedding calls."""
    def embed_query(self, text):
        return [1.0, 0.0] if "rowan" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def block_message(text):
    return AIMessage(content=[{"type": "text", "text": text}])


class GeminiResponseTests(unittest.TestCase):
    def test_content_blocks_and_variant_deduplication(self):
        with patch.object(rewrite_query, "ChatGoogleGenerativeAI") as llm:
            llm.return_value.invoke.return_value = block_message(
                '[" original ", " rainfall ", "", "rainfall", "station", "weather", "extra"]'
            )
            self.assertEqual(
                rewrite_query.rewrite_query("original"),
                ["original", "rainfall", "station", "weather"],
            )

    def test_fenced_json_rewrite(self):
        with patch.object(rewrite_query, "ChatGoogleGenerativeAI") as llm:
            llm.return_value.invoke.return_value = block_message(
                '```json\n["rainfall"]\n```'
            )
            self.assertEqual(rewrite_query.rewrite_query("original"), ["original", "rainfall"])

    def test_invalid_rewrite_falls_back(self):
        with patch.object(rewrite_query, "ChatGoogleGenerativeAI") as llm:
            for invalid in ('{"query": "rainfall"}', '["rainfall", 1]', 'not JSON'):
                llm.return_value.invoke.return_value = block_message(invalid)
                self.assertEqual(rewrite_query.rewrite_query("original"), ["original"])

    def test_plain_answers_and_summaries_from_blocks(self):
        with patch.object(qa_chain, "ChatGoogleGenerativeAI") as qa, patch.object(
            summary_chain, "ChatGoogleGenerativeAI"
        ) as summary:
            qa.return_value.invoke.return_value = block_message("An answer.")
            summary.return_value.invoke.return_value = block_message("A summary.")
            self.assertEqual(
                qa_chain.answer_question("Question?", [], ChatMemory()), "An answer."
            )
            self.assertEqual(summary_chain.summarise_documents([]), "A summary.")


class IndexMigrationTests(unittest.TestCase):
    def test_model_paths_are_distinct_and_safe(self):
        a = config.vector_store_path_for_model("gemini-embedding-001")
        b = config.vector_store_path_for_model("gemini-embedding-2")
        adversarial = config.vector_store_path_for_model("../../weird/model")
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, config.LEGACY_VECTOR_STORE_PATH)
        self.assertEqual(Path(adversarial).parent, Path(config.LEGACY_VECTOR_STORE_PATH).parent)

    def test_ingest_query_and_reload_without_touching_legacy_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            documents = root / "papers"
            documents.mkdir()
            (documents / "rowan.txt").write_text("Station Rowan logged 17 mm of rainfall.")
            (documents / "unrelated.txt").write_text("This paper discusses ocean currents.")
            legacy = root / "faiss_index"
            legacy.mkdir()
            (legacy / "index.faiss").write_bytes(b"legacy vectors")
            (legacy / "index.pkl").write_bytes(b"legacy metadata")
            with patch.object(config, "LEGACY_VECTOR_STORE_PATH", str(legacy)):
                new_path = config.vector_store_path_for_model(config.EMBEDDING_MODEL)
                with patch.object(config, "VECTOR_STORE_PATH", new_path), patch.object(
                    vector_store, "get_embedding_model", return_value=SyntheticEmbeddings()
                ), patch.object(rewrite_query, "ChatGoogleGenerativeAI") as rewrite, patch.object(
                    qa_chain, "ChatGoogleGenerativeAI"
                ) as qa, patch.object(summary_chain, "ChatGoogleGenerativeAI") as summary, patch(
                    "pipeline.rerank", side_effect=lambda query, docs, top_k: docs[:top_k]
                ):
                    self.assertFalse(ResearchPipeline().load_existing_index())
                    rewrite.return_value.invoke.return_value = block_message(
                        '["Rowan precipitation", "Rowan rainfall"]'
                    )
                    qa.return_value.invoke.side_effect = [
                        block_message("17 mm [Source 1]"),
                        block_message("The provided context does not contain that information."),
                    ]
                    summary.return_value.invoke.return_value = block_message("Rainfall and ocean studies.")
                    pipeline = ResearchPipeline()
                    self.assertEqual(pipeline.ingest(str(documents)), 2)
                    with patch.object(
                        pipeline._hybrid, "retrieve", wraps=pipeline._hybrid.retrieve
                    ) as retrieve:
                        result = pipeline.query("How much rain did Rowan record?")
                        self.assertEqual(retrieve.call_count, 3)
                    self.assertEqual(result["answer"], "17 mm [Source 1]")
                    self.assertIn("rowan.txt", result["citations"])
                    prompt = qa.return_value.invoke.call_args.args[0][-1].content
                    self.assertIn("Station Rowan logged 17 mm of rainfall.", prompt)
                    self.assertIn("not contain", pipeline.query("What was the temperature?")["answer"])
                    self.assertEqual(pipeline.summarise(), "Rainfall and ocean studies.")
                    reloaded = ResearchPipeline()
                    self.assertTrue(reloaded.load_existing_index())
                    self.assertEqual(reloaded.chunk_count, 2)
                    self.assertEqual((legacy / "index.faiss").read_bytes(), b"legacy vectors")
                    self.assertEqual((legacy / "index.pkl").read_bytes(), b"legacy metadata")
                    self.assertTrue((Path(new_path) / "index.faiss").is_file())


class StreamlitStartupTests(unittest.TestCase):
    def test_app_launches_without_key(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
            app.run(timeout=30)
            self.assertFalse(app.exception)
            self.assertTrue(any("Google API Key" == widget.label for widget in app.text_input))


if __name__ == "__main__":
    unittest.main()
