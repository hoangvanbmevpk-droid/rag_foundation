import unittest
import tempfile
import json
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import chromadb
import shutil
import rag

class TestRagIndex(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.temp_dir.name) / "input"
        self.input_dir.mkdir()
        self.db_dir = Path(self.temp_dir.name) / "db"
        self.db_dir.mkdir()
        
        self.config = {
            "GEMINI_API_KEY": "fake-key",
            "GEMINI_EMBEDDING_MODEL": "test-model",
            "GEMINI_EMBEDDING_DIM": 128,
            "GEMINI_GENERATION_MODEL": "test-gen",
            "DEFAULT_TOP_K": 5,
            "RAG_MAX_DISTANCE": 0.5
        }
        
    def tearDown(self):
        chromadb.api.client.SharedSystemClient.clear_system_cache()
        shutil.rmtree(self.temp_dir.name, ignore_errors=True)

    def create_json(self, filename, data):
        with open(self.input_dir / filename, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def fake_chroma(self):
        return chromadb.PersistentClient(path=str(self.db_dir))

    @patch('rag.init_chroma')
    @patch('rag.get_embedding')
    @patch('rag.init_gemini')
    def test_10_index_idempotent(self, mock_gemini, mock_get_emb, mock_chroma):
        # Case 10: Index hai lan khong tang record count
        mock_chroma.side_effect = self.fake_chroma
        mock_get_emb.return_value = [0.1] * 128
        
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}]
        self.create_json("test10.json", data)
        
        rag.run_index("hierarchical", str(self.input_dir), False, self.config)
        rag.run_index("hierarchical", str(self.input_dir), False, self.config)
        
        client = self.fake_chroma()
        col_name = rag.get_collection_name("hierarchical", 128, "test-model")
        col = client.get_collection(col_name, embedding_function=None)
        self.assertEqual(col.count(), 1)
        
    @patch('rag.init_chroma')
    @patch('rag.get_embedding')
    @patch('rag.init_gemini')
    def test_11_metadata_citation_saved(self, mock_gemini, mock_get_emb, mock_chroma):
        # Case 11: Metadata citation duoc luu day du
        mock_chroma.side_effect = self.fake_chroma
        mock_get_emb.return_value = [0.1] * 128
        
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 2, "text": "abc"}]
        self.create_json("test11.json", data)
        
        rag.run_index("hierarchical", str(self.input_dir), False, self.config)
        client = self.fake_chroma()
        col_name = rag.get_collection_name("hierarchical", 128, "test-model")
        col = client.get_collection(col_name, embedding_function=None)
        meta = col.get()['metadatas'][0]
        
        self.assertEqual(meta['chunk_id'], "c1")
        self.assertEqual(meta['source'], "s.pdf")
        self.assertEqual(meta['page_start'], 1)
        self.assertEqual(meta['page_end'], 2)

    def test_12_13_collection_identity(self):
        # Case 12: Collection identity thay doi khi strategy thay doi
        # Case 13: Collection identity thay doi khi model/dim thay doi
        n1 = rag.get_collection_name("hierarchical", 128, "test-model")
        n2 = rag.get_collection_name("semantic", 128, "test-model")
        n3 = rag.get_collection_name("hierarchical", 256, "test-model")
        n4 = rag.get_collection_name("hierarchical", 128, "other-model")
        self.assertNotEqual(n1, n2)
        self.assertNotEqual(n1, n3)
        self.assertNotEqual(n1, n4)

    @patch('rag.init_chroma')
    @patch('rag.get_embedding')
    @patch('rag.init_gemini')
    def test_19_41_embedding_error_before_upsert(self, mock_gemini, mock_get_emb, mock_chroma):
        # Case 19: Embedding loi truoc upsert khong them record moi
        # Case 41: --reset gap embedding loi van giu nguyen collection cu
        mock_chroma.side_effect = self.fake_chroma
        mock_get_emb.return_value = [0.1] * 128
        
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}]
        self.create_json("t1.json", data)
        rag.run_index("hierarchical", str(self.input_dir), False, self.config)
        
        # Test 19/41
        data2 = [{"chunk_id": "c2", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "err"}]
        self.create_json("t2.json", data2)
        
        # mock fail emb for c2
        def bad_emb(client, source, text, model, dim):
            if text == "err": return [0.0]*128 # zero vector -> fail validation
            return [0.1]*128
        mock_get_emb.side_effect = bad_emb
        
        with self.assertRaises(ValueError):
            rag.run_index("hierarchical", str(self.input_dir), True, self.config) # with reset
            
        # collection van con 1 record (c1)
        client = self.fake_chroma()
        col_name = rag.get_collection_name("hierarchical", 128, "test-model")
        col = client.get_collection(col_name, embedding_function=None)
        self.assertEqual(col.count(), 1)
        self.assertEqual(col.get()['ids'][0], "c1")

    def test_20_missing_api_key(self):
        # Case 20: Thieu API key phai fail ro va khong upsert vector gia
        cfg = self.config.copy()
        cfg["GEMINI_API_KEY"] = ""
        with self.assertRaises(ValueError) as ctx:
            rag.run_index("hierarchical", str(self.input_dir), False, cfg)
        self.assertIn("Thieu API key", str(ctx.exception))

    @patch('rag.init_chroma')
    def test_40_status_empty_storage(self, mock_chroma):
        # Case 40: status tren storage trong khong tao collection
        mock_chroma.side_effect = self.fake_chroma
        status = rag.get_status("hierarchical", self.config)
        self.assertFalse(status['collection_exists'])
        
        client = self.fake_chroma()
        self.assertEqual(len(client.list_collections()), 0)

    @patch('rag.init_chroma')
    def test_42_mismatch_metadata_blocked(self, mock_chroma):
        # Case 42: mismatch metadata bi chan
        mock_chroma.side_effect = self.fake_chroma
        client = self.fake_chroma()
        col_name = rag.get_collection_name("hierarchical", 128, "test-model")
        client.create_collection(name=col_name, metadata={"strategy": "different"})
        
        with self.assertRaises(ValueError) as ctx:
            rag.check_collection_metadata(client.get_collection(col_name), "hierarchical", "test-model", 128)
        self.assertIn("Mismatch collection metadata", str(ctx.exception))
        
    @patch('rag.init_chroma')
    def test_26_query_empty_collection(self, mock_chroma):
        # Case 26: Collection rong phai fail ro
        mock_chroma.side_effect = self.fake_chroma
        client = self.fake_chroma()
        col_name = rag.get_collection_name("hierarchical", 128, "test-model")
        client.create_collection(
            name=col_name, 
            metadata={
                "strategy": "hierarchical",
                "embedding_model": "test-model",
                "embedding_dim": 128,
            }
        )
        with self.assertRaises(ValueError) as ctx:
            rag.query("question", "hierarchical", 5, self.config)
        self.assertIn("Collection rong", str(ctx.exception))
