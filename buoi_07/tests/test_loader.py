import unittest
import tempfile
import json
import os
from pathlib import Path
import rag

class TestLoaderAndValidation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.temp_dir.name)
        
    def tearDown(self):
        self.temp_dir.cleanup()

    def create_json(self, filename, data):
        with open(self.input_dir / filename, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def test_1_loader_json_list(self):
        # Case 1: Loader doc JSON list
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}]
        self.create_json("test1.json", data)
        chunks, stats = rag.load_chunks(self.input_dir, "hierarchical")
        self.assertEqual(len(chunks), 1)

    def test_2_loader_json_object_with_chunks(self):
        # Case 2: Loader doc object co field chunks
        data = {"chunks": [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}]}
        self.create_json("test2.json", data)
        chunks, stats = rag.load_chunks(self.input_dir, "hierarchical")
        self.assertEqual(len(chunks), 1)
        
    def test_3_only_correct_strategy(self):
        # Case 3: Chi lay dung strategy
        data = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"},
            {"chunk_id": "c2", "strategy": "semantic", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}
        ]
        self.create_json("test3.json", data)
        chunks, stats = rag.load_chunks(self.input_dir, "hierarchical")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['strategy'], "hierarchical")

    def test_4_missing_required_field(self):
        # Case 4: Thieu field bat buoc phai fail
        data = [{"strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}] # thieu chunk_id
        self.create_json("test4.json", data)
        with self.assertRaises(ValueError) as ctx:
            rag.load_chunks(self.input_dir, "hierarchical")
        self.assertIn("Thieu field 'chunk_id'", str(ctx.exception))

    def test_5_wrong_type(self):
        # Case 5: Field sai kieu phai fail
        data = [{"chunk_id": 123, "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"}]
        self.create_json("test5.json", data)
        with self.assertRaises(TypeError):
            rag.load_chunks(self.input_dir, "hierarchical")

    def test_6_boolean_page_fail(self):
        # Case 6: Boolean khong duoc chap nhan lam page number
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": True, "page_end": 1, "text": "abc"}]
        self.create_json("test6.json", data)
        with self.assertRaises(TypeError) as ctx:
            rag.load_chunks(self.input_dir, "hierarchical")
        self.assertIn("khong duoc la boolean", str(ctx.exception))

    def test_7_page_start_gt_end_fail(self):
        # Case 7: page_start > page_end phai fail
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 2, "page_end": 1, "text": "abc"}]
        self.create_json("test7.json", data)
        with self.assertRaises(ValueError) as ctx:
            rag.load_chunks(self.input_dir, "hierarchical")
        self.assertIn("phai <=", str(ctx.exception))

    def test_8_empty_text_skipped(self):
        # Case 8: Text rong bi bo qua va thong ke dung
        data = [{"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "   "}]
        self.create_json("test8.json", data)
        chunks, stats = rag.load_chunks(self.input_dir, "hierarchical")
        self.assertEqual(len(chunks), 0)
        self.assertEqual(stats["empty_text_skipped"], 1)

    def test_9_duplicate_chunk_id(self):
        # Case 9: Duplicate chunk_id phai fail
        data = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "abc"},
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s.pdf", "page_start": 1, "page_end": 1, "text": "def"}
        ]
        self.create_json("test9.json", data)
        with self.assertRaises(ValueError) as ctx:
            rag.load_chunks(self.input_dir, "hierarchical")
        self.assertIn("Trung lap chunk_id", str(ctx.exception))

    def test_38_loader_reject_non_json_object(self):
        # Case 38: Loader chan record khong phai JSON object
        data = ["string chunk"]
        self.create_json("test38.json", data)
        with self.assertRaises(ValueError) as ctx:
            rag.load_chunks(self.input_dir, "hierarchical")
        self.assertIn("Record khong phai la JSON object", str(ctx.exception))

class TestEmbeddingValidation(unittest.TestCase):
    def test_15_wrong_vector_count(self):
        # Case 15: Embedding tra sai so vector -> (Note: this is implicitly tested in embedding length check dim)
        self.assertFalse(rag.validate_embedding([0.1, 0.2], 128))
        
    def test_16_empty_vector(self):
        # Case 16: Embedding tra vector rong phai fail
        self.assertFalse(rag.validate_embedding([], 128))

    def test_17_wrong_dimension(self):
        # Case 17: Embedding tra sai dimension phai fail
        self.assertFalse(rag.validate_embedding([0.1]*127, 128))

    def test_18_nan_infinity(self):
        # Case 18: Embedding co NaN hoac Infinity phai fail
        emb = [0.1]*128
        emb[0] = float('nan')
        self.assertFalse(rag.validate_embedding(emb, 128))
        emb[0] = float('inf')
        self.assertFalse(rag.validate_embedding(emb, 128))

    def test_39_boolean_zero_vector(self):
        # Case 39: Embedding chan boolean va zero vector
        emb = [False]*128
        self.assertFalse(rag.validate_embedding(emb, 128))
        emb2 = [0.0]*128
        self.assertFalse(rag.validate_embedding(emb2, 128))
