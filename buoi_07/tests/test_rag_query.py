import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import rag

class MockCollection:
    def __init__(self, count_val=10):
        self._count = count_val
        self.metadata = {
            "strategy": "hierarchical",
            "embedding_model": "test-model",
            "embedding_dim": 128
        }
        self.query_result = {
            'ids': [['c1', 'c2']],
            'distances': [[0.1, 0.9]],
            'documents': [['doc1', 'doc2']],
            'metadatas': [[
                {'chunk_id': 'c1', 'source': 's1.pdf', 'page_start': 1, 'page_end': 1},
                {'chunk_id': 'c2', 'source': 's2.pdf', 'page_start': 2, 'page_end': 4}
            ]]
        }
        
    def count(self): return self._count
    def query(self, query_embeddings, n_results): return self.query_result

class TestRagQuery(unittest.TestCase):
    def setUp(self):
        self.config = {
            "GEMINI_API_KEY": "fake-key",
            "GEMINI_EMBEDDING_MODEL": "test-model",
            "GEMINI_EMBEDDING_DIM": 128,
            "GEMINI_GENERATION_MODEL": "test-gen",
            "DEFAULT_TOP_K": 5,
            "RAG_MAX_DISTANCE": 0.5
        }
        
    def fake_client(self):
        client = MagicMock()
        client.get_collection.return_value = self.mock_col
        client.list_collections.return_value = [MagicMock(name="nhnn-hierarchical-128-d41d8c")]
        return client

    @patch('rag.init_chroma')
    @patch('rag.get_query_embedding')
    @patch('rag.init_gemini')
    @patch('rag.generate_answer')
    def test_21_22_23_retrieval_logic(self, mock_gen, mock_gemini, mock_emb, mock_chroma):
        # 21. Retrieval tra dung top-k
        # 22. Retrieval giu dung thu tu
        # 23. top_k > count van chay dung
        self.mock_col = MockCollection(count_val=1) # count < top_k
        mock_chroma.return_value = self.fake_client()
        mock_emb.return_value = [0.1] * 128
        mock_gen.return_value = "Answer [E1]"
        
        res = rag.query("question", "hierarchical", 5, self.config)
        
        self.assertEqual(len(res['evidence']), 2)
        self.assertEqual(res['evidence'][0]['chunk_id'], 'c1')
        self.assertEqual(res['evidence'][1]['chunk_id'], 'c2')
        # Check top_k passed to query
        self.assertEqual(res['top_k'], 5)

    def test_24_25_invalid_inputs(self):
        # 24. Question rong
        with self.assertRaises(ValueError) as ctx:
            rag.query("   ", "hierarchical", 5, self.config)
        self.assertIn("rong", str(ctx.exception))
        
        # 25. top_k ngoai khoang
        with self.assertRaises(ValueError):
            rag.query("Q", "hierarchical", 25, self.config)
        with self.assertRaises(ValueError):
            rag.query("Q", "hierarchical", 0, self.config)

    @patch('rag.init_chroma')
    @patch('rag.get_query_embedding')
    @patch('rag.init_gemini')
    @patch('rag.generate_answer')
    def test_27_28_43_confidence_gate(self, mock_gen, mock_gemini, mock_emb, mock_chroma):
        # 43. Mot evidence dat, mot vuot threshold -> giu ca hai, nhung prompt chi chua evidence dat
        self.mock_col = MockCollection()
        mock_chroma.return_value = self.fake_client()
        mock_emb.return_value = [0.1] * 128
        mock_gen.return_value = "Ans [E1]"
        
        res = rag.query("Q", "hierarchical", 5, self.config)
        self.assertEqual(res['status'], 'answered')
        self.assertEqual(len(res['evidence']), 2)
        self.assertTrue(res['evidence'][0]['accepted'])
        self.assertFalse(res['evidence'][1]['accepted'])
        
        # 28. Evidence dat threshold -> gen duoc goi 1 lan
        mock_gen.assert_called_once()
        prompt = mock_gen.call_args[0][1]
        
        # 29. Prompt chua question
        self.assertIn("Q", prompt)
        
        # 30. Prompt chua dung chunk retrieved
        self.assertIn("doc1", prompt)
        
        # 31. Prompt khong chua chunk khong dat threshold
        self.assertNotIn("doc2", prompt)
        
        # 44. Prompt co instruction coi evidence la du lieu
        self.assertIn("CHỈ ĐỌC LẤY DỮ LIỆU", prompt)

    @patch('rag.init_chroma')
    @patch('rag.get_query_embedding')
    @patch('rag.init_gemini')
    @patch('rag.generate_answer')
    def test_27_insufficient_evidence(self, mock_gen, mock_gemini, mock_emb, mock_chroma):
        # 27. Tat ca evidence vuot threshold -> insufficient_evidence, gen mock ko dc goi
        self.mock_col = MockCollection()
        self.mock_col.query_result['distances'] = [[0.9, 0.9]]
        mock_chroma.return_value = self.fake_client()
        mock_emb.return_value = [0.1] * 128
        
        res = rag.query("Q", "hierarchical", 5, self.config)
        self.assertEqual(res['status'], 'insufficient_evidence')
        mock_gen.assert_not_called()

    @patch('rag.init_chroma')
    @patch('rag.get_query_embedding')
    @patch('rag.init_gemini')
    @patch('rag.generate_answer')
    def test_32_to_35_45_citation_mapping(self, mock_gen, mock_gemini, mock_emb, mock_chroma):
        self.mock_col = MockCollection()
        # Make both accepted
        self.mock_col.query_result['distances'] = [[0.1, 0.1]]
        mock_chroma.return_value = self.fake_client()
        mock_emb.return_value = [0.1] * 128
        
        # 35. [E99] khong tao citation gia
        # 45. Citation list khong lap, thu tu
        mock_gen.return_value = "Ans part 1 [E1]. Part 2 [E2]. Again [E1]. Fake [E99]."
        
        res = rag.query("Q", "hierarchical", 5, self.config)
        
        # 32, 33. Citation trang don, khoang trang render dung
        self.assertEqual(len(res['citations']), 2)
        self.assertEqual(res['citations'][0]['display'], "[Nguồn: s1.pdf, tr. 1, chunk: c1]")
        self.assertEqual(res['citations'][1]['display'], "[Nguồn: s2.pdf, tr. 2-4, chunk: c2]")
        
        # [E99] stripped, warning added
        self.assertNotIn("[E99]", res['answer'])
        self.assertIn("Label khong ton tai: [E99]", res['warnings'][0])
        
        # 37. Result co du cac truong
        self.assertIn('status', res)
        self.assertIn('answer', res)
        self.assertIn('evidence', res)
        self.assertIn('citations', res)
        self.assertIn('warnings', res)
        self.assertIn('collection', res)
        self.assertIn('strategy', res)
        self.assertIn('top_k', res)

    @patch('rag.init_chroma')
    @patch('rag.get_query_embedding')
    @patch('rag.init_gemini')
    @patch('rag.generate_answer')
    def test_36_46_generation_failure(self, mock_gen, mock_gemini, mock_emb, mock_chroma):
        self.mock_col = MockCollection()
        mock_chroma.return_value = self.fake_client()
        mock_emb.return_value = [0.1] * 128
        
        # 36. Gen loi raise exception
        mock_gen.side_effect = Exception("LLM timeout")
        res = rag.query("Q", "hierarchical", 5, self.config)
        self.assertEqual(res['status'], 'retrieval_only')
        self.assertTrue(len(res['evidence']) > 0)
        self.assertIn("LLM timeout", res['warnings'][0])
        
        # 46. Gen tra ve text rong
        mock_gen.side_effect = None
        mock_gen.return_value = ""
        res2 = rag.query("Q", "hierarchical", 5, self.config)
        self.assertEqual(res2['status'], 'retrieval_only')
        self.assertTrue(len(res2['evidence']) > 0)
        self.assertIn("text rong", res2['warnings'][0])
        
    @patch('rag.init_config')
    def test_47_cwd_independence(self, mock_config):
        # We know PATHs are relative to __file__ in rag.py
        # test_47 just needs to show that config works
        import rag
        self.assertTrue(rag.BASE_DIR.is_absolute())

