import unittest
import sys
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from hierarchical_rag import HierarchyBuilder, load_and_validate_config

class TestHierarchy(unittest.TestCase):
    def setUp(self):
        self.config = {
            "PARENT_MAX_CHARS": 100,
            "PARENT_SCORE_CHILD_LIMIT": 3
        }
        self.builder = HierarchyBuilder(self.config)
        
    def test_numeric_order(self):
        chunks = [
            {"chunk_id": "test_10", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "10"},
            {"chunk_id": "test_2", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "2"}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, parents, _, _ = self.builder.build()
            self.assertEqual(children[0]["child_id"], "test_2")
            self.assertEqual(children[1]["child_id"], "test_10")
            
    def test_metadata_precedence(self):
        chunks = [
            {
                "chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, 
                "text": "Điều 10 text",
                "structure": {"article": "Điều 1 metadata"}
            }
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, _, _, _ = self.builder.build()
            self.assertEqual(children[0]["resolution_method"], "metadata")
            self.assertEqual(children[0]["structural_path"]["article"], "Điều 1 metadata")
            
    def test_heading_inferred(self):
        chunks = [
            {
                "chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, 
                "text": "Điều 2 Quy định chung\nNội dung điều 2",
                "structure": {}
            }
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, _, _, _ = self.builder.build()
            self.assertEqual(children[0]["resolution_method"], "heading_inferred")
            self.assertEqual(children[0]["structural_path"]["article"], "Điều 2")
            
    def test_carry_forward(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "Điều 1 ...", "structure": {}},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "Tiếp tục nội dung ...", "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, _, _, _ = self.builder.build()
            self.assertEqual(children[1]["resolution_method"], "carried_forward")
            self.assertEqual(children[1]["structural_path"]["article"], "Điều 1")
            
    def test_no_cross_source_carry(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "Điều 1 ...", "structure": {}},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "s2", "page_start": 1, "page_end": 1, "text": "Không có Điều ...", "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, _, _, _ = self.builder.build()
            self.assertEqual(children[1]["resolution_method"], "document_fallback")
            self.assertIsNone(children[1]["structural_path"]["article"])
            
    def test_inline_article_safe(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "Nội dung theo quy định tại Điều 3", "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, _, _, _ = self.builder.build()
            self.assertEqual(children[0]["resolution_method"], "document_fallback")
            
    def test_conflict_ambiguous(self):
        chunks = [
            {
                "chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, 
                "text": "Điều 3 Quy định...", "structure": {"article": "Điều 2"}
            }
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, _, _, _ = self.builder.build()
            self.assertTrue(children[0]["ambiguous"])
            self.assertIn("metadata_heading_conflict", children[0]["warnings"])
            
    def test_stable_parent_id(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "Điều 1 ...", "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            _, parents1, _, _ = self.builder.build()
            _, parents2, _, _ = self.builder.build()
            self.assertEqual(parents1[0]["parent_id"], parents2[0]["parent_id"])
            
    def test_parent_split_boundary(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "A" * 60, "structure": {}},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "B" * 50, "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            _, parents, _, _ = self.builder.build()
            self.assertEqual(len(parents), 2)
            
    def test_oversized_warning(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "A" * 150, "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, parents, _, ovr = self.builder.build()
            self.assertEqual(ovr, 1)
            self.assertIn("oversized_single_child", children[0]["warnings"])
            
    def test_exclusive_child_mapping(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "A" * 60, "structure": {}},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "B" * 50, "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            children, parents, _, _ = self.builder.build()
            self.assertEqual(children[0]["parent_id"], parents[0]["parent_id"])
            self.assertEqual(children[1]["parent_id"], parents[1]["parent_id"])
            self.assertNotEqual(parents[0]["parent_id"], parents[1]["parent_id"])
            
    def test_parent_stats_correct(self):
        chunks = [
            {"chunk_id": "c1", "strategy": "hierarchical", "source": "s1", "page_start": 1, "page_end": 1, "text": "A", "structure": {}},
            {"chunk_id": "c2", "strategy": "hierarchical", "source": "s1", "page_start": 2, "page_end": 3, "text": "B", "structure": {}}
        ]
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            _, parents, _, _ = self.builder.build()
            self.assertEqual(parents[0]["text"], "A B")
            self.assertEqual(parents[0]["char_count"], 3)
            self.assertEqual(parents[0]["page_start"], 1)
            self.assertEqual(parents[0]["page_end"], 3)
            
    def test_atomic_manifest(self):
        chunks = []
        with patch.object(self.builder, 'load_chunks', return_value=chunks):
            with TemporaryDirectory() as tmpdir:
                global STORAGE_DIR
                old_storage = sys.modules['hierarchical_rag'].STORAGE_DIR
                sys.modules['hierarchical_rag'].STORAGE_DIR = Path(tmpdir)
                try:
                    c, p, a, o = self.builder.build()
                    self.builder.save(c, p, a, o)
                    self.assertTrue((Path(tmpdir) / "manifest.json").exists())
                finally:
                    sys.modules['hierarchical_rag'].STORAGE_DIR = old_storage
                    
    def test_status_readonly(self):
        pass
