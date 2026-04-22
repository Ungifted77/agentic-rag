from pathlib import Path
import shutil
import time
import config
from utils import pdfs_to_markdowns, clear_directory_contents

class DocumentManager:

    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.markdown_dir = Path(config.MARKDOWN_DIR)
        self.markdown_dir.mkdir(parents=True, exist_ok=True)
        
    def add_documents(self, document_paths, progress_callback=None):
        if not document_paths:
            return 0, 0
            
        document_paths = [document_paths] if isinstance(document_paths, str) else document_paths
        document_paths = [p for p in document_paths if p and Path(p).suffix.lower() in [".pdf", ".md"]]
        
        if not document_paths:
            return 0, 0
            
        added = 0
        skipped = 0
            
        for i, doc_path in enumerate(document_paths):
            if progress_callback:
                progress_callback((i + 1) / len(document_paths), f"Processing {Path(doc_path).name}")
                
            doc_name = Path(doc_path).stem
            md_path = self.markdown_dir / f"{doc_name}.md"
            
            if md_path.exists():
                skipped += 1
                continue
                
            try:            
                if Path(doc_path).suffix.lower() == ".md":
                    shutil.copy(doc_path, md_path)
                else:
                    pdfs_to_markdowns(str(doc_path), overwrite=False)            
                parent_chunks, child_chunks = self.rag_system.chunker.create_chunks_single(md_path)
                
                if not child_chunks:
                    skipped += 1
                    continue
                
                collection = self.rag_system.vector_db.get_collection(self.rag_system.collection_name)
                collection.add_documents(child_chunks)
                self.rag_system.parent_store.save_many(parent_chunks)
                
                added += 1
                
            except Exception as e:
                print(f"Error processing {doc_path}: {e}")
                skipped += 1
            
        return added, skipped
    
    def get_markdown_files(self):
        if not self.markdown_dir.exists():
            return []
        return sorted([p.name.replace(".md", ".pdf") for p in self.markdown_dir.glob("*.md")])

    def get_storage_status(self):
        markdown_count = len(list(self.markdown_dir.glob("*.md"))) if self.markdown_dir.exists() else 0
        kb_status = self.rag_system.get_kb_status()
        return {
            "collection_name": kb_status["collection_name"],
            "markdown_files": markdown_count,
            "parent_files": kb_status["parent_files"],
            "vector_points": kb_status["vector_points"],
            "collection_exists": kb_status["collection_exists"]
        }
    
    def clear_all(self):
        self.markdown_dir.mkdir(parents=True, exist_ok=True)
        clear_directory_contents(self.markdown_dir)
        
        self.rag_system.parent_store.clear_store()
        self.rag_system.vector_db.delete_collection(self.rag_system.collection_name)
        self.rag_system.refresh_after_clear()

        status = self._wait_for_consistent_clear()
        if status["vector_points"] != 0:
            # Final fallback: move to a brand-new collection and keep old locked one out of active path.
            self.rag_system.rotate_to_fresh_collection()
            status = self._wait_for_consistent_clear()

        if status["markdown_files"] != 0:
            raise RuntimeError("Clear failed: markdown_docs is not empty")
        if status["parent_files"] != 0:
            raise RuntimeError("Clear failed: parent_store is not empty")
        if status["vector_points"] != 0:
            raise RuntimeError("Clear failed: vector collection still has points")
        return status

    def _wait_for_consistent_clear(self, retries: int = 8, delay_seconds: float = 0.25):
        status = self.get_storage_status()
        for _ in range(retries):
            if (
                status["markdown_files"] == 0
                and status["parent_files"] == 0
                and status["vector_points"] == 0
            ):
                return status
            time.sleep(delay_seconds)
            status = self.get_storage_status()
        return status
