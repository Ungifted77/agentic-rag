from typing import List
from langchain_core.tools import tool
from db.parent_store_manager import ParentStoreManager

class ToolFactory:
    
    def __init__(self, collection):
        self.collection = collection
        self.parent_store_manager = ParentStoreManager()
    
    def _search_child_chunks(self, query: str, limit: int) -> str:
        """Search for the top K most relevant child chunks.
        
        Args:
            query: Search query string
            limit: Maximum number of results to return
        """
        try:
            results = self.collection.similarity_search(query, k=limit, score_threshold=0.7)
            if not results:
                return "NO_RELEVANT_CHUNKS"

            valid_results = []
            missing_parent_ids = []
            for doc in results:
                parent_id = doc.metadata.get("parent_id", "")
                if not parent_id or not self.parent_store_manager.exists(parent_id):
                    missing_parent_ids.append(parent_id or "<missing_parent_id>")
                    continue
                valid_results.append(doc)

            if not valid_results and missing_parent_ids:
                sample = ", ".join(sorted(set(missing_parent_ids))[:3])
                return (
                    "INDEX_STORE_INCONSISTENCY: "
                    f"Found {len(missing_parent_ids)} child chunks referencing missing parent docs. "
                    f"Example parent IDs: {sample}"
                )

            if not valid_results:
                return "NO_RELEVANT_CHUNKS"

            body = "\n\n".join([
                f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
                f"File Name: {doc.metadata.get('source', '')}\n"
                f"Content: {doc.page_content.strip()}"
                for doc in valid_results
            ])
            if missing_parent_ids:
                body += (
                    "\n\n[Warning] INDEX_STORE_INCONSISTENCY: "
                    f"Skipped {len(missing_parent_ids)} stale child chunks with missing parent docs."
                )
            return body

        except Exception as e:
            return f"RETRIEVAL_ERROR: {str(e)}"
    
    def _retrieve_many_parent_chunks(self, parent_ids: List[str]) -> str:
        """Retrieve full parent chunks by their IDs.
    
        Args:
            parent_ids: List of parent chunk IDs to retrieve
        """
        try:
            ids = [parent_ids] if isinstance(parent_ids, str) else list(parent_ids)
            raw_parents = self.parent_store_manager.load_content_many(ids)
            if not raw_parents:
                return "NO_PARENT_DOCUMENTS"

            return "\n\n".join([
                f"Parent ID: {doc.get('parent_id', 'n/a')}\n"
                f"File Name: {doc.get('metadata', {}).get('source', 'unknown')}\n"
                f"Content: {doc.get('content', '').strip()}"
                for doc in raw_parents
            ])            

        except Exception as e:
            return f"PARENT_RETRIEVAL_ERROR: {str(e)}"
    
    def _retrieve_parent_chunks(self, parent_id: str) -> str:
        """Retrieve full parent chunks by their IDs.
    
        Args:
            parent_id: Parent chunk ID to retrieve
        """
        try:
            if not self.parent_store_manager.exists(parent_id):
                return (
                    "INDEX_STORE_INCONSISTENCY: "
                    f"Parent chunk file missing for parent_id={parent_id}"
                )
            parent = self.parent_store_manager.load_content(parent_id)
            if not parent:
                return "NO_PARENT_DOCUMENT"

            return (
                f"Parent ID: {parent.get('parent_id', 'n/a')}\n"
                f"File Name: {parent.get('metadata', {}).get('source', 'unknown')}\n"
                f"Content: {parent.get('content', '').strip()}"
            )          

        except FileNotFoundError:
            return (
                "INDEX_STORE_INCONSISTENCY: "
                f"Parent chunk file missing for parent_id={parent_id}"
            )
        except Exception as e:
            return f"PARENT_RETRIEVAL_ERROR: {str(e)}"
    
    def create_tools(self) -> List:
        """Create and return the list of tools."""
        search_tool = tool("search_child_chunks")(self._search_child_chunks)
        retrieve_tool = tool("retrieve_parent_chunks")(self._retrieve_parent_chunks)
        
        return [search_tool, retrieve_tool]
