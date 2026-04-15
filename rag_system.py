"""
RAG (Retrieval-Augmented Generation) Module
Processes user manuals and matches with Vision Agent UI elements
"""

import os
import sys
import json
from typing import List, Dict, Any

# Ensure .venv packages are findable when running as a frozen EXE.
# This is needed because TestAny.py's sys.path manipulation may run after this module is imported.
if getattr(sys, 'frozen', False):
    _exe_dir = os.path.dirname(sys.executable)
    for _venv_candidate in [
        os.path.join(_exe_dir, '.venv', 'Lib', 'site-packages'),
        os.path.join(_exe_dir, 'venv310', 'Lib', 'site-packages'),
    ]:
        if os.path.exists(_venv_candidate):
            # Add after position 0 (_internal) but before anything else
            _norm = os.path.normcase(_venv_candidate)
            if not any(os.path.normcase(p) == _norm for p in sys.path):
                sys.path.insert(1, _venv_candidate)
            break

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
try:
    from langchain_core.embeddings import Embeddings as _LCEmbeddings
except Exception:
    _LCEmbeddings = object


class FrozenHuggingFaceEmbeddings(_LCEmbeddings):
    """
    Custom embeddings using bundled transformers + torch.
    Replaces sentence_transformers (which cannot load in a frozen EXE that
    has PIL/transformers as native frozen modules).
    Implements LangChain's Embeddings interface via mean-pooling.
    """
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu"):
        # Both transformers and torch are bundled in _internal - safe to import here.
        from transformers import AutoTokenizer, AutoModel
        import torch
        self._torch = torch
        print(f"[RAG] Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"[RAG] Loading model: {model_name}")
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def _mean_pool(self, model_output, attention_mask):
        token_emb = model_output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
        return self._torch.sum(token_emb * mask, 1) / self._torch.clamp(mask.sum(1), min=1e-9)

    def _embed(self, text: str) -> List[float]:
        inputs = self.tokenizer(
            text, return_tensors="pt",
            padding=True, truncation=True, max_length=512
        )
        with self._torch.no_grad():
            outputs = self.model(**inputs)
        embedding = self._mean_pool(outputs, inputs["attention_mask"])
        return embedding[0].numpy().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def __call__(self, texts):
        """LangChain FAISS calls embedding_function(texts) directly as a fallback."""
        if isinstance(texts, str):
            return self._embed(texts)
        return self.embed_documents(list(texts))


class DocumentProcessor:
    """Process and load user manual documents"""
    
    def __init__(self):
        self.documents = []
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def load_document(self, file_path: str) -> List[Dict]:
        """
        Load document based on file type
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of document chunks
        """
        file_ext = os.path.splitext(file_path)[1].lower()
        
        try:
            if file_ext == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_ext == '.txt':
                loader = TextLoader(file_path)
            elif file_ext in ['.docx', '.doc']:
                loader = Docx2txtLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")
            
            documents = loader.load()
            
            # Split into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            self.documents.extend(chunks)
            
            return chunks
            
        except Exception as e:
            raise Exception(f"Error loading document: {str(e)}")
    
    def get_text_content(self) -> str:
        """Get all document text as a single string"""
        return "\n\n".join([doc.page_content for doc in self.documents])


class RAGSystem:
    """RAG system for matching UI elements with user manual context"""
    
    def __init__(self, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize RAG system
        
        Args:
            embedding_model: Model to use for embeddings
        """
        # DEBUG: write a file so we can confirm which code version is running
        try:
            _dbg = os.path.join(os.path.dirname(sys.executable), "rag_debug.txt")
            with open(_dbg, "w") as _f:
                _f.write(f"RAGSystem init running - version: FrozenEmbeddings\n")
                _f.write(f"__file__: {__file__}\n")
                _f.write(f"sys.path[0]: {sys.path[0]}\n")
        except Exception:
            pass

        self.embeddings = FrozenHuggingFaceEmbeddings(model_name=embedding_model)
        self.vector_store = None
        self.document_processor = DocumentProcessor()
        self.manual_loaded = False
        self.manual_path = None
        
    def load_user_manual(self, file_path: str):
        """
        Load and process user manual
        
        Args:
            file_path: Path to user manual file
        """
        print(f"[RAG] Loading user manual: {os.path.basename(file_path)}")
        
        # Load and chunk document
        chunks = self.document_processor.load_document(file_path)
        
        print(f"[RAG] Document split into {len(chunks)} chunks")
        
        # Create vector store
        print("[RAG] Creating vector embeddings...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        self.manual_loaded = True
        self.manual_path = file_path
        
        print("[RAG] ✅ User manual loaded and indexed!")
        
    def find_relevant_context(self, query: str, k: int = 3) -> List[Dict]:
        """
        Find relevant context from user manual
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant document chunks
        """
        if not self.manual_loaded:
            return []
        
        # Search vector store
        results = self.vector_store.similarity_search_with_score(query, k=k)
        
        context_items = []
        for doc, score in results:
            context_items.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "relevance_score": float(1 - score)  # Convert distance to similarity
            })
        
        return context_items
    
    def enrich_ui_element(self, ui_element: Dict) -> Dict:
        """
        Enrich a UI element with context from user manual
        
        Args:
            ui_element: UI element from Vision Agent
            
        Returns:
            Enriched UI element with manual context
        """
        if not self.manual_loaded:
            return ui_element
        
        # Create search query from UI element
        element_text = ui_element.get("text", "")
        element_type = ui_element.get("type", "")
        action_hint = ui_element.get("action_hint", "")
        
        # Build query
        query_parts = []
        if element_text:
            query_parts.append(element_text)
        if element_type:
            query_parts.append(f"{element_type} button")
        if action_hint:
            query_parts.append(f"how to {action_hint}")
        
        query = " ".join(query_parts)
        
        if not query.strip():
            return ui_element
        
        # Find relevant context
        context = self.find_relevant_context(query, k=2)
        
        # Add context to element
        enriched = ui_element.copy()
        enriched["manual_context"] = context
        enriched["has_manual_reference"] = len(context) > 0
        
        return enriched
    
    def enrich_perception_data(self, perception_data: Dict) -> Dict:
        """
        Enrich all UI elements in perception data with manual context
        
        Args:
            perception_data: Output from Vision Agent
            
        Returns:
            Enriched perception data
        """
        if not self.manual_loaded:
            print("[RAG] ⚠️ No user manual loaded. Returning original data.")
            return perception_data
        
        print("[RAG] 🔍 Enriching UI elements with manual context...")
        
        enriched_data = perception_data.copy()
        
        # Enrich interaction candidates
        if "interaction_candidates" in enriched_data:
            enriched_candidates = []
            
            for candidate in enriched_data["interaction_candidates"]:
                enriched = self.enrich_ui_element(candidate)
                enriched_candidates.append(enriched)
            
            enriched_data["interaction_candidates"] = enriched_candidates
        
        # Enrich available actions
        if "available_actions" in enriched_data:
            enriched_actions = []
            
            for action in enriched_data["available_actions"]:
                # Build query from action
                target = action.get("target", {})
                text = target.get("text", "")
                action_type = action.get("action_type", "")
                
                query = f"{text} {action_type}" if text else action_type
                
                if query.strip():
                    context = self.find_relevant_context(query, k=2)
                    action_enriched = action.copy()
                    action_enriched["manual_context"] = context
                    action_enriched["has_manual_reference"] = len(context) > 0
                    enriched_actions.append(action_enriched)
                else:
                    enriched_actions.append(action)
            
            enriched_data["available_actions"] = enriched_actions
        
        # Add manual metadata
        enriched_data["manual_info"] = {
            "loaded": self.manual_loaded,
            "path": self.manual_path,
            "total_chunks": len(self.document_processor.documents) if self.manual_loaded else 0
        }
        
        print(f"[RAG] ✅ Enriched {len(enriched_data.get('interaction_candidates', []))} elements")
        
        return enriched_data
    
    def generate_element_description(self, ui_element: Dict) -> str:
        """
        Generate a description of UI element using manual context
        
        Args:
            ui_element: Enriched UI element
            
        Returns:
            Description string
        """
        text = ui_element.get("text", "(no text)")
        action = ui_element.get("action_hint", "interact")
        
        description = f"UI Element: {text}\n"
        description += f"Action: {action}\n"
        
        if "manual_context" in ui_element and ui_element["manual_context"]:
            description += "\nContext from User Manual:\n"
            for idx, ctx in enumerate(ui_element["manual_context"], 1):
                description += f"\n{idx}. {ctx['content'][:200]}...\n"
                description += f"   (Relevance: {ctx['relevance_score']:.2f})\n"
        else:
            description += "\nNo manual context found.\n"
        
        return description


class PlannerContext:
    """Build context for Planner Agent"""
    
    @staticmethod
    def build_planner_input(enriched_data: Dict) -> Dict:
        """
        Build structured input for Planner Agent
        
        Args:
            enriched_data: Enriched perception data from RAG
            
        Returns:
            Structured data for Planner Agent
        """
        planner_input = {
            "timestamp": enriched_data.get("timestamp"),
            "application": enriched_data.get("agent", "VisionAgent"),
            
            # UI Elements with manual context
            "ui_elements": [],
            
            # Summary
            "summary": enriched_data.get("summary", {}),
            
            # Manual info
            "manual_available": enriched_data.get("manual_info", {}).get("loaded", False),
            "manual_path": enriched_data.get("manual_info", {}).get("path", None),
            
            # Test generation guidance
            "test_guidance": []
        }
        
        # Process interaction candidates
        for candidate in enriched_data.get("interaction_candidates", []):
            element_info = {
                "element_id": candidate.get("element_id"),
                "text": candidate.get("text"),
                "type": candidate.get("type"),
                "action": candidate.get("action_hint"),
                "location": candidate.get("center"),
                "bbox": candidate.get("bbox"),
                "confidence": candidate.get("confidence"),
                
                # Manual context
                "manual_context": None,
                "test_hints": []
            }
            
            # Add manual context if available
            if candidate.get("has_manual_reference"):
                manual_contexts = candidate.get("manual_context", [])
                if manual_contexts:
                    element_info["manual_context"] = [
                        ctx["content"] for ctx in manual_contexts
                    ]
                    
                    # Extract test hints from context
                    for ctx in manual_contexts:
                        content = ctx["content"].lower()
                        if "click" in content or "press" in content:
                            element_info["test_hints"].append("clickable")
                        if "enter" in content or "type" in content or "input" in content:
                            element_info["test_hints"].append("requires_input")
                        if "menu" in content:
                            element_info["test_hints"].append("menu_item")
            
            planner_input["ui_elements"].append(element_info)
        
        # Generate test guidance
        if planner_input["manual_available"]:
            planner_input["test_guidance"].append(
                "User manual is available. Use manual context to generate comprehensive tests."
            )
            planner_input["test_guidance"].append(
                "Verify UI element behavior matches manual descriptions."
            )
        else:
            planner_input["test_guidance"].append(
                "No user manual available. Generate exploratory tests based on UI element types."
            )
        
        return planner_input
