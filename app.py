# app.py – StudyMate Hackathon Edition (Enhanced with Advanced Live Search & Session Management)
import os
import fitz
import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import streamlit as st
import time
import hashlib
from streamlit.components.v1 import html
import json
import pickle
from datetime import datetime, timedelta
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
import asyncio

# -------------------
# CONFIG
# -------------------
load_dotenv()
st.set_page_config(page_title="📚 StudyMate AI", page_icon="🎓", layout="wide")

# API Configuration
API_BASE = os.getenv("LLM_API_BASE", "").strip()
API_KEY = os.getenv("LLM_API_KEY", "").strip()
MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo").strip()
API_TYPE = os.getenv("API_TYPE", "openai").strip().lower()

# Search API Configuration
SEARCH_API_KEY = os.getenv("SEARCH_API_KEY", "").strip()
SEARCH_ENGINE = os.getenv("SEARCH_ENGINE", "serpapi").strip().lower()

# Session storage directory
SESSION_DIR = "sessions"
CACHE_DIR = "search_cache"
if not os.path.exists(SESSION_DIR):
    os.makedirs(SESSION_DIR)
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)

# -------------------
# ENHANCED SESSION MANAGEMENT
# -------------------
def generate_session_id():
    """Generate unique session ID"""
    return str(uuid.uuid4())[:8]

def save_session(session_data):
    """Save session to disk with metadata"""
    try:
        session_id = session_data.get("id", generate_session_id())
        session_data["id"] = session_id
        session_data["last_updated"] = datetime.now().isoformat()
        session_data["version"] = "2.0"  # Version tracking
        
        filename = f"{SESSION_DIR}/session_{session_id}.pkl"
        with open(filename, 'wb') as f:
            pickle.dump(session_data, f)
        
        # Save session metadata separately for quick access
        metadata = {
            "id": session_id,
            "name": session_data.get("name", f"Session {session_id}"),
            "files": session_data.get("files", []),
            "created": session_data.get("created", datetime.now().isoformat()),
            "last_updated": session_data["last_updated"],
            "file_count": len(session_data.get("files", [])),
            "tags": session_data.get("tags", [])
        }
        
        with open(f"{SESSION_DIR}/meta_{session_id}.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return session_id
    except Exception as e:
        st.error(f"Failed to save session: {e}")
        return None

def load_session(session_id):
    """Load session from disk"""
    try:
        filename = f"{SESSION_DIR}/session_{session_id}.pkl"
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        st.error(f"Failed to load session: {e}")
    return None

def list_sessions():
    """List all saved sessions with enhanced metadata"""
    sessions = []
    try:
        for filename in os.listdir(SESSION_DIR):
            if filename.startswith("meta_") and filename.endswith(".json"):
                try:
                    with open(f"{SESSION_DIR}/{filename}", 'r') as f:
                        metadata = json.load(f)
                        sessions.append(metadata)
                except:
                    # Fallback to pickle file
                    session_id = filename.replace("meta_", "").replace(".json", "")
                    session_data = load_session(session_id)
                    if session_data:
                        sessions.append({
                            "id": session_id,
                            "name": session_data.get("name", f"Session {session_id}"),
                            "files": session_data.get("files", []),
                            "created": session_data.get("created", "Unknown"),
                            "last_updated": session_data.get("last_updated", "Unknown"),
                            "file_count": len(session_data.get("files", [])),
                            "tags": session_data.get("tags", [])
                        })
    except Exception as e:
        st.error(f"Failed to list sessions: {e}")
    
    return sorted(sessions, key=lambda x: x.get("last_updated", ""), reverse=True)

def delete_session(session_id):
    """Delete a session and its metadata"""
    try:
        session_file = f"{SESSION_DIR}/session_{session_id}.pkl"
        meta_file = f"{SESSION_DIR}/meta_{session_id}.json"
        
        if os.path.exists(session_file):
            os.remove(session_file)
        if os.path.exists(meta_file):
            os.remove(meta_file)
        return True
    except Exception as e:
        st.error(f"Failed to delete session: {e}")
    return False

def export_session(session_id):
    """Export session data as JSON"""
    try:
        session_data = load_session(session_id)
        if session_data:
            # Remove large objects for export
            export_data = {
                "id": session_data.get("id"),
                "name": session_data.get("name"),
                "files": session_data.get("files", []),
                "created": session_data.get("created"),
                "last_updated": session_data.get("last_updated"),
                "tags": session_data.get("tags", [])
            }
            return json.dumps(export_data, indent=2)
    except Exception as e:
        st.error(f"Failed to export session: {e}")
    return None

# -------------------
# ENHANCED LIVE SEARCH FUNCTIONALITY
# -------------------
class SearchCache:
    """Cache search results to avoid repeated API calls"""
    
    def __init__(self):
        self.cache_file = f"{CACHE_DIR}/search_cache.json"
        self.cache = self._load_cache()
    
    def _load_cache(self):
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
        except:
            pass
        return {}
    
    def _save_cache(self):
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f, indent=2)
        except:
            pass
    
    def get(self, query, engine):
        key = f"{engine}:{hashlib.md5(query.lower().encode()).hexdigest()}"
        cached = self.cache.get(key)
        if cached:
            # Check if cache is less than 24 hours old
            cache_time = datetime.fromisoformat(cached.get("timestamp", ""))
            if datetime.now() - cache_time < timedelta(hours=24):
                return cached.get("results", [])
        return None
    
    def set(self, query, engine, results):
        key = f"{engine}:{hashlib.md5(query.lower().encode()).hexdigest()}"
        self.cache[key] = {
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
        self._save_cache()

# Global search cache
search_cache = SearchCache()

def search_web_parallel(queries, num_results=5):
    """Search multiple queries in parallel"""
    results = {}
    
    def search_single(query):
        return query, search_web(query, num_results)
    
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(search_single, query) for query in queries]
        for future in futures:
            try:
                query, result = future.result(timeout=10)
                results[query] = result
            except Exception as e:
                st.error(f"Search failed for query: {e}")
    
    return results

def search_web(query, num_results=5, use_cache=True):
    """Enhanced web search with caching"""
    if not query.strip():
        return []
    
    # Check cache first
    if use_cache:
        cached_results = search_cache.get(query, SEARCH_ENGINE)
        if cached_results:
            return cached_results[:num_results]
    
    try:
        if SEARCH_ENGINE == "serpapi":
            results = search_serpapi(query, num_results)
        elif SEARCH_ENGINE == "bing":
            results = search_bing(query, num_results)
        elif SEARCH_ENGINE == "google":
            results = search_google_custom(query, num_results)
        elif SEARCH_ENGINE == "duckduckgo":
            results = search_duckduckgo(query, num_results)
        else:
            st.warning("Unsupported search engine. Using DuckDuckGo as fallback.")
            results = search_duckduckgo(query, num_results)
        
        # Cache results
        if use_cache and results:
            search_cache.set(query, SEARCH_ENGINE, results)
        
        return results
        
    except Exception as e:
        st.error(f"Search failed: {e}")
        return []

def search_serpapi(query, num_results=5):
    """Search using SerpApi with enhanced parameters"""
    url = "https://serpapi.com/search.json"
    params = {
        "q": query,
        "api_key": SEARCH_API_KEY,
        "num": num_results,
        "engine": "google",
        "gl": "us",  # Country
        "hl": "en",  # Language
        "safe": "active"  # Safe search
    }
    
    response = requests.get(url, params=params, timeout=15)
    if response.status_code == 200:
        data = response.json()
        results = []
        
        # Process organic results
        for item in data.get("organic_results", []):
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("link", ""),
                "source": "Google via SerpApi",
                "position": item.get("position", 0),
                "date": item.get("date", "")
            })
        
        # Add featured snippet if available
        if "answer_box" in data:
            answer_box = data["answer_box"]
            results.insert(0, {
                "title": f"Featured: {answer_box.get('title', 'Answer Box')}",
                "snippet": answer_box.get("answer", answer_box.get("snippet", "")),
                "url": answer_box.get("link", ""),
                "source": "Google Featured Snippet",
                "position": 0,
                "date": ""
            })
        
        return results
    return []

def search_google_custom(query, num_results=5):
    """Search using Google Custom Search API"""
    if not SEARCH_API_KEY:
        return []
    
    # Assuming GOOGLE_CX is also in environment variables
    cx = os.getenv("GOOGLE_CX", "").strip()
    if not cx:
        return []
    
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": SEARCH_API_KEY,
        "cx": cx,
        "q": query,
        "num": min(num_results, 10)
    }
    
    response = requests.get(url, params=params, timeout=15)
    if response.status_code == 200:
        data = response.json()
        results = []
        for item in data.get("items", []):
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("link", ""),
                "source": "Google Custom Search",
                "position": len(results) + 1,
                "date": item.get("pagemap", {}).get("metatags", [{}])[0].get("date", "")
            })
        return results
    return []

def search_bing(query, num_results=5):
    """Enhanced Bing search"""
    url = "https://api.bing.microsoft.com/v7.0/search"
    headers = {"Ocp-Apim-Subscription-Key": SEARCH_API_KEY}
    params = {
        "q": query,
        "count": num_results,
        "responseFilter": "webpages",
        "safeSearch": "Moderate"
    }
    
    response = requests.get(url, headers=headers, params=params, timeout=15)
    if response.status_code == 200:
        data = response.json()
        results = []
        for item in data.get("webPages", {}).get("value", []):
            results.append({
                "title": item.get("name", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("url", ""),
                "source": "Bing",
                "position": len(results) + 1,
                "date": item.get("dateLastCrawled", "")
            })
        return results
    return []

def search_duckduckgo(query, num_results=5):
    """Enhanced DuckDuckGo search with instant answers"""
    try:
        # DuckDuckGo Instant Answer API
        instant_url = "https://api.duckduckgo.com/"
        instant_params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1"
        }
        
        response = requests.get(instant_url, params=instant_params, timeout=10)
        results = []
        
        if response.status_code == 200:
            data = response.json()
            
            # Get abstract if available
            if data.get("Abstract"):
                results.append({
                    "title": data.get("Heading", "DuckDuckGo Summary"),
                    "snippet": data.get("Abstract", ""),
                    "url": data.get("AbstractURL", ""),
                    "source": "DuckDuckGo Instant Answer",
                    "position": 1,
                    "date": ""
                })
            
            # Get definition if available
            if data.get("Definition"):
                results.append({
                    "title": f"Definition: {data.get('Heading', query)}",
                    "snippet": data.get("Definition", ""),
                    "url": data.get("DefinitionURL", ""),
                    "source": "DuckDuckGo Definition",
                    "position": len(results) + 1,
                    "date": ""
                })
            
            # Get related topics
            for topic in data.get("RelatedTopics", [])[:num_results-len(results)]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append({
                        "title": topic.get("Text", "").split(" - ")[0],
                        "snippet": topic.get("Text", ""),
                        "url": topic.get("FirstURL", ""),
                        "source": "DuckDuckGo",
                        "position": len(results) + 1,
                        "date": ""
                    })
        
        return results[:num_results]
        
    except Exception as e:
        st.error(f"DuckDuckGo search failed: {e}")
    return []

def smart_search_and_ask(question, pdf_store=None, search_modes=["web"], num_web_results=5):
    """Enhanced search with multiple modes and smart query generation"""
    pdf_context = ""
    web_context = ""
    search_results = {}
    
    # Search PDFs if available and requested
    if pdf_store and "pdf" in search_modes:
        pdf_results = safe_retrieve(pdf_store, question)
        if pdf_results:
            pdf_context = "\n\n".join([
                f"PDF Source - {r['meta']['file']} (Page {r['meta']['page']}):\n{r['text']}" 
                for r in pdf_results
            ])
        search_results["pdf"] = pdf_results
    
    # Search web if requested
    if "web" in search_modes:
        # Generate multiple search queries for comprehensive results
        search_queries = generate_search_queries(question)
        
        all_web_results = []
        for query in search_queries[:3]:  # Limit to 3 queries to avoid API limits
            web_results = search_web(query, num_web_results // len(search_queries[:3]) + 1)
            all_web_results.extend(web_results)
        
        # Remove duplicates and limit results
        seen_urls = set()
        unique_results = []
        for result in all_web_results:
            if result["url"] not in seen_urls and len(unique_results) < num_web_results:
                seen_urls.add(result["url"])
                unique_results.append(result)
        
        if unique_results:
            web_context = "\n\n".join([
                f"Web Source - {r['title']} ({r['source']}):\n{r['snippet']}\nURL: {r['url']}" 
                for r in unique_results
            ])
        search_results["web"] = unique_results
    
    # Combine contexts
    combined_context = ""
    if pdf_context:
        combined_context += f"=== PDF DOCUMENTS ===\n{pdf_context}\n\n"
    if web_context:
        combined_context += f"=== WEB SEARCH RESULTS ===\n{web_context}"
    
    if not combined_context:
        return "No relevant information found in the specified sources.", search_results
    
    # Ask LLM with combined context
    answer = ask_llm_with_context(question, combined_context)
    
    return answer, search_results

def generate_search_queries(question):
    """Generate multiple search queries from a single question"""
    # Basic query variations
    queries = [question]
    
    # Add variations
    if "?" in question:
        queries.append(question.replace("?", ""))
    
    # Add "what is" variation for definitions
    if not question.lower().startswith(("what", "how", "why", "when", "where", "who")):
        queries.append(f"what is {question}")
    
    # Add "how to" variation for instructional content
    if not question.lower().startswith("how"):
        queries.append(f"how to {question}")
    
    return queries

def ask_llm_with_context(question, context):
    """Enhanced LLM interaction with better prompts"""
    if not API_KEY and API_TYPE != "ollama":
        return f"⚠ No API Key configured. Here's the available context:\n\n{context[:2000]}..."
    
    # Enhanced system prompt
    system_prompt = """You are StudyMate AI, an advanced research assistant. Your task is to provide comprehensive, accurate answers using the provided context from PDFs and web search results.

Guidelines:
1. Synthesize information from multiple sources when available
2. Cite sources appropriately: [PDF: filename, page] for PDF content, [Web: source] for web content
3. If information conflicts between sources, mention the discrepancy
4. Be comprehensive but concise
5. If the answer requires information not in the context, clearly state what's missing
6. Provide actionable insights when possible
7. Use proper formatting with headers, bullet points, and emphasis where appropriate"""
    
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        "temperature": 0.3,
        "max_tokens": 2000
    }
    
    try:
        endpoint, headers = get_api_config()
        r = requests.post(endpoint, headers=headers, json=payload, timeout=120)
        
        if r.status_code == 200:
            response_data = r.json()
            if "choices" in response_data and len(response_data["choices"]) > 0:
                return response_data["choices"][0]["message"]["content"].strip()
        
        return f"⚠ LLM call failed (Status: {r.status_code}). Here's the available context:\n\n{context[:2000]}..."
        
    except Exception as e:
        return f"⚠ Error calling LLM: {str(e)}. Here's the available context:\n\n{context[:2000]}..."

# -------------------
# EXISTING FUNCTIONS (Updated)
# -------------------
@st.cache_resource(show_spinner=False)
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data(show_spinner=False)
def extract_text_from_pdf(pdf_bytes):
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        return [page.get_text("text") for page in doc]
    except Exception as e:
        return []

def chunk_text(text, size=800, overlap=150):
    if not text:
        return []
    if overlap >= size:
        overlap = max(1, int(size * 0.2))
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end]
        if end < n and not chunk.endswith(" ") and " " in chunk:
            last_space = chunk.rfind(" ")
            if last_space > int(size * 0.5):
                end = start + last_space
                chunk = text[start:end]
        chunks.append(chunk.strip())
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return [c for c in chunks if c]

@st.cache_resource(show_spinner=True)
def build_index_for_files(file_hashes_and_bytes):
    embedder = get_embedder()
    all_chunks, meta = [], []
    for name, pages in file_hashes_and_bytes:
        for pageno, text in enumerate(pages, start=1):
            for ch in chunk_text(text):
                all_chunks.append(ch)
                meta.append({"file": name, "page": pageno})
    if not all_chunks:
        return {"index": None, "chunks": [], "meta": []}
    embeddings = embedder.encode(all_chunks, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype=np.float32, order='C')
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return {"index": index, "chunks": all_chunks, "meta": meta}

def safe_retrieve(store, query, k=5):
    if not store or not store.get("index"):
        return []
    embedder = get_embedder()
    q_emb = embedder.encode([query], convert_to_numpy=True)
    q_emb = np.asarray(q_emb, dtype=np.float32, order='C')
    n = store["index"].ntotal
    if n == 0:
        return []
    k_search = min(k, n)
    D, I = store["index"].search(q_emb, k_search)
    results = []
    for rank, idx in enumerate(I[0]):
        if idx < 0 or idx >= len(store["chunks"]):
            continue
        results.append({
            "rank": rank + 1,
            "text": store["chunks"][idx],
            "meta": store["meta"][idx],
            "distance": float(D[0][rank])
        })
    return results

def get_api_config():
    if API_TYPE == "azure":
        endpoint = API_BASE.rstrip("/") + "/openai/deployments/" + MODEL + "/chat/completions?api-version=2024-02-15-preview"
        headers = {"api-key": API_KEY, "Content-Type": "application/json"}
    elif API_TYPE == "groq":
        endpoint = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    elif API_TYPE == "ollama":
        endpoint = API_BASE.rstrip("/") + "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
    else:
        endpoint = API_BASE.rstrip("/") + "/v1/chat/completions"
        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    return endpoint, headers

def ask_llm(question, retrieved):
    if not API_KEY and API_TYPE != "ollama":
        return "⚠ No API Key configured — showing best matching text:\n\n" + "\n\n".join([f"(Source: {r['meta']['file']} p{r['meta']['page']})\n{r['text']}" for r in retrieved])
    
    context = "\n\n".join([f"(Source: {r['meta']['file']} p{r['meta']['page']})\n{r['text']}" for r in retrieved])
    
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are StudyMate. Answer only from the provided context. When you cite, include page numbers in square brackets like [p3]. If the answer is not present in context, say you can't find it."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        "temperature": 0.2,
        "max_tokens": 1000
    }
    
    try:
        endpoint, headers = get_api_config()
        r = requests.post(endpoint, headers=headers, json=payload, timeout=60)
        
        if r.status_code == 200:
            response_data = r.json()
            if "choices" in response_data and len(response_data["choices"]) > 0:
                return response_data["choices"][0]["message"]["content"].strip()
        
        return f"⚠ LLM call failed (Status: {r.status_code})\n\nShowing best matching text:\n\n" + "\n\n".join([f"(Source: {r['meta']['file']} p{r['meta']['page']})\n{r['text']}" for r in retrieved[:3]])
        
    except Exception as e:
        return f"⚠ Error: {str(e)}\n\nShowing best matching text:\n\n" + "\n\n".join([f"(Source: {r['meta']['file']} p{r['meta']['page']})\n{r['text']}" for r in retrieved[:3]])

# -------------------
# ANIMATED HEADER
# -------------------
animated_title = """
<div style="text-align: center; padding: 1rem;">
  <h1 style="
    font-size: 3rem;
    font-weight: 900;
    background: linear-gradient(90deg, #ff4d4d, #ff884d, #4dff88, #4d88ff, #884dff);
    background-size: 400% 400%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientMove 8s ease infinite;">
    📚 StudyMate AI – Advanced PDF & Web Research Platform
  </h1>
</div>
<style>
@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
</style>
"""
html(animated_title, height=120)

st.caption("🚀 *ENHANCED*: Advanced Search • Smart Session Management • Parallel Processing • Search Caching")

# -------------------
# MAIN APP WITH ENHANCED TABS
# -------------------
tab1, tab2, tab3, tab4 = st.tabs(["📚 Q&A Hub", "🔍 Advanced Search", "💾 Session Manager", "📊 Analytics"])

# -------------------
# TAB 1: ENHANCED Q&A HUB
# -------------------
with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("📁 Upload & Build")
        files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        
        # Enhanced session naming with tags
        session_name = st.text_input("Session Name", placeholder=f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        tags = st.text_input("Tags (comma separated)", placeholder="machine learning, research, textbook")
        
        # Processing options
        with st.expander("⚙️ Processing Options"):
            chunk_size = st.slider("Chunk Size", 400, 1200, 800)
            chunk_overlap = st.slider("Chunk Overlap", 50, 300, 150)
        
        if st.button("🚀 Build Knowledge Base"):
            if files:
                with st.spinner("Processing PDFs with enhanced features..."):
                    file_pages = []
                    progress = st.progress(0)
                    total = len(files)
                    failed = []
                    
                    for i, f in enumerate(files):
                        try:
                            raw = f.read()
                            pages = extract_text_from_pdf(raw)
                            if not pages:
                                failed.append(f.name)
                            else:
                                file_pages.append((f.name, pages))
                        except:
                            failed.append(f.name)
                        progress.progress((i + 1) / total)
                    
                    store = build_index_for_files(file_pages)
                    st.session_state["store"] = store
                    
                    # Enhanced session data
                    session_data = {
                        "name": session_name or f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        "files": [f.name for f in files if f.name not in failed],
                        "tags": [tag.strip() for tag in tags.split(",") if tag.strip()] if tags else [],
                        "created": datetime.now().isoformat(),
                        "store": store,
                        "settings": {
                            "chunk_size": chunk_size,
                            "chunk_overlap": chunk_overlap
                        },
                        "stats": {
                            "total_chunks": len(store.get("chunks", [])),
                            "total_files": len([f.name for f in files if f.name not in failed])
                        }
                    }
                    session_id = save_session(session_data)
                    st.session_state["current_session_id"] = session_id
                    
                    st.success(f"✅ Knowledge Base Ready! Session saved: {session_data['name']}")
                    if failed:
                        st.warning(f"Failed files: {', '.join(failed)}")
                    
                    # Display stats
                    st.info(f"📊 Processed {len(store.get('chunks', []))} chunks from {len(file_pages)} files")
            else:
                st.error("Please upload at least one PDF file.")
    
    with col2:
        st.header("🤖 Intelligent Q&A")
        
        # Enhanced search mode selection
        search_modes = st.multiselect(
            "Search Sources:",
            ["📄 PDF Documents", "🌐 Live Web Search"],
            default=["📄 PDF Documents"],
            help="Select which sources to search"
        )
        
        # Advanced options
        with st.expander("🔧 Advanced Options"):
            col_a, col_b = st.columns(2)
            with col_a:
                num_pdf_results = st.slider("PDF Results", 3, 10, 5)
                num_web_results = st.slider("Web Results", 3, 15, 8)
            with col_b:
                search_depth = st.selectbox("Search Depth", ["Quick", "Standard", "Deep"], index=1)
                enable_cache = st.checkbox("Use Search Cache", value=True)
        
        question = st.text_input("Your question:", placeholder="What would you like to research?")
        
        # Quick question suggestions
        if "store" in st.session_state:
            st.write("💡 **Suggested questions:**")
            suggestions = ["Summarize the main topics", "What are the key findings?", "List important definitions"]
            cols = st.columns(3)
            for i, suggestion in enumerate(suggestions):
                with cols[i]:
                    if st.button(suggestion, key=f"suggest_{i}"):
                        st.session_state["suggested_question"] = suggestion
        
        # Use suggested question if selected
        if "suggested_question" in st.session_state:
            question = st.session_state["suggested_question"]
            del st.session_state["suggested_question"]
        
        if question and st.button("🔍 Research & Answer"):
            with st.spinner("Conducting comprehensive research..."):
                # Prepare search modes
                search_mode_keys = []
                if "📄 PDF Documents" in search_modes:
                    search_mode_keys.append("pdf")
                if "🌐 Live Web Search" in search_modes:
                    search_mode_keys.append("web")
                
                if not search_mode_keys:
                    st.error("Please select at least one search source.")
                else:
                    # Adjust parameters based on search depth
                    depth_multiplier = {"Quick": 0.7, "Standard": 1.0, "Deep": 1.5}[search_depth]
                    adjusted_web_results = int(num_web_results * depth_multiplier)
                    
                    pdf_store = st.session_state.get("store") if "pdf" in search_mode_keys else None
                    answer, search_results = smart_search_and_ask(
                        question, 
                        pdf_store, 
                        search_mode_keys, 
                        adjusted_web_results
                    )
                    
                    st.markdown("### 💡 Comprehensive Answer")
                    st.markdown(answer)
                    
                    # Display results in organized tabs
                    if search_results:
                        result_tabs = []
                        if "pdf" in search_results and search_results["pdf"]:
                            result_tabs.append("📄 PDF Sources")
                        if "web" in search_results and search_results["web"]:
                            result_tabs.append("🌐 Web Sources")
                        
                        if result_tabs:
                            source_tabs = st.tabs(result_tabs)
                            
                            tab_idx = 0
                            if "pdf" in search_results and search_results["pdf"]:
                                with source_tabs[tab_idx]:
                                    for r in search_results["pdf"]:
                                        with st.expander(f"{r['meta']['file']} - Page {r['meta']['page']} (Relevance: {100-int(r.get('distance', 0)*100)}%)", expanded=False):
                                            st.write(r["text"][:300] + "..." if len(r["text"]) > 300 else r["text"])
                                tab_idx += 1
                            
                            if "web" in search_results and search_results["web"]:
                                with source_tabs[tab_idx]:
                                    for i, r in enumerate(search_results["web"]):
                                        with st.expander(f"{r['title']} ({r['source']})", expanded=i < 2):
                                            st.write(f"**Summary:** {r['snippet']}")
                                            st.write(f"**URL:** [{r['url']}]({r['url']})")
                                            if r.get('date'):
                                                st.write(f"**Date:** {r['date']}")

# -------------------
# TAB 2: ADVANCED LIVE SEARCH
# -------------------
with tab2:
    st.header("🔍 Advanced Live Search & Research")
    st.caption("Conduct parallel searches across multiple queries with AI-powered analysis")
    
    # Search interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        search_input_mode = st.radio("Search Mode:", ["Single Query", "Multiple Queries", "Research Topic"], horizontal=True)
        
        if search_input_mode == "Single Query":
            search_query = st.text_input("Search Query:", placeholder="Enter your search query...")
            search_queries = [search_query] if search_query else []
            
        elif search_input_mode == "Multiple Queries":
            search_text = st.text_area("Multiple Queries (one per line):", placeholder="Query 1\nQuery 2\nQuery 3...")
            search_queries = [q.strip() for q in search_text.split('\n') if q.strip()]
            
        else:  # Research Topic
            research_topic = st.text_input("Research Topic:", placeholder="e.g., Climate Change Impact on Agriculture")
            if research_topic:
                # Auto-generate research queries
                search_queries = [
                    research_topic,
                    f"{research_topic} recent studies",
                    f"{research_topic} statistics data",
                    f"{research_topic} expert opinions",
                    f"latest news {research_topic}"
                ]
            else:
                search_queries = []
    
    with col2:
        st.write("**Search Settings:**")
        results_per_query = st.slider("Results per query:", 2, 8, 4)
        search_engines = st.multiselect(
            "Search Engines:",
            ["SerpApi", "Bing", "DuckDuckGo"],
            default=["DuckDuckGo"] if not SEARCH_API_KEY else ["SerpApi"]
        )
        
        # Search execution
        if search_queries and st.button("🚀 Execute Search"):
            if not search_engines:
                st.error("Please select at least one search engine.")
            else:
                with st.spinner(f"Searching {len(search_queries)} queries across {len(search_engines)} engines..."):
                    all_results = {}
                    
                    # Progress tracking
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    total_searches = len(search_queries) * len(search_engines)
                    completed_searches = 0
                    
                    for engine in search_engines:
                        # Temporarily set search engine
                        original_engine = SEARCH_ENGINE
                        globals()['SEARCH_ENGINE'] = engine.lower()
                        
                        for i, query in enumerate(search_queries):
                            status_text.text(f"Searching: {query} via {engine}")
                            
                            try:
                                results = search_web(query, results_per_query)
                                if query not in all_results:
                                    all_results[query] = {}
                                all_results[query][engine] = results
                            except Exception as e:
                                st.error(f"Search failed for '{query}' via {engine}: {e}")
                            
                            completed_searches += 1
                            progress_bar.progress(completed_searches / total_searches)
                    
                    # Restore original search engine
                    globals()['SEARCH_ENGINE'] = original_engine
                    
                    status_text.text("Search completed! Analyzing results...")
                    
                    # Store results in session state
                    st.session_state["search_results"] = all_results
                    st.session_state["search_queries"] = search_queries
                    
                    st.success(f"✅ Completed {completed_searches} searches!")
    
    # Display results
    if "search_results" in st.session_state and st.session_state["search_results"]:
        st.header("📊 Search Results Analysis")
        
        # Results overview
        total_results = sum(
            len(engine_results) 
            for query_results in st.session_state["search_results"].values() 
            for engine_results in query_results.values()
        )
        st.metric("Total Results Found", total_results)
        
        # Query-wise results
        for query in st.session_state["search_queries"]:
            if query in st.session_state["search_results"]:
                st.subheader(f"🔍 Query: {query}")
                
                # Combine results from all engines for this query
                all_query_results = []
                for engine, results in st.session_state["search_results"][query].items():
                    all_query_results.extend(results)
                
                if all_query_results:
                    # Display top results
                    for i, result in enumerate(all_query_results[:6]):  # Show top 6 results
                        with st.expander(f"{result['title']} ({result['source']})", expanded=i < 2):
                            st.write(f"**Summary:** {result['snippet']}")
                            st.write(f"**URL:** [{result['url']}]({result['url']})")
                            if result.get('date'):
                                st.write(f"**Date:** {result['date']}")
                            if result.get('position'):
                                st.write(f"**Search Position:** {result['position']}")
                    
                    # Ask questions about these results
                    follow_up_key = f"followup_{query}"
                    follow_up = st.text_input(f"Ask about '{query}' results:", key=follow_up_key)
                    
                    if follow_up:
                        context = "\n\n".join([
                            f"Title: {r['title']}\nContent: {r['snippet']}\nSource: {r['url']}" 
                            for r in all_query_results[:8]
                        ])
                        answer = ask_llm_with_context(follow_up, context)
                        st.markdown("**🤖 AI Analysis:**")
                        st.markdown(answer)
                
                st.divider()
    
    # Bulk analysis option
    if "search_results" in st.session_state:
        st.header("📈 Comprehensive Analysis")
        analysis_question = st.text_input(
            "Ask a question about all search results:",
            placeholder="What are the main themes across all search results?"
        )
        
        if analysis_question and st.button("🧠 Analyze All Results"):
            with st.spinner("Performing comprehensive analysis..."):
                # Combine all results
                all_combined_results = []
                for query_results in st.session_state["search_results"].values():
                    for engine_results in query_results.values():
                        all_combined_results.extend(engine_results)
                
                # Create comprehensive context
                comprehensive_context = "\n\n".join([
                    f"Source: {r['title']}\nContent: {r['snippet']}\nURL: {r['url']}" 
                    for r in all_combined_results[:20]  # Limit to avoid token limits
                ])
                
                analysis = ask_llm_with_context(analysis_question, comprehensive_context)
                st.markdown("### 🎯 Comprehensive Analysis")
                st.markdown(analysis)

# -------------------
# TAB 3: ENHANCED SESSION MANAGER
# -------------------
with tab3:
    st.header("💾 Advanced Session Management")
    st.caption("Organize, manage, and analyze your research sessions")
    
    # Session controls
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 Refresh Sessions"):
            st.rerun()
    with col2:
        if st.button("🧹 Clear Cache"):
            if os.path.exists(CACHE_DIR):
                import shutil
                shutil.rmtree(CACHE_DIR)
                os.makedirs(CACHE_DIR)
            st.success("Cache cleared!")
    with col3:
        show_stats = st.checkbox("Show Statistics", value=True)
    
    # List and manage sessions
    sessions = list_sessions()
    
    if sessions:
        # Filter and search
        search_term = st.text_input("🔍 Search sessions:", placeholder="Search by name or tag...")
        tag_filter = st.multiselect("Filter by tags:", 
                                   list(set(tag for session in sessions for tag in session.get('tags', []))))
        
        # Apply filters
        filtered_sessions = sessions
        if search_term:
            filtered_sessions = [s for s in filtered_sessions if search_term.lower() in s['name'].lower()]
        if tag_filter:
            filtered_sessions = [s for s in filtered_sessions if any(tag in s.get('tags', []) for tag in tag_filter)]
        
        st.subheader(f"📋 Sessions ({len(filtered_sessions)} of {len(sessions)})")
        
        for session in filtered_sessions:
            with st.expander(f"📁 {session['name']}", expanded=False):
                col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
                
                with col1:
                    st.write(f"**Files:** {', '.join(session['files'][:3])}")
                    if len(session['files']) > 3:
                        st.caption(f"... and {len(session['files']) - 3} more")
                    
                    if session.get('tags'):
                        st.write(f"**Tags:** {', '.join(session['tags'])}")
                    
                    st.caption(f"**Created:** {session['created'][:16]}")
                    st.caption(f"**Updated:** {session['last_updated'][:16]}")
                
                with col2:
                    if show_stats:
                        st.metric("Files", session.get('file_count', len(session['files'])))
                
                with col3:
                    if st.button("📂 Load", key=f"load_{session['id']}"):
                        session_data = load_session(session['id'])
                        if session_data and session_data.get('store'):
                            st.session_state["store"] = session_data['store']
                            st.session_state["current_session_id"] = session['id']
                            st.success(f"✅ Loaded: {session['name']}")
                            st.rerun()
                    
                    if st.button("📤 Export", key=f"export_{session['id']}"):
                        export_data = export_session(session['id'])
                        if export_data:
                            st.download_button(
                                "💾 Download JSON",
                                export_data,
                                file_name=f"session_{session['id']}.json",
                                mime="application/json",
                                key=f"download_{session['id']}"
                            )
                
                with col4:
                    if st.button("🗑️ Delete", key=f"delete_{session['id']}"):
                        if delete_session(session['id']):
                            st.success("Session deleted")
                            st.rerun()
        
        # Bulk operations
        st.subheader("🔧 Bulk Operations")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📊 Generate Report"):
                st.write("### 📈 Session Statistics Report")
                total_files = sum(len(s.get('files', [])) for s in sessions)
                total_tags = len(set(tag for s in sessions for tag in s.get('tags', [])))
                
                st.metric("Total Sessions", len(sessions))
                st.metric("Total Files Processed", total_files)
                st.metric("Unique Tags", total_tags)
                
                # Most common tags
                from collections import Counter
                all_tags = [tag for s in sessions for tag in s.get('tags', [])]
                if all_tags:
                    tag_counts = Counter(all_tags)
                    st.write("**Most Common Tags:**")
                    for tag, count in tag_counts.most_common(5):
                        st.write(f"• {tag}: {count} sessions")
        
        with col2:
            if st.button("🧹 Cleanup Old Sessions"):
                # Delete sessions older than 30 days
                cutoff_date = datetime.now() - timedelta(days=30)
                deleted = 0
                for session in sessions:
                    try:
                        session_date = datetime.fromisoformat(session['last_updated'])
                        if session_date < cutoff_date:
                            delete_session(session['id'])
                            deleted += 1
                    except:
                        continue
                st.success(f"Deleted {deleted} old sessions")
                if deleted > 0:
                    st.rerun()
    
    else:
        st.info("💡 No sessions found. Create your first session by uploading PDFs in the Q&A tab!")
    
    # Current session info
    if "current_session_id" in st.session_state:
        st.subheader("📍 Active Session")
        current_session = load_session(st.session_state["current_session_id"])
        if current_session:
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"**Session:** {current_session['name']}")
                st.write(f"**Files:** {', '.join(current_session.get('files', []))}")
            with col2:
                if current_session.get('stats'):
                    st.metric("Total Chunks", current_session['stats'].get('total_chunks', 'N/A'))
                    st.metric("Files", current_session['stats'].get('total_files', 'N/A'))

# -------------------
# TAB 4: ANALYTICS & INSIGHTS
# -------------------
with tab4:
    st.header("📊 Analytics & Insights")
    st.caption("Deep insights into your research sessions and search patterns")
    
    # Overall statistics
    sessions = list_sessions()
    if sessions:
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Sessions", len(sessions))
        
        with col2:
            total_files = sum(len(s.get('files', [])) for s in sessions)
            st.metric("Files Processed", total_files)
        
        with col3:
            all_tags = [tag for s in sessions for tag in s.get('tags', [])]
            unique_tags = len(set(all_tags)) if all_tags else 0
            st.metric("Unique Tags", unique_tags)
        
        with col4:
            # Average files per session
            avg_files = total_files / len(sessions) if sessions else 0
            st.metric("Avg Files/Session", f"{avg_files:.1f}")
        
        # Visual analytics
        if len(sessions) > 1:
            st.subheader("📈 Session Trends")
            
            # Sessions over time
            import pandas as pd
            session_dates = []
            for s in sessions:
                try:
                    date = datetime.fromisoformat(s['created']).date()
                    session_dates.append(date)
                except:
                    continue
            
            if session_dates:
                df = pd.DataFrame({'date': session_dates, 'count': 1})
                df = df.groupby('date').count().reset_index()
                
                st.line_chart(df.set_index('date'))
        
        # Tag analysis
        if all_tags:
            st.subheader("🏷️ Tag Analysis")
            from collections import Counter
            tag_counts = Counter(all_tags)
            
            # Display as bar chart
            import pandas as pd
            tag_df = pd.DataFrame(list(tag_counts.items()), columns=['Tag', 'Count'])
            st.bar_chart(tag_df.set_index('Tag'))
        
        # Session details
        st.subheader("📋 Detailed Session Analysis")
        for session in sessions[:5]:  # Show top 5 recent sessions
            with st.expander(f"Analysis: {session['name']}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Created:** {session['created'][:16]}")
                    st.write(f"**Files:** {len(session.get('files', []))}")
                    st.write(f"**Tags:** {', '.join(session.get('tags', []))}")
                
                with col2:
                    # Load full session for detailed stats
                    full_session = load_session(session['id'])
                    if full_session and full_session.get('stats'):
                        st.write(f"**Total Chunks:** {full_session['stats'].get('total_chunks', 'N/A')}")
                        if full_session.get('settings'):
                            st.write(f"**Chunk Size:** {full_session['settings'].get('chunk_size', 'Default')}")
    
    else:
        st.info("📈 Analytics will appear here once you create some sessions!")

# -------------------
# ENHANCED SIDEBAR CONFIGURATION
# -------------------
with st.sidebar:
    st.header("⚙️ System Configuration")
    
    # Status indicators
    st.subheader("🔌 Service Status")
    col1, col2 = st.columns(2)
    
    with col1:
        llm_status = "✅" if API_KEY or API_TYPE == "ollama" else "❌"
        st.write(f"{llm_status} LLM API")
    
    with col2:
        search_status = "✅" if SEARCH_API_KEY or SEARCH_ENGINE == "duckduckgo" else "❌"
        st.write(f"{search_status} Search API")
    
    # LLM Configuration
    with st.expander("🤖 LLM Settings", expanded=True):
        st.write(f"**Type:** {API_TYPE.title()}")
        st.write(f"**Model:** {MODEL}")
        st.write(f"**Endpoint:** {API_BASE[:50]}..." if len(API_BASE) > 50 else API_BASE)
        
        if not API_KEY and API_TYPE != "ollama":
            st.warning("⚠️ No API key configured")
    
    # Search Configuration
    with st.expander("🔍 Search Settings", expanded=True):
        st.write(f"**Engine:** {SEARCH_ENGINE.title()}")
        st.write(f"**API Status:** {'Configured' if SEARCH_API_KEY else 'Not Set'}")
        
        # Cache statistics
        cache_info = "N/A"
        try:
            cache_file = f"{CACHE_DIR}/search_cache.json"
            if os.path.exists(cache_file):
                with open(cache_file, 'r') as f:
                    cache_data = json.load(f)
                    cache_info = f"{len(cache_data)} entries"
        except:
            pass
        st.write(f"**Cache:** {cache_info}")
    
    # Performance Settings
    with st.expander("⚡ Performance"):
        st.write("**Threading:** Enabled")
        st.write("**Caching:** Active")
        st.write("**Parallel Search:** Available")
        
        # Session storage info
        session_count = len(list_sessions())
        st.write(f"**Stored Sessions:** {session_count}")
    
    # Configuration templates
    with st.expander("📝 Setup Examples", expanded=False):
        st.code("""# Complete .env configuration
# LLM API (choose one)
API_TYPE=openai
LLM_API_BASE=https://api.openai.com
LLM_API_KEY=sk-your-openai-key
LLM_MODEL=gpt-3.5-turbo

# OR Groq
API_TYPE=groq
LLM_API_KEY=gsk_your-groq-key
LLM_MODEL=mixtral-8x7b-32768

# Search API (choose one)
SEARCH_ENGINE=serpapi
SEARCH_API_KEY=your-serpapi-key

# OR Bing
SEARCH_ENGINE=bing  
SEARCH_API_KEY=your-bing-key

# OR Google Custom Search
SEARCH_ENGINE=google
SEARCH_API_KEY=your-google-api-key
GOOGLE_CX=your-custom-search-id

# OR DuckDuckGo (no key needed)
SEARCH_ENGINE=duckduckgo""")
    
    # System info
    st.divider()
    st.caption("🚀 Enhanced StudyMate AI v2.0")
    st.caption("Advanced Research & Session Management")

if __name__ == "__main__":
    st.write("StudyMate AI is running! 🎓")
