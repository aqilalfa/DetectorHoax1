import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np


class MemorySystem:
    """
    Comprehensive memory and learning system for fact-checking
    """
    
    def __init__(self, memory_dir: str = "memory_data"):
        self.memory_dir = memory_dir
        self.db_path = os.path.join(memory_dir, "fact_check_memory.db")
        
        # Create memory directory
        os.makedirs(memory_dir, exist_ok=True)
        
        # Initialize components step by step
        self._init_sqlite_db()
        print("✅ SQLite database initialized")
        
        # Initialize other components
        self.embedding_model = None
        self.chroma_client = None
        
        try:
            self._init_embedding_model()
        except Exception as e:
            print(f"⚠️ Embedding model initialization failed: {e}")
            
        try:
            self._init_vector_db()
        except Exception as e:
            print(f"⚠️ Vector database initialization failed: {e}")
        
    def _init_sqlite_db(self):
        """Initialize SQLite database for structured data"""
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        
        # Create tables
        self._create_tables()
        
    def _create_tables(self):
        """Create necessary database tables"""
        
        # Claims table
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS claims (
            id TEXT PRIMARY KEY,
            claim_text TEXT NOT NULL,
            claim_hash TEXT UNIQUE,
            first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_processed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            process_count INTEGER DEFAULT 1,
            avg_confidence REAL,
            most_common_verdict TEXT,
            verdict_history TEXT,
            language TEXT DEFAULT 'id'
        )
        """)
        
        # Investigations table
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS investigations (
            id TEXT PRIMARY KEY,
            claim_id TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            verdict TEXT,
            confidence_score REAL,
            evidence_strength TEXT,
            sources_count INTEGER,
            processing_time REAL,
            agent_performance TEXT,
            FOREIGN KEY (claim_id) REFERENCES claims (id)
        )
        """)
        
        # User feedback table
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_feedback (
            id TEXT PRIMARY KEY,
            investigation_id TEXT,
            feedback_type TEXT,
            feedback_value TEXT,
            user_comment TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (investigation_id) REFERENCES investigations (id)
        )
        """)
        
        # Source credibility learning table
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS source_credibility (
            domain TEXT PRIMARY KEY,
            credibility_score REAL,
            usage_count INTEGER DEFAULT 1,
            positive_feedback INTEGER DEFAULT 0,
            negative_feedback INTEGER DEFAULT 0,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        self.conn.commit()
        
    def _init_embedding_model(self):
        """Initialize sentence transformer model"""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(
                'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
            )
            print("✅ Embedding model loaded successfully")
        except Exception as e:
            print(f"❌ Embedding model loading failed: {e}")
            self.embedding_model = None
    
    def _init_vector_db(self):
        """Initialize ChromaDB for vector storage"""
        try:
            import chromadb

            # Initialize ChromaDB client
            self.chroma_client = chromadb.PersistentClient(
                path=os.path.join(self.memory_dir, "chroma_db")
            )
            
            # Get or create collections
            self.claims_collection = self.chroma_client.get_or_create_collection(
                name="processed_claims",
                metadata={"hnsw:space": "cosine"}
            )
            
            print("✅ Vector database initialized successfully")
            
        except Exception as e:
            print(f"❌ Vector database initialization failed: {e}")
            self.chroma_client = None
    
    def test_basic_functionality(self):
        """Test basic database operations"""
        try:
            # Test database connection
            self.cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = self.cursor.fetchall()
            print(f"✅ Database tables created: {[t[0] for t in tables]}")
            
            # Test basic insert
            test_id = str(uuid.uuid4())
            self.cursor.execute("""
            INSERT INTO claims (id, claim_text, claim_hash) 
            VALUES (?, ?, ?)
            """, (test_id, "Test claim", "test_hash"))
            
            # Test basic select
            self.cursor.execute("SELECT claim_text FROM claims WHERE id = ?", (test_id,))
            result = self.cursor.fetchone()
            
            if result and result[0] == "Test claim":
                print("✅ Basic database operations working")
                
                # Clean up test data
                self.cursor.execute("DELETE FROM claims WHERE id = ?", (test_id,))
                self.conn.commit()
                return True
            else:
                print("❌ Database operations failed")
                return False
                
        except Exception as e:
            print(f"❌ Database test failed: {e}")
            return False
    
    def _get_or_create_claim_id(self, claim: str) -> str:
        """Get existing claim ID or create new one"""
        claim_hash = str(hash(claim.lower().strip()))
        
        # Check if claim exists
        self.cursor.execute("SELECT id FROM claims WHERE claim_hash = ?", (claim_hash,))
        result = self.cursor.fetchone()
        
        if result:
            # Update process count and last processed
            claim_id = result[0]
            self.cursor.execute("""
            UPDATE claims SET process_count = process_count + 1, last_processed = CURRENT_TIMESTAMP 
            WHERE id = ?
            """, (claim_id,))
            return claim_id
        else:
            # Create new claim
            claim_id = str(uuid.uuid4())
            self.cursor.execute("""
            INSERT INTO claims (id, claim_text, claim_hash) VALUES (?, ?, ?)
            """, (claim_id, claim, claim_hash))
            return claim_id
    
    def store_investigation(self, claim: str, investigation_data: Dict[str, Any]) -> str:
        """Store investigation results and learn from them"""
        try:
            # Generate IDs
            claim_id = self._get_or_create_claim_id(claim)
            investigation_id = str(uuid.uuid4())
            
            # Extract data safely
            report = investigation_data.get('final_report', {})
            if not report:
                report = investigation_data.get('report', {})
            
            verdict = report.get('verdict', 'Unknown')
            confidence = report.get('confidence_score', 0)
            
            # Get evidence strength
            credibility_data = investigation_data.get('credibility_analysis', {})
            if not credibility_data:
                credibility_data = investigation_data.get('agent_results', {}).get('credibility_analyst', {}).get('results', {})
            
            evidence_strength = credibility_data.get('evidence_strength', 'Unknown')
            
            # Get sources count
            research_data = investigation_data.get('research_data', {})
            if not research_data:
                research_data = investigation_data.get('agent_results', {}).get('research_agent', {})
            
            sources = research_data.get('sources', [])
            sources_count = len(sources) if isinstance(sources, list) else 0
            
            processing_time = investigation_data.get('metadata', {}).get('processing_time', 0)
            
            # Store investigation
            self.cursor.execute("""
            INSERT INTO investigations 
            (id, claim_id, verdict, confidence_score, evidence_strength, sources_count, processing_time, agent_performance)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                investigation_id, claim_id, verdict, confidence, 
                evidence_strength, sources_count, processing_time,
                json.dumps({
                    'agent_results': investigation_data.get('agent_results', {}),
                    'metadata': investigation_data.get('metadata', {})
                })
            ))
            
            # Update claim statistics
            self._update_claim_statistics(claim_id, verdict, confidence)
            
            # Store in vector database
            if self.embedding_model and self.chroma_client:
                self._store_vector_data(claim, investigation_data, investigation_id)
            
            # Learn from sources
            self._learn_from_sources(research_data)
            
            self.conn.commit()
            print(f"✅ Investigation stored with ID: {investigation_id}")
            return investigation_id
            
        except Exception as e:
            print(f"❌ Error storing investigation: {e}")
            return None
    
    def _update_claim_statistics(self, claim_id: str, verdict: str, confidence: float):
        """Update claim statistics based on new investigation"""
        try:
            # Get current statistics
            self.cursor.execute("""
            SELECT avg_confidence, verdict_history FROM claims WHERE id = ?
            """, (claim_id,))
            result = self.cursor.fetchone()
            
            if result:
                current_avg, verdict_history = result
                
                # Update verdict history
                history = json.loads(verdict_history) if verdict_history else []
                history.append({
                    'verdict': verdict,
                    'confidence': confidence,
                    'timestamp': datetime.now().isoformat()
                })
                
                # Calculate new average confidence
                confidences = [h['confidence'] for h in history if isinstance(h.get('confidence'), (int, float))]
                new_avg = sum(confidences) / len(confidences) if confidences else confidence
                
                # Find most common verdict
                verdicts = [h['verdict'] for h in history]
                most_common = max(set(verdicts), key=verdicts.count) if verdicts else verdict
                
                # Update claim
                self.cursor.execute("""
                UPDATE claims SET avg_confidence = ?, most_common_verdict = ?, verdict_history = ?
                WHERE id = ?
                """, (new_avg, most_common, json.dumps(history), claim_id))
                
        except Exception as e:
            print(f"❌ Error updating claim statistics: {e}")
    
    def _learn_from_sources(self, research_data: Dict):
        """Learn source credibility from investigation results"""
        try:
            sources = research_data.get('sources', [])
            
            for source in sources:
                if isinstance(source, dict):
                    domain = self._extract_domain(source.get('url', ''))
                    if domain:
                        credibility_score = source.get('credibility_score', 50)
                        
                        # Ensure credibility_score is numeric
                        if not isinstance(credibility_score, (int, float)):
                            credibility_score = 50
                        
                        # Update source credibility
                        self.cursor.execute("""
                        INSERT OR REPLACE INTO source_credibility 
                        (domain, credibility_score, usage_count, last_updated)
                        VALUES (?, ?, 
                            COALESCE((SELECT usage_count FROM source_credibility WHERE domain = ?), 0) + 1,
                            CURRENT_TIMESTAMP)
                        """, (domain, credibility_score, domain))
                        
        except Exception as e:
            print(f"❌ Error learning from sources: {e}")
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL"""
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc.lower()
        except:
            return None
    
    def _store_vector_data(self, claim: str, investigation_data: Dict, investigation_id: str):
        """Store investigation data in vector database"""
        try:
            # Generate embedding for claim
            claim_embedding = self.embedding_model.encode(claim).tolist()
            
            # Extract metadata
            report = investigation_data.get('final_report', investigation_data.get('report', {}))
            
            # Store claim with metadata
            self.claims_collection.add(
                embeddings=[claim_embedding],
                documents=[claim],
                metadatas=[{
                    'investigation_id': investigation_id,
                    'verdict': report.get('verdict', 'Unknown'),
                    'confidence': report.get('confidence_score', 0),
                    'timestamp': datetime.now().isoformat()
                }],
                ids=[investigation_id]
            )
            
            print(f"✅ Vector data stored for investigation: {investigation_id}")
                    
        except Exception as e:
            print(f"❌ Error storing vector data: {e}")
    
    def find_similar_claims(self, claim: str, limit: int = 5) -> List[Dict]:
        """Find similar previously processed claims"""
        if not self.embedding_model or not self.chroma_client:
            print("⚠️ Vector search not available - embedding model or vector DB not initialized")
            return []
        
        try:
            # Generate embedding for input claim
            query_embedding = self.embedding_model.encode(claim).tolist()
            
            # Search for similar claims
            results = self.claims_collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                include=['documents', 'metadatas', 'distances']
            )
            
            similar_claims = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    similarity = 1 - results['distances'][0][i]  # Convert distance to similarity
                    if similarity > 0.5:  # Only include reasonably similar claims
                        similar_claims.append({
                            'claim': doc,
                            'similarity': similarity,
                            'metadata': results['metadatas'][0][i],
                            'investigation_id': results['metadatas'][0][i]['investigation_id']
                        })
            
            return similar_claims
            
        except Exception as e:
            print(f"❌ Error finding similar claims: {e}")
            return []
    
    def store_user_feedback(self, investigation_id: str, feedback_type: str, 
                           feedback_value: str = None, comment: str = None) -> bool:
        """Store user feedback for learning"""
        try:
            feedback_id = str(uuid.uuid4())
            self.cursor.execute("""
            INSERT INTO user_feedback (id, investigation_id, feedback_type, feedback_value, user_comment)
            VALUES (?, ?, ?, ?, ?)
            """, (feedback_id, investigation_id, feedback_type, feedback_value, comment))
            
            # Update source credibility based on feedback
            self._update_credibility_from_feedback(investigation_id, feedback_type)
            
            self.conn.commit()
            print(f"✅ User feedback stored: {feedback_type}")
            return True
            
        except Exception as e:
            print(f"❌ Error storing feedback: {e}")
            return False
    
    def _update_credibility_from_feedback(self, investigation_id: str, feedback_type: str):
        """Update source credibility based on user feedback"""
        try:
            # Get investigation data
            self.cursor.execute("""
            SELECT agent_performance FROM investigations WHERE id = ?
            """, (investigation_id,))
            
            result = self.cursor.fetchone()
            if result and result[0]:
                try:
                    agent_data = json.loads(result[0])
                    agent_results = agent_data.get('agent_results', {})
                    research_data = agent_results.get('research_agent', {})
                    sources = research_data.get('sources', [])
                    
                    # Update credibility for all sources used
                    for source in sources:
                        if isinstance(source, dict):
                            domain = self._extract_domain(source.get('url', ''))
                            if domain:
                                if feedback_type == 'thumbs_up':
                                    self.cursor.execute("""
                                    UPDATE source_credibility 
                                    SET positive_feedback = positive_feedback + 1,
                                        credibility_score = MIN(100, credibility_score + 2)
                                    WHERE domain = ?
                                    """, (domain,))
                                elif feedback_type == 'thumbs_down':
                                    self.cursor.execute("""
                                    UPDATE source_credibility 
                                    SET negative_feedback = negative_feedback + 1,
                                        credibility_score = MAX(0, credibility_score - 3)
                                    WHERE domain = ?
                                    """, (domain,))
                                    
                except json.JSONDecodeError:
                    print("⚠️ Could not parse agent performance data")
                    
        except Exception as e:
            print(f"❌ Error updating credibility from feedback: {e}")
    
    def get_source_credibility(self, domain: str) -> Dict[str, Any]:
        """Get learned credibility score for a domain"""
        try:
            self.cursor.execute("""
            SELECT credibility_score, usage_count, positive_feedback, negative_feedback
            FROM source_credibility WHERE domain = ?
            """, (domain,))
            
            result = self.cursor.fetchone()
            if result:
                return {
                    'credibility_score': result[0],
                    'usage_count': result[1],
                    'positive_feedback': result[2],
                    'negative_feedback': result[3],
                    'learned': True
                }
            return {'learned': False}
        except Exception as e:
            print(f"❌ Error getting source credibility: {e}")
            return {'learned': False}
    
    def get_learning_insights(self) -> Dict[str, Any]:
        """Get insights about what the system has learned"""
        try:
            insights = {}
            
            # Claim statistics
            self.cursor.execute("SELECT COUNT(*) FROM claims")
            insights['total_claims'] = self.cursor.fetchone()[0]
            
            self.cursor.execute("SELECT COUNT(*) FROM investigations")
            insights['total_investigations'] = self.cursor.fetchone()[0]
            
            # Most common verdicts
            self.cursor.execute("""
            SELECT verdict, COUNT(*) FROM investigations 
            WHERE verdict IS NOT NULL AND verdict != ''
            GROUP BY verdict ORDER BY COUNT(*) DESC LIMIT 5
            """)
            insights['common_verdicts'] = dict(self.cursor.fetchall())
            
            # Top credible domains
            self.cursor.execute("""
            SELECT domain, credibility_score FROM source_credibility 
            WHERE domain IS NOT NULL
            ORDER BY credibility_score DESC LIMIT 10
            """)
            insights['top_credible_domains'] = dict(self.cursor.fetchall())
            
            # User feedback stats
            self.cursor.execute("""
            SELECT feedback_type, COUNT(*) FROM user_feedback 
            WHERE feedback_type IS NOT NULL
            GROUP BY feedback_type
            """)
            insights['feedback_stats'] = dict(self.cursor.fetchall())
            
            return insights
            
        except Exception as e:
            print(f"❌ Error getting learning insights: {e}")
            return {
                'total_claims': 0,
                'total_investigations': 0,
                'common_verdicts': {},
                'top_credible_domains': {},
                'feedback_stats': {}
            }
    
    def close(self):
        """Close database connections"""
        if hasattr(self, 'conn'):
            self.conn.close()
