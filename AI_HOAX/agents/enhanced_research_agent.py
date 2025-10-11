# agents/enhanced_research_agent.py
"""
Enhanced Research Agent v2.0 - Advanced data collection with multiple source providers
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
import wikipedia
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from tools.custom_tools import get_all_tools


class EnhancedResearchAgent:
    """
    Enhanced Research Agent v2.0 - Multi-source, robust data collection
    
    Key Improvements:
    - Multiple search providers (Tavily, Wikipedia, DuckDuckGo fallback)
    - Advanced URL validation and content extraction
    - Parallel processing for faster data collection
    - Better error handling and recovery mechanisms
    - Source quality scoring and filtering
    - Domain expertise detection
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="gemma2-9b-it",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Primary search tool
        self.search_tool = TavilySearchResults(
            max_results=12,
            api_key=os.getenv("TAVILY_API_KEY")
        )
        
        # Initialize all custom tools
        self.all_tools = get_all_tools()
        self.tools_dict = {tool.name: tool for tool in self.all_tools}
        
        # Trusted domains for source quality scoring
        self.trusted_domains = {
            # Government & Official
            'gov.id': 95, 'go.id': 95, 'kemkes.go.id': 98, 'who.int': 95,
            'bnpb.go.id': 90, 'bi.go.id': 95, 'bps.go.id': 95,
            
            # Academic & Research
            'scholar.google.com': 90, 'researchgate.net': 85, 'pubmed.ncbi.nlm.nih.gov': 95,
            'ieee.org': 90, 'springer.com': 85, 'sciencedirect.com': 85,
            
            # Established News Media
            'bbc.com': 85, 'reuters.com': 88, 'ap.org': 87, 'kompas.com': 80,
            'detik.com': 75, 'tempo.co': 80, 'liputan6.com': 75,
            
            # Fact-checking Organizations
            'snopes.com': 95, 'factcheck.org': 95, 'politifact.com': 90,
            'hoax-slayer.com': 85, 'cekfakta.com': 90, 'turnbackhoax.id': 90,
            
            # Wikipedia & Educational
            'wikipedia.org': 80, 'britannica.com': 90, 'investopedia.com': 85
        }
        
        # Enhanced data collection prompt
        self.data_collection_prompt = ChatPromptTemplate.from_template("""
        You are the Enhanced Research Agent v2.0, specialized in comprehensive data collection.

        ENHANCED CAPABILITIES:
        - Multi-source data collection (web, academic, government, media)
        - Advanced source validation and quality scoring
        - Parallel processing for efficient data gathering
        - Domain expertise detection and specialized search strategies
        - Real-time URL validation and content extraction

        RESEARCH QUERY: "{query}"
        INVESTIGATION MODE: {mode}
        DOMAIN EXPERTISE: {domain}

        Execute comprehensive data collection following these protocols:
        1. Use multiple search strategies based on query complexity
        2. Validate all sources for accessibility and reliability
        3. Extract key information while maintaining source attribution
        4. Provide comprehensive data without interpretation

        Focus on gathering factual, verifiable information from credible sources.
        """)
    
    def _enhanced_url_validation(self, url: str, timeout: int = 5) -> Tuple[bool, Dict[str, Any]]:
        """Enhanced URL validation with content type checking and metadata extraction"""
        try:
            # Basic URL format validation
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return False, {'error': 'Invalid URL format'}
            
            # Send HEAD request first (faster)
            response = requests.head(url, timeout=timeout, allow_redirects=True,
                                   headers={'User-Agent': 'Mozilla/5.0 Research Bot'})
            
            if response.status_code == 200:
                content_type = response.headers.get('content-type', '').lower()
                content_length = response.headers.get('content-length', 0)
                
                # Check if it's a webpage (not PDF/image/etc)
                if 'text/html' in content_type:
                    return True, {
                        'content_type': content_type,
                        'content_length': content_length,
                        'final_url': response.url,
                        'status_code': response.status_code
                    }
                else:
                    return False, {'error': f'Non-HTML content: {content_type}'}
            else:
                return False, {'error': f'HTTP {response.status_code}'}
                
        except requests.exceptions.Timeout:
            return False, {'error': 'Timeout'}
        except requests.exceptions.ConnectionError:
            return False, {'error': 'Connection failed'}
        except Exception as e:
            return False, {'error': str(e)}
    
    def _score_source_quality(self, source: Dict[str, Any]) -> int:
        """Score source quality based on domain, content, and other factors"""
        score = 50  # Base score
        
        url = source.get('url', '')
        domain = urlparse(url).netloc.lower().replace('www.', '')
        
        # Domain reputation scoring
        if domain in self.trusted_domains:
            score = self.trusted_domains[domain]
        elif any(trusted in domain for trusted in ['gov.', '.gov', 'edu.', '.edu']):
            score += 30
        elif any(news in domain for news in ['bbc', 'reuters', 'ap.', 'kompas', 'detik']):
            score += 20
        elif any(bad in domain for bad in ['blogspot', 'wordpress.com', 'medium.com']):
            score -= 15
        
        # Content quality indicators
        title = source.get('title', '').lower()
        content = source.get('content', '').lower()
        
        # Positive indicators
        if any(word in title or word in content for word in ['study', 'research', 'data', 'official']):
            score += 10
        if any(word in title or word in content for word in ['expert', 'professor', 'dr.', 'phd']):
            score += 8
        if len(content) > 200:  # Substantial content
            score += 5
        
        # Negative indicators
        if any(word in title or word in content for word in ['rumor', 'gossip', 'unconfirmed', 'allegedly']):
            score -= 10
        if any(word in title or word in content for word in ['clickbait', '!!!', 'shocking']):
            score -= 5
        
        return max(0, min(100, score))
    
    def _detect_domain_expertise(self, query: str) -> str:
        """Detect domain expertise required for the query"""
        query_lower = query.lower()
        
        # Medical/Health
        if any(term in query_lower for term in ['covid', 'vaccine', 'health', 'medical', 'disease', 'virus', 'obat', 'penyakit']):
            return 'medical'
        
        # Economic/Financial
        elif any(term in query_lower for term in ['ekonomi', 'inflation', 'currency', 'bank', 'investasi', 'crypto', 'bitcoin']):
            return 'economic'
        
        # Political
        elif any(term in query_lower for term in ['politik', 'government', 'election', 'policy', 'parliament', 'president']):
            return 'political'
        
        # Technology
        elif any(term in query_lower for term in ['technology', 'ai', '5g', 'internet', 'software', 'teknologi']):
            return 'technology'
        
        # Climate/Environment
        elif any(term in query_lower for term in ['climate', 'environment', 'global warming', 'pollution', 'iklim']):
            return 'environmental'
        
        # Science
        elif any(term in query_lower for term in ['science', 'research', 'study', 'experiment', 'ilmiah']):
            return 'scientific'
        
        else:
            return 'general'
    
    def _generate_search_variations(self, query: str, variations_count: int, domain: str) -> List[str]:
        """Generate search query variations based on domain expertise"""
        variations = [query]  # Original query
        
        if variations_count <= 1:
            return variations
        
        # Domain-specific search enhancements
        domain_prefixes = {
            'medical': ['medical evidence', 'clinical study', 'health research'],
            'economic': ['economic data', 'financial analysis', 'market research'],
            'political': ['government report', 'official statement', 'policy analysis'],
            'technology': ['technical specification', 'research paper', 'expert analysis'],
            'environmental': ['scientific study', 'environmental data', 'climate research'],
            'scientific': ['peer reviewed', 'research study', 'scientific evidence'],
            'general': ['verified information', 'official source', 'fact check']
        }
        
        prefixes = domain_prefixes.get(domain, domain_prefixes['general'])
        
        # Add domain-specific variations
        for i, prefix in enumerate(prefixes[:variations_count-1], 1):
            if i < variations_count:
                variations.append(f'"{prefix}" {query}')
        
        # Add factual verification variations if we have room
        if len(variations) < variations_count:
            variations.extend([
                f'"{query}" facts verification',
                f'"{query}" evidence research',
                f'"{query}" official information'
            ][:variations_count - len(variations)])
        
        return variations[:variations_count]
    
    def _execute_parallel_search(self, queries: List[str], max_sources_per_query: int) -> List[Dict[str, Any]]:
        """Execute multiple searches in parallel for better performance"""
        all_results = []
        
        def single_search(query):
            try:
                # Primary search with Tavily
                search_results = self.search_tool.invoke({"query": query})
                
                # Validate URLs and score sources
                validated_results = []
                for result in search_results:
                    if isinstance(result, dict):
                        url = result.get('url', '')
                        is_valid, metadata = self._enhanced_url_validation(url)
                        
                        if is_valid:
                            # Add quality score
                            result['quality_score'] = self._score_source_quality(result)
                            result['validation_metadata'] = metadata
                            validated_results.append(result)
                        else:
                            print(f"❌ Invalid URL filtered: {url} ({metadata.get('error', 'Unknown error')})")
                
                return {
                    'query': query,
                    'results': validated_results,
                    'total_found': len(search_results),
                    'valid_count': len(validated_results)
                }
                
            except Exception as e:
                print(f"❌ Search error for '{query}': {e}")
                return {'query': query, 'results': [], 'error': str(e)}
        
        # Execute searches in parallel (limit to avoid rate limiting)
        with ThreadPoolExecutor(max_workers=min(3, len(queries))) as executor:
            future_to_query = {executor.submit(single_search, query): query for query in queries}
            
            for future in as_completed(future_to_query):
                result = future.result()
                all_results.append(result)
                
                # Add small delay to be respectful to APIs
                time.sleep(0.5)
        
        return all_results
    
    def _add_wikipedia_sources(self, query: str, max_sources: int = 3) -> List[Dict[str, Any]]:
        """Add high-quality Wikipedia sources as backup"""
        wikipedia_sources = []
        
        try:
            # Set language preference
            wikipedia.set_lang("en")  # English first for broader coverage
            
            # Search Wikipedia
            search_results = wikipedia.search(query, results=max_sources)
            
            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    # Create source entry
                    source = {
                        'title': page.title,
                        'url': page.url,
                        'content': page.summary[:800] if page.summary else "",
                        'source_type': 'wikipedia',
                        'quality_score': 80,  # Wikipedia gets good score
                        'domain_authority': 'high',
                        'validation_metadata': {'status_code': 200, 'content_type': 'text/html'}
                    }
                    
                    wikipedia_sources.append(source)
                    
                except Exception as page_error:
                    print(f"⚠️ Wikipedia page error for '{title}': {page_error}")
                    continue
            
            if wikipedia_sources:
                print(f"📚 Added {len(wikipedia_sources)} Wikipedia sources")
                
        except Exception as e:
            print(f"⚠️ Wikipedia search error: {e}")
        
        return wikipedia_sources
    
    def _execute_enhanced_data_collection(self, query: str, max_sources: int, 
                                         search_variations: int, deep_analysis: bool) -> Dict[str, Any]:
        """Execute enhanced data collection with parallel processing and quality scoring"""
        print(f"🔍 Enhanced search for: {query}")
        
        # Detect domain expertise
        domain = self._detect_domain_expertise(query)
        print(f"🎯 Domain detected: {domain}")
        
        # Generate search variations
        search_queries = self._generate_search_variations(query, search_variations, domain)
        print(f"🔄 Search variations: {len(search_queries)}")
        
        # Execute parallel searches
        search_results = self._execute_parallel_search(search_queries, max_sources)
        
        # Collect and deduplicate sources
        all_sources = []
        seen_urls = set()
        total_found = 0
        total_invalid = 0
        
        for search_result in search_results:
            total_found += search_result.get('total_found', 0)
            
            for source in search_result.get('results', []):
                url = source.get('url', '')
                if url not in seen_urls:
                    seen_urls.add(url)
                    all_sources.append(source)
        
        # Calculate invalid URLs
        total_invalid = total_found - len(all_sources)
        
        # Sort by quality score and limit
        all_sources.sort(key=lambda x: x.get('quality_score', 0), reverse=True)
        limited_sources = all_sources[:max_sources]
        
        # Add Wikipedia backup sources if needed
        wikipedia_sources = []
        if len(limited_sources) < max_sources // 2:  # If we have few sources
            needed = min(3, max_sources - len(limited_sources))
            wikipedia_sources = self._add_wikipedia_sources(query, needed)
            limited_sources.extend(wikipedia_sources)
        
        return {
            'query': query,
            'domain': domain,
            'search_variations': search_variations,
            'sources_count': len(limited_sources),
            'total_found': total_found,
            'invalid_urls_filtered': total_invalid,
            'wikipedia_sources_added': len(wikipedia_sources),
            'average_quality_score': sum(s.get('quality_score', 0) for s in limited_sources) / len(limited_sources) if limited_sources else 0,
            'raw_search_results': limited_sources,
            'quality_distribution': self._analyze_quality_distribution(limited_sources)
        }
    
    def _analyze_quality_distribution(self, sources: List[Dict[str, Any]]) -> Dict[str, int]:
        """Analyze quality distribution of sources"""
        distribution = {'high': 0, 'medium': 0, 'low': 0}
        
        for source in sources:
            score = source.get('quality_score', 50)
            if score >= 80:
                distribution['high'] += 1
            elif score >= 60:
                distribution['medium'] += 1
            else:
                distribution['low'] += 1
        
        return distribution
    
    def collect_data(self, research_queries, claim: str = "", investigation_mode: str = "Standar") -> Dict[str, Any]:
        """
        Enhanced data collection with multi-source providers and quality scoring
        
        Args:
            research_queries: List of queries to research
            claim: Original claim being fact-checked
            investigation_mode: "Cepat", "Standar", "Mendalam", or "Otomatis"
        """
        try:
            print(f"🚀 Enhanced Research Agent v2.0 starting data collection...")
            
            # Handle flexible input types
            if isinstance(research_queries, str):
                research_queries = [research_queries]
            elif isinstance(research_queries, dict):
                if 'claim' in research_queries:
                    research_queries = [research_queries['claim']]
                else:
                    research_queries = [str(research_queries)]
            elif not isinstance(research_queries, list):
                research_queries = [str(research_queries)]
            
            # Clean and validate queries
            valid_queries = []
            for q in research_queries:
                if q:
                    query_str = str(q).strip() if not isinstance(q, dict) else str(q.get('claim', q)).strip()
                    if query_str and len(query_str) > 2:
                        valid_queries.append(query_str)
            
            research_queries = valid_queries if valid_queries else [claim] if claim else ["general information"]
            
            # Configure investigation mode parameters with enhanced settings
            mode_configs = {
                "Cepat": {
                    'max_sources': 8,
                    'search_variations': 1,
                    'deep_analysis': False,
                    'parallel_limit': 2
                },
                "Standar": {
                    'max_sources': 15,
                    'search_variations': 2,
                    'deep_analysis': False,
                    'parallel_limit': 3
                },
                "Mendalam": {
                    'max_sources': 25,
                    'search_variations': 3,
                    'deep_analysis': True,
                    'parallel_limit': 4
                }
            }
            
            config = mode_configs.get(investigation_mode, mode_configs["Standar"])
            
            print(f"⚙️ Enhanced Mode: {investigation_mode}")
            print(f"📊 Config: {config['max_sources']} sources, {config['search_variations']} variations per query")
            
            # Execute enhanced data collection
            all_data_collections = []
            total_sources = 0
            total_invalid = 0
            total_wikipedia = 0
            overall_quality = 0
            
            for query in research_queries:
                print(f"\n🔍 Processing query: {query[:60]}...")
                
                data_collection = self._execute_enhanced_data_collection(
                    query, 
                    config['max_sources'],
                    config['search_variations'],
                    config['deep_analysis']
                )
                
                all_data_collections.append(data_collection)
                total_sources += data_collection.get('sources_count', 0)
                total_invalid += data_collection.get('invalid_urls_filtered', 0)
                total_wikipedia += data_collection.get('wikipedia_sources_added', 0)
                overall_quality += data_collection.get('average_quality_score', 0)
            
            # Calculate overall metrics
            avg_quality = overall_quality / len(research_queries) if research_queries else 0
            
            # Enhanced comprehensive report
            comprehensive_report = self._generate_enhanced_report(all_data_collections, research_queries, investigation_mode)
            
            print(f"\n✅ Enhanced data collection completed:")
            print(f"   📊 Total sources: {total_sources}")
            print(f"   ❌ Invalid URLs filtered: {total_invalid}")  
            print(f"   📚 Wikipedia sources added: {total_wikipedia}")
            print(f"   ⭐ Average quality score: {avg_quality:.1f}")
            
            return {
                "status": "completed",
                "agent": "enhanced_research_agent_v2",
                "investigation_mode": investigation_mode,
                "total_sources": total_sources,
                "total_queries": len(research_queries),
                "invalid_urls_filtered": total_invalid,
                "wikipedia_sources_added": total_wikipedia,
                "average_quality_score": avg_quality,
                "data_collections": all_data_collections,
                "results": {
                    "queries_executed": len(research_queries),
                    "total_sources_found": total_sources,
                    "valid_sources": total_sources - total_invalid,
                    "invalid_urls_filtered": total_invalid,
                    "wikipedia_backup_sources": total_wikipedia,
                    "source_quality_avg": avg_quality,
                    "collected_data": self._extract_all_sources(all_data_collections),
                    "data_collections": all_data_collections,
                    "provider_performance": {},
                    "enhanced_comprehensive_report": comprehensive_report,
                    "collection_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "version": "2.0_enhanced"
                },
                "confidence": self._calculate_enhanced_confidence(total_sources, len(research_queries), avg_quality)
            }
            
        except Exception as e:
            print(f"❌ Enhanced Research Agent Error: {str(e)}")
            return {
                "status": "error",
                "agent": "enhanced_research_agent_v2",
                "error": str(e),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
    
    def _extract_all_sources(self, data_collections: List[Dict]) -> List[Dict]:
        """Extract all sources from data collections for credibility analysis"""
        all_sources = []
        for collection in data_collections:
            search_results = collection.get('raw_search_results', [])
            all_sources.extend(search_results)
        return all_sources
    
    def _generate_enhanced_report(self, data_collections: List[Dict], queries: List[str], mode: str) -> str:
        """Generate enhanced comprehensive report with quality metrics"""
        
        total_sources = sum(dc.get('sources_count', 0) for dc in data_collections)
        total_quality = sum(dc.get('average_quality_score', 0) for dc in data_collections)
        avg_quality = total_quality / len(data_collections) if data_collections else 0
        
        # Quality assessment
        quality_level = "High" if avg_quality >= 80 else "Medium" if avg_quality >= 60 else "Low"
        
        report_lines = [
            f"Enhanced Research Report - Investigation Mode: {mode}",
            f"=" * 60,
            f"Queries Processed: {len(queries)}",
            f"Total Sources Collected: {total_sources}",
            f"Average Source Quality: {avg_quality:.1f}/100 ({quality_level})",
            "",
            "Quality Distribution:"
        ]
        
        # Add quality distribution summary
        high_quality = sum(1 for dc in data_collections for s in dc.get('raw_search_results', []) if s.get('quality_score', 0) >= 80)
        medium_quality = sum(1 for dc in data_collections for s in dc.get('raw_search_results', []) if 60 <= s.get('quality_score', 0) < 80)
        low_quality = total_sources - high_quality - medium_quality
        
        report_lines.extend([
            f"- High Quality (80-100): {high_quality} sources",
            f"- Medium Quality (60-79): {medium_quality} sources",
            f"- Low Quality (0-59): {low_quality} sources",
            "",
            "Domain Analysis:"
        ])
        
        # Add domain analysis
        domains = {}
        for dc in data_collections:
            domain = dc.get('domain', 'general')
            domains[domain] = domains.get(domain, 0) + 1
        
        for domain, count in domains.items():
            report_lines.append(f"- {domain.title()}: {count} queries")
        
        report_lines.extend([
            "",
            "Source Types:",
            f"- Web sources: {total_sources - sum(dc.get('wikipedia_sources_added', 0) for dc in data_collections)}",
            f"- Wikipedia sources: {sum(dc.get('wikipedia_sources_added', 0) for dc in data_collections)}",
            "",
            "Collection completed successfully with enhanced validation and quality scoring."
        ])
        
        return "\n".join(report_lines)
    
    def _calculate_enhanced_confidence(self, total_sources: int, num_queries: int, avg_quality: float) -> float:
        """Calculate enhanced confidence score based on sources, queries, and quality"""
        
        if total_sources == 0:
            return 0.0
        
        # Base confidence from source coverage
        sources_per_query = total_sources / num_queries if num_queries > 0 else 0
        coverage_score = min(100, sources_per_query * 10)  # 10 points per source per query, max 100
        
        # Quality adjustment (quality score is 0-100)
        quality_factor = avg_quality / 100.0
        
        # Combine coverage and quality
        confidence = (coverage_score * 0.6) + (avg_quality * 0.4)
        
        return min(100.0, max(0.0, confidence))
