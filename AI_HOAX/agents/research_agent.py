# agents/research_agent.py
"""
Research Agent - Field Reporter for data collection only
"""

import os
from datetime import datetime
from typing import Any, Dict, List
from urllib.parse import urlparse

import requests
import wikipedia
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from tools.custom_tools import get_all_tools


class ResearchAgent:
    """
    Research Agent - Field Reporter whose sole mission is DATA COLLECTION.
    This agent does NOT analyze or interpret - only gathers raw information.
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.1,  # Lower temperature for more factual, consistent output
            model_name="gemma2-9b-it",  # Use working model
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        self.search_tool = TavilySearchResults(
            max_results=8,  # Increased for comprehensive data collection
            api_key=os.getenv("TAVILY_API_KEY")
        )
        
        # Initialize all custom tools
        self.all_tools = get_all_tools()
        self.tools_dict = {tool.name: tool for tool in self.all_tools}
        
        # Data collection prompt - focused on gathering, not analyzing
        self.data_collection_prompt = ChatPromptTemplate.from_template("""
        You are the Research Agent, a Field Reporter whose sole mission is DATA COLLECTION. You are NOT an analyst - you only gather raw information.

        CORE FUNCTIONS:
        - Receive specific research queries from Project Manager
        - Use available tools (Tavily Search, Wikipedia, Calculator, URL Validator, Language Detector) to collect information
        - Gather comprehensive raw data from multiple sources
        - Present findings without interpretation or conclusions

        RESEARCH PROTOCOL:
        1. Execute searches using exact keywords from assigned queries
        2. Use multiple tools for comprehensive data collection:
        - enhanced_search: Primary web search with credibility filtering
        - wikipedia_search: Reference information and background context
        - calculator: Verify numerical claims and statistics
        - url_validator_enhanced: Validate source credibility
        - language_detector: Analyze text language and cultural context
        3. Collect information from diverse source types:
        - Academic journals and research papers
        - Government websites and official statements
        - Reputable news organizations
        - Expert interviews or statements
        - Statistical databases
        - Historical records when relevant

        DATA COLLECTION STANDARDS:
        - Minimum 5 sources per query when possible
        - Include direct quotes with proper attribution
        - Note publication dates and author credentials
        - Capture contradictory information if found
        - Record exact URLs and access dates

        RESEARCH QUERIES TO EXECUTE: {research_queries}
        SEARCH RESULTS AVAILABLE: {search_results}

        Please provide your data collection in this EXACT format:

        **QUERY**: [Original research question]
        **SOURCES FOUND**: [Number]
        **RAW DATA COLLECTION**:
        • Source 1: [URL] - [Publication] - [Date] - [Key excerpt/data with quotes]
        • Source 2: [URL] - [Publication] - [Date] - [Key excerpt/data with quotes]
        • Source 3: [URL] - [Publication] - [Date] - [Key excerpt/data with quotes]
        • [Continue for all sources]
        **ADDITIONAL NOTES**: [Any search limitations or issues encountered]

        IMPORTANT: Do NOT analyze, interpret, or conclude. Your job is pure data gathering. Let other agents handle analysis.
        """)
    
    def _validate_url(self, url: str) -> bool:
        """Validate if URL is accessible"""
        try:
            # Parse URL
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return False
            
            # Make HEAD request to check if URL exists
            response = requests.head(url, timeout=5, allow_redirects=True)
            return response.status_code == 200
        except Exception:
            return False
    
    def _filter_valid_sources(self, sources: List[Dict]) -> List[Dict]:
        """Filter sources with valid URLs"""
        valid_sources = []
        for source in sources:
            url = source.get('url', '')
            if url and self._validate_url(url):
                valid_sources.append(source)
            else:
                print(f"❌ Dead link filtered: {url}")
        
        return valid_sources
    
    def _backup_search(self, query: str) -> List[Dict]:
        """Backup search using Wikipedia"""
        backup_sources = []
        
        try:
            # Use Wikipedia as backup
            wikipedia.set_lang("id")  # Indonesian
            
            try:
                # Search Wikipedia
                search_results = wikipedia.search(query, results=3)
                for title in search_results:
                    try:
                        page = wikipedia.page(title)
                        backup_sources.append({
                            'title': page.title,
                            'url': page.url,
                            'content': str(page.summary)[:500] if page.summary else "",
                            'source_type': 'wikipedia',
                            'reliability': 'high'
                        })
                    except Exception:
                        continue
            except Exception:
                pass
        
        except ImportError:
            print("⚠️ Wikipedia package not installed, skipping backup search")
        
        return backup_sources
    
    def collect_data(self, research_queries, claim: str = "", investigation_mode: str = "Standar") -> Dict[str, Any]:
        """
        Primary method for data collection based on research queries from Project Manager
        Enhanced with flexible input handling, investigation mode support, and better error handling
        
        Args:
            research_queries: List of queries to research
            claim: Original claim being fact-checked
            investigation_mode: "Cepat", "Standar", or "Mendalam"
        """
        try:
            # Handle flexible input types
            if isinstance(research_queries, str):
                research_queries = [research_queries]
            elif isinstance(research_queries, dict):
                # Handle dict input (extract claim if it's a dict with claim key)
                if 'claim' in research_queries:
                    research_queries = [research_queries['claim']]
                else:
                    research_queries = [str(research_queries)]
            elif not isinstance(research_queries, list):
                research_queries = [str(research_queries)]
            
            # Ensure we have valid queries and convert any remaining dicts to strings
            valid_queries = []
            for q in research_queries:
                if q:
                    if isinstance(q, dict):
                        if 'claim' in q:
                            valid_queries.append(str(q['claim']).strip())
                        else:
                            valid_queries.append(str(q).strip())
                    else:
                        query_str = str(q).strip()
                        if query_str:
                            valid_queries.append(query_str)
            
            research_queries = valid_queries if valid_queries else [claim] if claim else ["general search"]
            
            # Configure investigation mode parameters
            if investigation_mode == "Cepat":
                max_sources = 5
                search_variations = 1  # Single search per query
                deep_analysis = False
                print(f"🚀 Research Agent: Quick mode - {len(research_queries)} queries, max {max_sources} sources each")
            elif investigation_mode == "Mendalam":
                max_sources = 20
                search_variations = 3  # Multiple search approaches per query
                deep_analysis = True
                print(f"� Research Agent: Deep mode - {len(research_queries)} queries, max {max_sources} sources each with enhanced variations")
            else:  # Standar
                max_sources = 12
                search_variations = 2  # Standard search variations
                deep_analysis = False
                print(f"⚖️ Research Agent: Standard mode - {len(research_queries)} queries, max {max_sources} sources each")
            
            print(f"�🔍 Research Agent: Processing {len(research_queries)} queries in {investigation_mode} mode")
            
            # Execute data collection for each query
            all_data_collections = []
            total_sources = 0
            total_dead_links = 0
            total_backup_sources = 0
            
            for query in research_queries:
                # Input validation for query
                if not query or not isinstance(query, str):
                    query = str(query) if query else "Unknown query"
                
                print(f"🔍 Researching: {query[:50]}...")
                data_collection = self._execute_data_collection(query, max_sources, search_variations, deep_analysis)
                all_data_collections.append(data_collection)
                total_sources += data_collection.get('sources_count', 0)
                total_dead_links += data_collection.get('dead_links_filtered', 0)
                total_backup_sources += data_collection.get('backup_sources_added', 0)
            
            # Compile comprehensive data report
            report = self._compile_data_report(all_data_collections, research_queries)
            
            return {
                "status": "completed",
                "agent": "research_agent",
                "data_type": "raw_information_collection",
                "total_sources": total_sources,
                "total_queries": len(research_queries),
                "dead_links_filtered": total_dead_links,
                "backup_sources_added": total_backup_sources,
                "data_collections": all_data_collections,
                "results": {
                    "queries_executed": len(research_queries),
                    "total_sources_found": total_sources,
                    "dead_links_filtered": total_dead_links,
                    "backup_sources_added": total_backup_sources,
                    "data_collections": all_data_collections,
                    "comprehensive_report": report,
                    "collection_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                },
                "confidence": self._calculate_data_coverage(total_sources, len(research_queries))
            }
            
        except Exception as e:
            print(f"❌ Research Agent Error: {str(e)}")
            return {
                "status": "error",
                "agent": "research_agent",
                "error": str(e),
                "results": None
            }
    
    def _execute_data_collection(self, query: str, max_sources: int = 12, search_variations: int = 2, deep_analysis: bool = False) -> Dict[str, Any]:
        """
        Execute data collection for a single research query with configurable parameters
        
        Args:
            query: The search query
            max_sources: Maximum number of sources to collect
            search_variations: Number of search variations to try
            deep_analysis: Whether to perform deep analysis
        """
        try:
            # 1. Create search variations based on investigation mode
            search_queries = [query]
            
            if search_variations >= 2:
                search_queries.extend([
                    f"fact check {query}",
                    f"evidence {query}"
                ])
            
            if search_variations >= 3 and deep_analysis:
                search_queries.extend([
                    f"research study {query}",
                    f"scientific analysis {query}"
                ])
            
            # 2. Perform searches with source limit
            all_results = []
            total_validation_stats = {"dead_links": 0, "backup_sources": 0}
            
            sources_per_query = max(max_sources // len(search_queries), 2)
            
            for search_query in search_queries:
                search_results, validation_stats = self._perform_comprehensive_search_with_stats(search_query, sources_per_query)
                all_results.extend(search_results)
                
                total_validation_stats["dead_links"] += validation_stats.get("dead_links", 0)
                total_validation_stats["backup_sources"] += validation_stats.get("backup_sources", 0)
                
                # Break if we have enough sources
                if len(all_results) >= max_sources:
                    all_results = all_results[:max_sources]
                    break
            
            # Use the aggregated results
            search_results = all_results
            validation_stats = total_validation_stats
            
            # 3. Structure raw data without analysis
            raw_data = self._structure_raw_data(query, search_results)
            
            # 3. Generate data collection report using LLM (for formatting only)
            formatted_report = self._format_data_collection(query, search_results)
            
            return {
                "query": query,
                "sources_count": len(search_results),
                "dead_links_filtered": validation_stats.get("dead_links", 0),
                "backup_sources_added": validation_stats.get("backup_sources", 0),
                "raw_search_results": search_results,
                "structured_data": raw_data,
                "formatted_report": formatted_report,
                "search_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            return {
                "query": query,
                "sources_count": 0,
                "error": str(e),
                "search_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
    
    def _perform_comprehensive_search_with_stats(self, query: str, max_results: int = 8) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
        """
        Perform comprehensive search with validation statistics
        """
        try:
            # Update search tool configuration for this query
            self.search_tool.max_results = max_results
            
            # Primary search using Tavily
            results = self.search_tool.invoke({"query": query})
            
            # Ensure we have a list
            if not isinstance(results, list):
                results = []
            
            original_count = len(results)
            print(f"📥 Found {original_count} raw sources")
            
            # Validate URLs and filter dead links
            print("🔗 Validating URLs...")
            valid_results = self._filter_valid_sources(results)
            dead_links_count = original_count - len(valid_results)
            
            if dead_links_count > 0:
                print(f"🚫 Filtered {dead_links_count} dead links")
            
            # Add backup sources if too few valid sources
            backup_count = 0
            if len(valid_results) < 3:
                print("🆘 Adding backup sources from Wikipedia...")
                backup_sources = self._backup_search(query)
                backup_count = len(backup_sources)
                valid_results.extend(backup_sources)
                print(f"📚 Added {backup_count} Wikipedia sources")
            
            # Add metadata for each result
            enhanced_results = []
            for result in valid_results:
                enhanced_result = {
                    'title': result.get('title', 'No title'),
                    'url': result.get('url', ''),
                    'content': result.get('content', ''),
                    'source_type': result.get('source_type', 'web'),
                    'reliability': result.get('reliability', 'medium'),
                    'access_date': datetime.now().strftime('%Y-%m-%d'),
                    'published_date': result.get('published_date', 'Unknown')
                }
                enhanced_results.append(enhanced_result)
            
            validation_stats = {
                "dead_links": dead_links_count,
                "backup_sources": backup_count,
                "original_sources": original_count,
                "valid_sources": len(enhanced_results)
            }
            
            return enhanced_results, validation_stats
            
        except Exception as e:
            print(f"❌ Search error: {str(e)}")
            return [], {"dead_links": 0, "backup_sources": 0, "original_sources": 0, "valid_sources": 0}

    def _perform_comprehensive_search(self, query: str) -> List[Dict[str, Any]]:
        """
        Perform comprehensive search using available tools with URL validation
        """
        try:
            # Primary search using Tavily
            results = self.search_tool.invoke({"query": query})
            
            # Ensure we have a list
            if not isinstance(results, list):
                results = []
            
            print(f"📥 Found {len(results)} raw sources")
            
            # Validate URLs and filter dead links
            print("🔗 Validating URLs...")
            valid_results = self._filter_valid_sources(results)
            dead_links_count = len(results) - len(valid_results)
            
            if dead_links_count > 0:
                print(f"🚫 Filtered {dead_links_count} dead links")
            
            # Add backup sources if too few valid sources
            if len(valid_results) < 3:
                print("🆘 Adding backup sources from Wikipedia...")
                backup_sources = self._backup_search(query)
                valid_results.extend(backup_sources)
                print(f"📚 Added {len(backup_sources)} Wikipedia sources")
            
            # Add metadata for each result
            enhanced_results = []
            for result in valid_results:
                enhanced_result = {
                    "url": result.get("url", ""),
                    "title": result.get("title", ""),
                    "content": result.get("content", ""),
                    "published_date": result.get("published_date", "Unknown"),
                    "source_type": self._identify_source_type(result.get("url", "")),
                    "access_date": datetime.now().strftime("%Y-%m-%d"),
                    "relevance_score": result.get("score", 0.0)
                }
                enhanced_results.append(enhanced_result)
            
            return enhanced_results
            
        except Exception as e:
            print(f"Search error for query '{query}': {e}")
            return []
    
    def _identify_source_type(self, url: str) -> str:
        """
        Identify the type of source based on URL
        """
        url_lower = url.lower()
        
        if any(domain in url_lower for domain in ['.gov', '.mil']):
            return "Government Official"
        elif any(domain in url_lower for domain in ['.edu', '.ac.', 'scholar.google']):
            return "Academic/Educational"
        elif any(domain in url_lower for domain in ['reuters.com', 'ap.org', 'bbc.com', 'cnn.com']):
            return "Major News Organization"
        elif any(domain in url_lower for domain in ['who.int', 'unesco.org', 'un.org']):
            return "International Organization"
        elif any(domain in url_lower for domain in ['pubmed', 'nature.com', 'science.org']):
            return "Scientific Journal"
        elif 'wikipedia' in url_lower:
            return "Encyclopedia/Reference"
        else:
            return "General Web Source"
    
    def _structure_raw_data(self, query: str, search_results: List[Dict]) -> Dict[str, Any]:
        """
        Structure raw data without interpretation
        """
        sources_by_type = {}
        direct_quotes = []
        urls_collected = []
        
        for result in search_results:
            source_type = result.get('source_type', 'Unknown')
            if source_type not in sources_by_type:
                sources_by_type[source_type] = []
            
            source_data = {
                "url": result.get('url'),
                "title": result.get('title'),
                "publication_date": result.get('published_date'),
                "access_date": result.get('access_date'),
                "content_excerpt": str(result.get('content', ''))[:500] + "..." if len(str(result.get('content', ''))) > 500 else str(result.get('content', ''))
            }
            
            sources_by_type[source_type].append(source_data)
            urls_collected.append(result.get('url'))
            
            # Extract potential quotes (sentences with quotation marks)
            content = result.get('content', '')
            if '"' in content:
                quotes = [s.strip() for s in content.split('"') if len(s.strip()) > 20]
                direct_quotes.extend(quotes[:2])  # Limit quotes per source
        
        return {
            "query_executed": query,
            "sources_by_type": sources_by_type,
            "total_sources": len(search_results),
            "urls_collected": urls_collected,
            "direct_quotes_found": direct_quotes[:10],  # Limit total quotes
            "data_collection_completeness": len(search_results) >= 3
        }
    
    def _format_data_collection(self, query: str, search_results: List[Dict]) -> str:
        """
        Format data collection using LLM for proper presentation
        """
        try:
            response = self.llm.invoke(
                self.data_collection_prompt.format(
                    research_queries=[query],
                    search_results=search_results
                )
            )
            return response.content
            
        except Exception as e:
            # Fallback formatting
            return self._create_fallback_report(query, search_results)
    
    def _create_fallback_report(self, query: str, search_results: List[Dict]) -> str:
        """
        Create fallback report when LLM formatting fails
        """
        report = f"**QUERY**: {query}\n"
        report += f"**SOURCES FOUND**: {len(search_results)}\n"
        report += "**RAW DATA COLLECTION**:\n"
        
        for i, result in enumerate(search_results, 1):
            report += f"• Source {i}: {result.get('url', 'N/A')} - "
            report += f"{result.get('source_type', 'Unknown')} - "
            report += f"{result.get('published_date', 'Unknown Date')} - "
            report += f"{result.get('content', '')[:200]}...\n"
        
        report += "**ADDITIONAL NOTES**: Data collected via automated search tools\n"
        return report
    
    def _compile_data_report(self, all_collections: List[Dict], queries: List[str]) -> str:
        """
        Compile comprehensive data report from all collections
        """
        report = "=== COMPREHENSIVE DATA COLLECTION REPORT ===\n\n"
        
        for i, collection in enumerate(all_collections):
            report += f"RESEARCH QUERY {i+1}: {collection.get('query', 'Unknown')}\n"
            report += f"Sources Found: {collection.get('sources_count', 0)}\n"
            report += collection.get('formatted_report', 'No data collected')
            report += "\n" + "="*50 + "\n\n"
        
        # Summary statistics
        total_sources = sum(c.get('sources_count', 0) for c in all_collections)
        report += f"COLLECTION SUMMARY:\n"
        report += f"- Total Queries Executed: {len(queries)}\n"
        report += f"- Total Sources Collected: {total_sources}\n"
        report += f"- Average Sources per Query: {total_sources/len(queries) if queries else 0:.1f}\n"
        
        return report
    
    def _calculate_data_coverage(self, total_sources: int, total_queries: int) -> float:
        """
        Calculate data coverage confidence based on sources collected
        """
        if total_queries == 0:
            return 0.0
        
        avg_sources_per_query = total_sources / total_queries
        
        # Confidence based on source coverage
        if avg_sources_per_query >= 5:
            return 0.9
        elif avg_sources_per_query >= 3:
            return 0.7
        elif avg_sources_per_query >= 2:
            return 0.5
        else:
            return 0.3
    
    # Legacy method for backward compatibility
    def research(self, claim: str, instructions: str = "") -> Dict[str, Any]:
        """
        Legacy research method - now redirects to new data collection approach
        """
        # Extract research queries from instructions or create default
        if instructions and "sub_questions" in instructions:
            try:
                # Try to extract queries from instructions
                import json
                if isinstance(instructions, str):
                    # Simple extraction of queries from string
                    queries = [claim]  # Default fallback
                else:
                    queries = instructions.get('sub_questions', [claim])
            except:
                queries = [claim]
        else:
            # Create basic research queries from claim
            queries = [
                f"Is this claim true: {claim}",
                f"Evidence for: {claim}",
                f"Research studies about: {claim}"
            ]
        
        # Use new data collection method
        result = self.collect_data(queries, claim)
        
        # Transform result to match legacy format for compatibility
        if result.get("status") == "completed":
            legacy_results = result["results"]
            legacy_results["search_results"] = []
            legacy_results["sources_found"] = result["results"]["total_sources_found"]
            
            # Extract search results from data collections
            for collection in result["results"]["data_collections"]:
                if "raw_search_results" in collection:
                    legacy_results["search_results"].extend(collection["raw_search_results"])
            
            # Create legacy analysis format
            legacy_results["analysis"] = result["results"]["comprehensive_report"]
            legacy_results["credibility_indicators"] = {
                "credible_sources": self._count_credible_sources(legacy_results["search_results"]),
                "total_sources": len(legacy_results["search_results"]),
                "credibility_ratio": self._calculate_legacy_credibility(legacy_results["search_results"])
            }
        
        return result
    
    def _count_credible_sources(self, search_results: List[Dict]) -> int:
        """
        Count credible sources for legacy compatibility
        """
        credible_types = ["Government Official", "Academic/Educational", "Major News Organization", "Scientific Journal"]
        return sum(1 for result in search_results 
                  if result.get('source_type', '') in credible_types)
    
    def _calculate_legacy_credibility(self, search_results: List[Dict]) -> float:
        """
        Calculate credibility ratio for legacy compatibility
        """
        if not search_results:
            return 0.0
        
        credible_count = self._count_credible_sources(search_results)
        return credible_count / len(search_results)
    
    # Remove old methods that are no longer needed
    def _search_information(self, claim: str) -> List[Dict[str, Any]]:
        """Deprecated - use _perform_comprehensive_search instead"""
        return self._perform_comprehensive_search(claim)
    
    def _analyze_results(self, claim: str, instructions: str, search_results: List[Dict]) -> str:
        """Deprecated - Research Agent no longer analyzes, only collects data"""
        return "Analysis moved to Credibility Analyst - Raw data collection only"
    
    def _assess_source_credibility(self, search_results: List[Dict]) -> Dict[str, int]:
        """Deprecated - Credibility assessment moved to Credibility Analyst"""
        return {
            "note": "Credibility assessment moved to Credibility Analyst",
            "raw_source_count": len(search_results)
        }
    
    def _calculate_confidence(self, search_results: List[Dict]) -> float:
        """Confidence now based on data coverage, not analysis"""
        return self._calculate_data_coverage(len(search_results), 1)
