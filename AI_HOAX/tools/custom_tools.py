# tools/custom_tools.py
"""
Custom tools untuk sistem multi-agent cek fakta
"""

import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests
from langchain.tools import BaseTool
from langchain_community.tools.tavily_search import TavilySearchResults


class EnhancedSearchTool(BaseTool):
    """
    Tool pencarian yang ditingkatkan dengan filter dan validasi
    """
    name: str = "enhanced_search"
    description: str = "Melakukan pencarian internet dengan filter kredibilitas dan validasi sumber"
    
    def _run(self, query: str, filter_credible: bool = True) -> List[Dict[str, Any]]:
        """
        Menjalankan pencarian dengan filter kredibilitas
        """
        try:
            # Create Tavily search instance on demand
            tavily_search = TavilySearchResults(
                max_results=5,
                api_key=os.getenv("TAVILY_API_KEY")
            )
            
            # Pencarian dasar
            results = tavily_search.invoke({"query": query})
            
            # Credible domains
            credible_domains = [
                '.gov', '.edu', '.org', 'bbc.com', 'reuters.com', 'ap.org',
                'kompas.com', 'detik.com', 'tempo.co', 'liputan6.com'
            ]
            
            if filter_credible:
                # Filter hasil berdasarkan kredibilitas
                filtered_results = []
                for result in results:
                    url = result.get('url', '')
                    if any(domain in url for domain in credible_domains):
                        result['credibility_score'] = 'high'
                        filtered_results.append(result)
                    elif not any(suspicious in url for suspicious in ['blog', 'facebook', 'twitter']):
                        result['credibility_score'] = 'medium'
                        filtered_results.append(result)
                
                return filtered_results[:3]  # Ambil 3 hasil teratas
            
            return results
            
        except Exception as e:
            return [{
                'error': f"Search failed: {str(e)}",
                'query': query,
                'timestamp': datetime.now().isoformat()
            }]

class SimpleCalculatorTool(BaseTool):
    """
    Tool untuk melakukan perhitungan matematis sederhana
    """
    name: str = "calculator"
    description: str = "Melakukan perhitungan matematis untuk verifikasi angka dan statistik"
    
    def _run(self, expression: str) -> Dict[str, Any]:
        """
        Evaluasi expresi matematis dengan aman
        """
        try:
            # Basic safe evaluation - only allow numbers and basic operators
            expression = expression.strip()
            
            # Replace common text representations
            replacements = {
                ' x ': '*', ' X ': '*',
                ' times ': '*', ' kali ': '*',
                ' plus ': '+', ' tambah ': '+',
                ' minus ': '-', ' kurang ': '-',
                ' divided by ': '/', ' dibagi ': '/',
            }
            
            for old, new in replacements.items():
                expression = expression.replace(old, new)
            
            # Very basic safety check - only allow numbers, operators, parentheses
            allowed_chars = set('0123456789+-*/()., ')
            if not all(c in allowed_chars for c in expression):
                return {
                    "status": "error",
                    "expression": expression,
                    "error": "Invalid characters in expression"
                }
            
            # Simple evaluation
            result = eval(expression)
            
            return {
                "status": "success",
                "expression": expression,
                "result": result,
                "type": type(result).__name__,
                "formatted_result": f"{result:,.2f}" if isinstance(result, float) else f"{result:,}"
            }
                
        except Exception as e:
            return {
                "status": "error",
                "expression": expression,
                "error": str(e)
            }

# Function to get all available tools - ESSENTIAL FOR AGENTS
def get_all_tools() -> List[BaseTool]:
    """
    Mengembalikan semua tools yang tersedia
    """
    tools = []
    
    try:
        tools.append(EnhancedSearchTool())
    except Exception as e:
        print(f"Warning: Could not create EnhancedSearchTool: {e}")
    
    try:
        tools.append(SimpleCalculatorTool())
    except Exception as e:
        print(f"Warning: Could not create SimpleCalculatorTool: {e}")
    
    return tools

# Tool registry untuk akses mudah
TOOL_REGISTRY = {
    "enhanced_search": EnhancedSearchTool,
    "calculator": SimpleCalculatorTool
}

def get_tool_by_name(tool_name: str) -> Optional[BaseTool]:
    """
    Dapatkan tool berdasarkan nama
    """
    tool_class = TOOL_REGISTRY.get(tool_name)
    if tool_class:
        try:
            return tool_class()
        except Exception as e:
            print(f"Warning: Could not create tool {tool_name}: {e}")
            return None
    return None
