# agents/report_writer.py
"""
Report Writer - Article Writer specializing in clear, accessible fact-checking reports for Indonesian audiences
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


class ReportWriter:  # ← Make sure this is the correct class name
    """
    Report Writer Agent - Article Writer specializing in clear, accessible fact-checking reports for Indonesian audiences
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="gemma2-9b-it",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Indonesian report generation prompt (shortened to reduce context length)
        self.indonesian_report_prompt = ChatPromptTemplate.from_template("""
        Anda adalah Report Writer Agent yang menulis laporan fact-check dalam Bahasa Indonesia.

        KLAIM: {claim}
        HASIL ANALISIS: {credibility_results}
        DATA PENELITIAN: {research_results}

        Tulis laporan fact-check dalam format TEPAT ini:

        **KESIMPULAN:** [BENAR/SEBAGIAN BENAR/MENYESATKAN/SALAH/TIDAK DAPAT DIVERIFIKASI]

        **PENJELASAN:**
        [Jelaskan dalam Bahasa Indonesia yang jelas:]
        - Ringkasan klaim yang diperiksa
        - Temuan utama dari investigasi
        - Penjelasan mengapa kesimpulan tersebut diambil

        **SUMBER BUKTI:**
        - [Sumber 1: Nama publikasi - Judul - URL]
        - [Sumber 2: Nama publikasi - Judul - URL]

        Gunakan Bahasa Indonesia formal, objektif, dan mudah dipahami.
        """)
    
    def generate_report(self, claim: str, all_results: Dict[str, Any], confidence_threshold: int = 70) -> Dict[str, Any]:
        """
        Generate comprehensive Indonesian fact-checking report
        """
        try:
            # Ensure claim is a string and not None
            if claim is None:
                claim = "Tidak ada klaim yang diberikan"
            elif not isinstance(claim, str):
                claim = str(claim)
            
            # Extract data from previous agents
            credibility_results = all_results.get("credibility_analyst", {})
            research_results = all_results.get("research_agent", {})
            
            # Truncate input data to prevent context length issues
            truncated_credibility = self._truncate_data(credibility_results, max_chars=1500)
            truncated_research = self._truncate_data(research_results, max_chars=1500)
            
            # Safely truncate claim
            safe_claim = claim[:500] if len(claim) > 500 else claim
            
            # Generate the report
            response = self.llm.invoke(
                self.indonesian_report_prompt.format(
                    claim=safe_claim,
                    credibility_results=truncated_credibility,
                    research_results=truncated_research
                )
            )
            
            # Parse the response
            report_content = response.content
            
            # Extract verdict, explanation, and sources
            verdict = self._extract_verdict(report_content)
            explanation = self._extract_explanation(report_content)
            sources = self._extract_sources(report_content)
            
            # Calculate confidence score based on evidence quality
            confidence_score = self._calculate_confidence(credibility_results, sources)
            
            # Apply confidence threshold to modify verdict
            verdict_result = self._apply_confidence_threshold(verdict, confidence_score, confidence_threshold)
            
            return {
                "status": "completed",
                "report": {
                    "verdict": verdict_result["final_verdict"],
                    "original_verdict": verdict_result["original_verdict"],
                    "explanation": explanation,
                    "sources": sources,
                    "full_report": report_content,
                    "confidence_score": confidence_score,
                    "confidence_threshold": confidence_threshold,
                    "confidence_applied": verdict_result["confidence_applied"],
                    "language": "Indonesian",
                    "cultural_context": "Indonesian audience"
                },
                "metadata": {
                    "claim_analyzed": claim,
                    "evidence_sources": len(sources),
                    "report_length": len(report_content),
                    "writing_guidelines": "Bahasa Indonesia Baku"
                }
            }
            
        except Exception as e:
            print(f"Report Writer Error: {str(e)}")  # Debug logging
            return {
                "status": "error",
                "error": str(e),
                "fallback_report": self._create_fallback_report(claim if isinstance(claim, str) else "Unknown claim", all_results)
            }
    
    def _extract_verdict(self, content: str) -> str:
        """Extract verdict from Indonesian report"""
        patterns = [
            r'\*\*KESIMPULAN:\*\*\s*([^\n]+)',
            r'KESIMPULAN:\s*([^\n]+)',
            r'Kesimpulan:\s*([^\n]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                verdict = match.group(1).strip()
                # Standardize verdict categories
                if any(word in verdict.upper() for word in ['BENAR', 'TRUE']):
                    if 'SEBAGIAN' in verdict.upper():
                        return "SEBAGIAN BENAR"
                    else:
                        return "BENAR"
                elif any(word in verdict.upper() for word in ['SALAH', 'FALSE']):
                    return "SALAH"
                elif any(word in verdict.upper() for word in ['MENYESATKAN', 'MISLEADING']):
                    return "MENYESATKAN"
                elif any(word in verdict.upper() for word in ['TIDAK DAPAT', 'UNVERIFIABLE']):
                    return "TIDAK DAPAT DIVERIFIKASI"
                else:
                    return verdict
        
        return "TIDAK DAPAT DIVERIFIKASI"
    
    def _extract_explanation(self, content: str) -> str:
        """Extract explanation section from report"""
        patterns = [
            r'\*\*PENJELASAN:\*\*(.*?)(?=\*\*SUMBER|$)',
            r'PENJELASAN:(.*?)(?=SUMBER|$)',
            r'Penjelasan:(.*?)(?=Sumber|$)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # Fallback: return content after verdict
        verdict_end = content.find("KESIMPULAN:")
        if verdict_end != -1:
            remaining_content = content[verdict_end:].split('\n', 2)
            if len(remaining_content) > 2:
                return remaining_content[2].strip()
        
        return "Penjelasan tidak tersedia dalam format yang diharapkan."
    
    def _extract_sources(self, content: str) -> List[str]:
        """Extract sources from Indonesian report"""
        sources = []
        
        # Look for sources section
        patterns = [
            r'\*\*SUMBER BUKTI:\*\*(.*?)(?=\n\n|$)',
            r'SUMBER BUKTI:(.*?)(?=\n\n|$)',
            r'Sumber:(.*?)(?=\n\n|$)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                sources_text = match.group(1)
                # Extract individual sources (lines starting with -, *, or numbers)
                source_lines = re.findall(r'(?:^|\n)[\-\*\d\.]\s*(.+)', sources_text, re.MULTILINE)
                sources.extend([source.strip() for source in source_lines if source.strip()])
                break
        
        return sources
    
    def _truncate_data(self, data: Any, max_chars: int = 1500) -> str:
        """Truncate data to prevent context length issues"""
        if isinstance(data, dict):
            # Convert dict to summary string
            summary_parts = []
            
            # Extract key information
            if "status" in data:
                summary_parts.append(f"Status: {data['status']}")
            
            if "results" in data and isinstance(data["results"], dict):
                results = data["results"]
                for key, value in list(results.items())[:5]:  # Limit to 5 key items
                    if isinstance(value, (str, int, float)):
                        summary_parts.append(f"{key}: {str(value)[:100]}")
                    elif isinstance(value, list):
                        summary_parts.append(f"{key}: {len(value)} items")
            
            # Extract other important fields
            for key in ["total_sources", "evidence_strength", "overall_credibility", "analysis_summary"]:
                if key in data:
                    value = data[key]
                    if isinstance(value, str):
                        summary_parts.append(f"{key}: {value[:200]}")
                    else:
                        summary_parts.append(f"{key}: {str(value)}")
            
            summary = "; ".join(summary_parts)
            
        elif isinstance(data, str):
            summary = data
        else:
            summary = str(data)
        
        # Truncate to max_chars
        if len(summary) > max_chars:
            summary = summary[:max_chars] + "... [truncated]"
        
        return summary
    
    def _calculate_confidence(self, credibility_results: Dict[str, Any], sources: List[str]) -> int:
        """Calculate confidence score based on evidence quality"""
        base_score = 50  # Base confidence
        
        # Boost for credible sources
        if credibility_results.get("status") == "completed":
            results = credibility_results.get("results", {})
            credible_sources = results.get("credible_sources", [])
            evidence_strength = results.get("evidence_strength", "").lower()
            
            # Add points for credible sources
            base_score += min(len(credible_sources) * 10, 30)
            
            # Add points for evidence strength
            if evidence_strength == "strong":
                base_score += 20
            elif evidence_strength == "moderate":
                base_score += 10
        
        # Add points for number of sources cited
        base_score += min(len(sources) * 5, 15)
        
        # Ensure score is within bounds
        return max(0, min(100, base_score))
    
    def _apply_confidence_threshold(self, verdict: str, confidence: int, threshold: int = 70) -> Dict[str, str]:
        """
        Modify verdict based on confidence threshold
        """
        original_verdict = verdict
        
        if confidence < threshold:
            # Lower confidence - make verdict more cautious
            verdict_mapping = {
                "BENAR": "SEBAGIAN BENAR",
                "SALAH": "MENYESATKAN", 
                "SEBAGIAN BENAR": "TIDAK DAPAT DIVERIFIKASI",
                "MENYESATKAN": "TIDAK DAPAT DIVERIFIKASI"
            }
            verdict = verdict_mapping.get(verdict, "TIDAK DAPAT DIVERIFIKASI")
        
        return {
            "final_verdict": verdict,
            "original_verdict": original_verdict,
            "confidence_applied": confidence < threshold
        }
    
    def _create_fallback_report(self, claim: str, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Create fallback report when main generation fails"""
        return {
            "verdict": "TIDAK DAPAT DIVERIFIKASI",
            "explanation": f"Sistem tidak dapat menghasilkan laporan lengkap untuk klaim: '{claim}'. "
                         f"Hal ini mungkin disebabkan oleh keterbatasan data atau masalah teknis.",
            "sources": ["Laporan otomatis - verifikasi manual diperlukan"],
            "full_report": f"**KESIMPULAN:** TIDAK DAPAT DIVERIFIKASI\n\n"
                          f"**PENJELASAN:** Sistem mengalami kesulitan dalam memverifikasi klaim ini. "
                          f"Disarankan untuk melakukan verifikasi manual.\n\n"
                          f"**SUMBER BUKTI:** Tidak tersedia",
            "confidence_score": 0,
            "language": "Indonesian",
            "cultural_context": "Indonesian audience"
        }
    
    # Legacy method for backward compatibility
    def write_report(self, claim: str, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Legacy method - redirects to generate_report"""
        return self.generate_report(claim, all_results)