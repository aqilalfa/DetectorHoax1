# agents/enhanced_report_writer.py
"""
Enhanced Report Writer v2.0 - Advanced comprehensive reporting with multi-perspective synthesis
"""

from typing import Dict, Any, List, Optional, Tuple
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from datetime import datetime
import json
import os
import statistics

class EnhancedReportWriter:
    """
    Enhanced Report Writer v2.0 - Advanced synthesis and comprehensive reporting
    
    Key Improvements:
    - Multi-perspective evidence synthesis
    - Advanced uncertainty quantification
    - Comprehensive confidence analysis
    - Bias-aware reporting
    - Enhanced verdict reasoning
    - Actionable recommendations
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.05,  # Very low for consistent reporting
            model_name="gemma2-9b-it",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Enhanced verdict criteria with nuanced assessment
        self.enhanced_verdict_criteria = {
            'BENAR': {
                'confidence_threshold': 85,
                'evidence_requirements': ['multiple_credible_sources', 'expert_consensus', 'official_confirmation'],
                'bias_tolerance': 10,
                'consistency_requirement': 90
            },
            'SEBAGIAN_BENAR': {
                'confidence_threshold': 70,
                'evidence_requirements': ['mixed_evidence', 'partial_confirmation', 'context_dependent'],
                'bias_tolerance': 15,
                'consistency_requirement': 70
            },
            'MENYESATKAN': {
                'confidence_threshold': 75,
                'evidence_requirements': ['misleading_context', 'selective_information', 'biased_presentation'],
                'bias_tolerance': 20,
                'consistency_requirement': 60
            },
            'SALAH': {
                'confidence_threshold': 85,
                'evidence_requirements': ['contradicting_evidence', 'expert_refutation', 'factual_errors'],
                'bias_tolerance': 10,
                'consistency_requirement': 90
            },
            'TIDAK_DAPAT_DIVERIFIKASI': {
                'confidence_threshold': 50,
                'evidence_requirements': ['insufficient_evidence', 'contradictory_sources', 'unclear_claims'],
                'bias_tolerance': 30,
                'consistency_requirement': 40,
                'detailed_explanation_required': True,
                'specific_reasons_required': True,
                'improvement_suggestions_required': True
            }
        }
        
        # Enhanced reporting prompt with multi-perspective synthesis
        self.enhanced_reporting_prompt = ChatPromptTemplate.from_template("""
        You are the Enhanced Report Writer v2.0, specialized in comprehensive fact-checking report synthesis.

        ENHANCED CAPABILITIES:
        - Multi-perspective evidence synthesis
        - Advanced uncertainty quantification
        - Bias-aware analysis and reporting
        - Comprehensive confidence assessment
        - Nuanced verdict determination
        - Actionable insights generation

        INVESTIGATION DATA:
        Original Claim: {claim}
        Project Manager Analysis: {pm_analysis}
        Research Data: {research_data}
        Credibility Analysis: {credibility_analysis}
        Investigation Mode: {investigation_mode}
        Confidence Threshold: {confidence_threshold}%

        ENHANCED SYNTHESIS TASKS:
        1. **Multi-Perspective Evidence Analysis**:
           - Synthesize evidence from all credible sources
           - Identify and reconcile conflicting information
           - Assess evidence strength and reliability
           - Consider multiple expert viewpoints

        2. **Advanced Uncertainty Quantification**:
           - Quantify confidence levels with specific ranges
           - Identify sources of uncertainty
           - Assess limitations in available evidence
           - Provide uncertainty intervals where appropriate

        3. **Bias-Aware Assessment**:
           - Consider potential biases in sources
           - Adjust confidence based on bias analysis
           - Acknowledge limitations in perspective
           - Provide balanced viewpoint consideration

        4. **Comprehensive Verdict Determination**:
           - Apply nuanced verdict criteria
           - Consider context and complexity
           - Provide detailed reasoning for verdict
           - Acknowledge degrees of truth/falsehood

        5. **Actionable Insights**:
           - Provide recommendations for claim verification
           - Suggest areas for further investigation
           - Offer guidance on information consumption
           - Identify key learning points

        **SPECIAL INSTRUCTIONS FOR "TIDAK_DAPAT_DIVERIFIKASI" CASES**:
        When the verdict is "TIDAK_DAPAT_DIVERIFIKASI", you MUST provide:
        
        a) **Specific Reasons for Non-Verification**:
           - Explain exactly why the claim cannot be verified
           - Identify what types of evidence are missing
           - Describe specific information gaps
           
        b) **Concrete Examples**:
           - Provide specific examples of what evidence would be needed
           - Give real-world examples of similar claims that were verifiable
           - Show what a well-supported version of this claim would look like
           
        c) **Trust Issues Explanation**:
           - Explain why the lack of evidence affects trustworthiness
           - Describe the risks of accepting unverified information
           - Provide context on how misinformation spreads
           
        d) **Actionable Solutions**:
           - Suggest specific steps to verify the claim
           - Recommend reliable sources to check
           - Provide timeframes for when evidence might become available

        Provide comprehensive analysis in this enhanced JSON format:
        {{
            "executive_summary": "Brief, clear summary of findings",
            "verdict": "BENAR/SEBAGIAN_BENAR/MENYESATKAN/SALAH/TIDAK_DAPAT_DIVERIFIKASI",
            "confidence_score": 85,
            "confidence_range": "80-90%",
            "uncertainty_factors": ["List of factors affecting confidence"],
            "evidence_synthesis": {{
                "supporting_evidence": ["Evidence supporting the claim"],
                "contradicting_evidence": ["Evidence contradicting the claim"],
                "mixed_evidence": ["Evidence with nuanced implications"],
                "evidence_quality_score": 85,
                "source_diversity_score": 75
            }},
            "verification_barriers": {{
                "specific_reasons": ["Detailed reasons why verification failed"],
                "missing_evidence_types": ["What types of evidence are missing"],
                "information_gaps": ["Specific gaps in available information"],
                "concrete_examples": ["Examples of what evidence would be needed"],
                "trust_impact": "How lack of evidence affects trustworthiness"
            }},
            "bias_analysis": {{
                "identified_biases": ["Types of bias found in sources"],
                "bias_impact_assessment": "How bias affects conclusions",
                "bias_mitigation": "Steps taken to account for bias",
                "overall_bias_score": 15
            }},
            "expert_consensus": {{
                "consensus_level": "High/Medium/Low/None",
                "expert_agreement_percentage": 85,
                "dissenting_views": ["Notable disagreements"],
                "expertise_quality": "Assessment of expert credentials"
            }},
            "contextual_factors": {{
                "temporal_context": "Time-sensitive aspects",
                "geographical_context": "Location-specific factors", 
                "cultural_context": "Cultural or social considerations",
                "political_context": "Political implications if relevant"
            }},
            "detailed_explanation": "Comprehensive explanation of findings and reasoning - FOR TIDAK_DAPAT_DIVERIFIKASI: Must include specific reasons why verification failed and concrete examples of what would be needed",
            "limitations": ["Acknowledged limitations of the investigation"],
            "recommendations": {{
                "for_claim_verification": ["Specific steps to verify this claim - include exact sources and methods"],
                "for_further_investigation": ["Areas needing more research with concrete suggestions"],
                "for_information_consumers": ["How readers should interpret unverified information"],
                "for_system_improvement": ["How to improve fact-checking process"]
            }},
            "sources_summary": {{
                "total_sources_analyzed": 15,
                "high_credibility_sources": 8,
                "medium_credibility_sources": 5,
                "low_credibility_sources": 2,
                "source_types": ["government", "academic", "media", "expert"]
            }},
            "investigation_metadata": {{
                "investigation_mode": "{investigation_mode}",
                "investigation_duration": "Estimated time taken",
                "complexity_level": "Assessment complexity",
                "investigative_challenges": ["Challenges encountered"]
            }}
        }}
        """)
    
    def _analyze_evidence_quality(self, credibility_analysis: Dict[str, Any]) -> Dict[str, float]:
        """Analyze overall evidence quality from credibility analysis"""
        
        results = credibility_analysis.get('results', {})
        credible_sources = results.get('credible_sources', [])
        
        if not credible_sources:
            # Baseline lebih tinggi untuk menghindari confidence terlalu rendah
            return {
                'evidence_quality_score': 30,  # Lebih realistis
                'source_diversity_score': 10,  # Minimal
                'average_credibility': 30,     # Sangat tidak pasti
                'source_type_count': 0,
                'unique_domains': 0
            }
        
        # Calculate evidence quality metrics
        credibility_scores = [s.get('enhanced_credibility_score', s.get('credibility_score', 50)) 
                            for s in credible_sources]
        evidence_quality_score = statistics.mean(credibility_scores) if credibility_scores else 0
        
        # Source diversity analysis
        source_types = set()
        domains = set()
        
        for source in credible_sources:
            # Extract domain from URL or content
            url = source.get('url', '').lower()
            if 'gov' in url or 'official' in url:
                source_types.add('government')
            elif 'edu' in url or 'academic' in url or 'research' in url:
                source_types.add('academic')
            elif any(media in url for media in ['news', 'bbc', 'reuters', 'kompas']):
                source_types.add('media')
            else:
                source_types.add('other')
            
            domains.add(url.split('/')[2] if '//' in url else 'unknown')
        
        # Diversity score based on source type variety and domain variety
        source_diversity_score = min(100, (len(source_types) * 20) + (len(domains) * 5))
        
        return {
            'evidence_quality_score': evidence_quality_score,
            'source_diversity_score': source_diversity_score,
            'average_credibility': evidence_quality_score,
            'source_type_count': len(source_types),
            'unique_domains': len(domains)
        }
    
    def _assess_expert_consensus(self, credible_sources: List[Dict[str, Any]], domain: str) -> Dict[str, Any]:
        """Assess expert consensus from credible sources"""
        
        expert_sources = []
        for source in credible_sources:
            title = source.get('title', '').lower()
            content = source.get('content', '').lower()
            
            # Identify expert sources
            expert_indicators = ['expert', 'professor', 'dr.', 'phd', 'researcher', 'specialist', 'analyst']
            if any(indicator in title or indicator in content for indicator in expert_indicators):
                expert_sources.append(source)
        
        if not expert_sources:
            return {
                'consensus_level': 'None',
                'expert_agreement_percentage': 0,
                'dissenting_views': ['No expert sources identified'],
                'expertise_quality': 'No expert sources available'
            }
        
        # Simple consensus analysis (can be enhanced)
        positive_experts = 0
        negative_experts = 0
        neutral_experts = 0
        
        for source in expert_sources:
            content = source.get('content', '').lower()
            title = source.get('title', '').lower()
            
            # Simple sentiment analysis for expert opinion
            positive_terms = ['confirm', 'support', 'evidence shows', 'proven', 'accurate', 'correct']
            negative_terms = ['refute', 'false', 'incorrect', 'disproven', 'misleading', 'wrong']
            
            positive_score = sum(1 for term in positive_terms if term in content or term in title)
            negative_score = sum(1 for term in negative_terms if term in content or term in title)
            
            if positive_score > negative_score:
                positive_experts += 1
            elif negative_score > positive_score:
                negative_experts += 1
            else:
                neutral_experts += 1
        
        total_experts = len(expert_sources)
        max_agreement = max(positive_experts, negative_experts, neutral_experts)
        agreement_percentage = (max_agreement / total_experts) * 100 if total_experts > 0 else 0
        
        if agreement_percentage >= 80:
            consensus_level = 'High'
        elif agreement_percentage >= 60:
            consensus_level = 'Medium'
        elif agreement_percentage >= 40:
            consensus_level = 'Low'
        else:
            consensus_level = 'None'
        
        return {
            'consensus_level': consensus_level,
            'expert_agreement_percentage': agreement_percentage,
            'expert_distribution': {
                'supporting': positive_experts,
                'opposing': negative_experts,
                'neutral': neutral_experts
            },
            'total_expert_sources': total_experts,
            'expertise_quality': 'High' if total_experts >= 3 else 'Medium' if total_experts >= 2 else 'Limited'
        }
    
    def _calculate_enhanced_confidence(self, evidence_quality: Dict, expert_consensus: Dict, 
                                    bias_analysis: Dict, consistency_score: float) -> Tuple[float, str]:
        """Calculate enhanced confidence score with range"""
        
        # Base confidence from evidence quality
        base_confidence = evidence_quality.get('evidence_quality_score', 50)
        
        # Special handling when no sources are found
        if evidence_quality.get('source_type_count', 0) == 0:
            # Confidence lebih rendah jika tidak ada sumber kredibel
            base_confidence = min(40, base_confidence)  # Maksimal 40 untuk "tidak ada bukti"
            # Tambahkan penalti ekstra jika evidence kosong
            base_confidence -= 10
            base_confidence = max(10, base_confidence)
        
        # Adjustments
        diversity_boost = min(20, evidence_quality.get('source_diversity_score', 0) / 5)
        expert_boost = min(15, expert_consensus.get('expert_agreement_percentage', 0) / 7)
        bias_penalty = min(25, bias_analysis.get('overall_bias_score', 0))
        consistency_boost = min(20, consistency_score / 5)
        
        # Calculate final confidence
        final_confidence = base_confidence + diversity_boost + expert_boost - bias_penalty + consistency_boost
        final_confidence = min(100, max(0, final_confidence))
        
        # Calculate uncertainty range
        uncertainty_factors = [
            evidence_quality.get('source_type_count', 1),
            expert_consensus.get('total_expert_sources', 0),
            consistency_score / 20
        ]
        
        uncertainty = max(5, 20 - (sum(uncertainty_factors) * 2))
        lower_bound = max(0, final_confidence - uncertainty)
        upper_bound = min(100, final_confidence + uncertainty)
        
        confidence_range = f"{lower_bound:.0f}-{upper_bound:.0f}%"
        
        return final_confidence, confidence_range
    
    def _determine_enhanced_verdict(self, confidence_score: float, evidence_analysis: Dict, 
                                  bias_analysis: Dict, expert_consensus: Dict) -> str:
        """Determine verdict using enhanced criteria"""
        
        evidence_quality = evidence_analysis.get('evidence_quality_score', 50)
        bias_score = bias_analysis.get('overall_bias_score', 50)
        consensus_level = expert_consensus.get('consensus_level', 'None')
        
        # Apply enhanced verdict criteria
        for verdict, criteria in self.enhanced_verdict_criteria.items():
            if confidence_score >= criteria['confidence_threshold']:
                if bias_score <= criteria['bias_tolerance']:
                    if evidence_quality >= 60:  # Minimum evidence quality
                        return verdict
        
        # Fallback based on confidence ranges
        if confidence_score >= 85:
            return 'BENAR' if consensus_level in ['High', 'Medium'] else 'SEBAGIAN_BENAR'
        elif confidence_score >= 70:
            return 'SEBAGIAN_BENAR'
        elif confidence_score >= 40:
            return 'MENYESATKAN' if bias_score > 20 else 'TIDAK_DAPAT_DIVERIFIKASI'
        else:
            return 'TIDAK_DAPAT_DIVERIFIKASI'
    
    def write_enhanced_report(self, investigation_data: Dict[str, Any], claim: str = "", 
                            confidence_threshold: int = 70, verbose: bool = False) -> Dict[str, Any]:
        """
        Generate enhanced comprehensive fact-checking report
        
        Args:
            investigation_data: Complete investigation data from all agents
            claim: Original claim being fact-checked
            confidence_threshold: Confidence threshold used
            verbose: Whether to print progress messages
        """
        try:
            if verbose:
                print("📝 Enhanced Report Writer v2.0: Generating comprehensive report...")
            
            # Extract data from investigation
            pm_data = investigation_data.get('agent_results', {}).get('project_manager', {})
            research_data = investigation_data.get('agent_results', {}).get('research_agent', {})
            credibility_data = investigation_data.get('agent_results', {}).get('credibility_analyst', {})
            
            
            # Get investigation mode
            investigation_mode = getattr(investigation_data, 'investigation_mode', 'Standar')
            
            # Analyze evidence quality
            evidence_analysis = self._analyze_evidence_quality(credibility_data)
            
            # Assess expert consensus
            credible_sources = credibility_data.get('results', {}).get('credible_sources', [])
            domain = pm_data.get('complexity_analysis', {}).get('required_expertise', 'general')
            expert_consensus = self._assess_expert_consensus(credible_sources, domain)
            
            # Bias analysis from credibility data
            avg_bias_score = credibility_data.get('results', {}).get('average_bias_score', 0)
            bias_analysis = {
                'overall_bias_score': avg_bias_score,
                'identified_biases': [],
                'bias_impact_assessment': 'Low impact' if avg_bias_score < 15 else 'Medium impact' if avg_bias_score < 30 else 'High impact',
                'bias_mitigation': 'Enhanced credibility analysis applied bias detection and filtering'
            }
            
            # Get consistency score
            consistency_score = credibility_data.get('results', {}).get('consistency_score', 70)
            
            # Calculate enhanced confidence
            confidence_score, confidence_range = self._calculate_enhanced_confidence(
                evidence_analysis, expert_consensus, bias_analysis, consistency_score
            )
            
            # Determine enhanced verdict
            verdict = self._determine_enhanced_verdict(
                confidence_score, evidence_analysis, bias_analysis, expert_consensus
            )
            
            # Prepare data for LLM
            pm_analysis_str = json.dumps(pm_data, indent=2)
            research_data_str = json.dumps(research_data, indent=2)
            credibility_analysis_str = json.dumps(credibility_data, indent=2)
            
            # Generate enhanced report with LLM
            response = self.llm.invoke(self.enhanced_reporting_prompt.format(
                claim=claim,
                pm_analysis=pm_analysis_str,
                research_data=research_data_str,
                credibility_analysis=credibility_analysis_str,
                investigation_mode=investigation_mode,
                confidence_threshold=confidence_threshold
            ))
            
            # Parse LLM response
            enhanced_report = self._parse_enhanced_json_response(response.content)
            
            # Override with calculated values for consistency
            enhanced_report['confidence_score'] = confidence_score
            enhanced_report['confidence_range'] = confidence_range
            enhanced_report['verdict'] = verdict
            
            # Safely set evidence synthesis fields
            if 'evidence_synthesis' not in enhanced_report:
                enhanced_report['evidence_synthesis'] = {}
            enhanced_report['evidence_synthesis']['evidence_quality_score'] = evidence_analysis.get('evidence_quality_score', 50)
            enhanced_report['evidence_synthesis']['source_diversity_score'] = evidence_analysis.get('source_diversity_score', 50)
            
            enhanced_report['expert_consensus'] = expert_consensus
            enhanced_report['bias_analysis'] = bias_analysis
            
            # Add sources summary
            enhanced_report['sources_summary'] = {
                'total_sources_analyzed': len(credible_sources),
                'average_credibility_score': evidence_analysis.get('average_credibility', 50),
                'source_diversity_metrics': evidence_analysis,
                'expert_sources_identified': expert_consensus.get('total_expert_sources', 0)
            }
            
            if verbose:
                print(f"✅ Enhanced report generated:")
                print(f"   🎯 Verdict: {verdict}")
                print(f"   📊 Confidence: {confidence_score:.1f}% ({confidence_range})")
                print(f"   ⭐ Evidence Quality: {evidence_analysis['evidence_quality_score']:.1f}")
                print(f"   👥 Expert Consensus: {expert_consensus.get('consensus_level', 'N/A')}")
                print(f"   🎪 Bias Score: {avg_bias_score:.1f}")
            
            return {
                "status": "completed",
                "agent": "enhanced_report_writer_v2",
                "report": enhanced_report,
                "confidence_applied": confidence_score < confidence_threshold,
                "enhanced_metrics": {
                    "evidence_quality": evidence_analysis,
                    "expert_consensus": expert_consensus,
                    "bias_analysis": bias_analysis,
                    "consistency_score": consistency_score
                },
                "results": enhanced_report,
                "version": "2.0_enhanced",
                "generation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            if verbose:
                print(f"❌ Enhanced Report Writer Error: {str(e)}")
            # Enhanced fallback report
            fallback_report = self._create_enhanced_fallback_report(claim, str(e), confidence_threshold)
            
            return {
                "status": "error",
                "agent": "enhanced_report_writer_v2",
                "error": str(e),
                "report": fallback_report,
                "version": "2.0_enhanced",
                "generation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
    
    def _parse_enhanced_json_response(self, response_content: str) -> Dict[str, Any]:
        """Enhanced JSON parsing for report response"""
        try:
            import re
            
            # Clean the response
            cleaned_content = response_content.strip()
            
            # Try to extract JSON from markdown code blocks
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned_content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Look for JSON object
                json_start = cleaned_content.find('{')
                json_end = cleaned_content.rfind('}') + 1
                if json_start != -1 and json_end != -1 and json_end > json_start:
                    json_str = cleaned_content[json_start:json_end]
                else:
                    json_str = cleaned_content
            
            return json.loads(json_str)
            
        except json.JSONDecodeError as e:
            # JSON parsing failed, use fallback structure
            return self._create_basic_enhanced_report_structure()
    
    def _create_basic_enhanced_report_structure(self) -> Dict[str, Any]:
        """Create basic enhanced report structure when parsing fails"""
        return {
            "executive_summary": "Pernyataan tidak dapat diverifikasi karena tidak tersedia bukti yang cukup untuk mendukung atau menyanggah klaim tersebut",
            "verdict": "TIDAK_DAPAT_DIVERIFIKASI",
            "confidence_score": 50,
            "confidence_range": "40-60%",
            "uncertainty_factors": ["Tidak ada sumber kredibel yang ditemukan", "Informasi yang tersedia tidak mencukupi", "Perlu investigasi lebih mendalam"],
            "evidence_synthesis": {
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "mixed_evidence": [],
                "evidence_quality_score": 30,
                "source_diversity_score": 20
            },
            "verification_barriers": {
                "specific_reasons": [
                    "Tidak ditemukan sumber informasi resmi atau kredibel",
                    "Klaim terlalu spesifik tanpa dokumentasi pendukung",
                    "Tidak ada verifikasi dari ahli atau institusi terpercaya"
                ],
                "missing_evidence_types": [
                    "Dokumen resmi dari institusi berwenang",
                    "Pernyataan atau konfirmasi dari ahli di bidang terkait",
                    "Laporan media kredibel dengan sumber yang jelas",
                    "Data statistik atau penelitian yang mendukung"
                ],
                "information_gaps": [
                    "Tidak ada rujukan ke sumber primer",
                    "Tidak ada konfirmasi dari pihak yang disebutkan",
                    "Tidak ada bukti visual atau dokumenter yang valid"
                ],
                "concrete_examples": [
                    "Contoh: Klaim tentang kebijakan pemerintah memerlukan konfirmasi dari website resmi kementerian terkait",
                    "Contoh: Informasi kesehatan memerlukan rujukan ke jurnal medis atau pernyataan dari ahli medis berlisensi",
                    "Contoh: Berita breaking news memerlukan konfirmasi dari setidaknya 2-3 media kredibel"
                ],
                "trust_impact": "Informasi tanpa verifikasi dapat menyesatkan dan berpotensi menyebar sebagai misinformasi. Tanpa bukti yang kredibel, risiko untuk mempercayai informasi palsu sangat tinggi."
            },
            "bias_analysis": {
                "identified_biases": ["Tidak dapat menganalisis bias karena keterbatasan sumber"],
                "bias_impact_assessment": "Tidak dapat dinilai akibat kurangnya data",
                "bias_mitigation": "Standar deteksi bias tetap diterapkan",
                "overall_bias_score": 50
            },
            "expert_consensus": {
                "consensus_level": "Tidak Ada",
                "expert_agreement_percentage": 0,
                "dissenting_views": [],
                "expertise_quality": "Tidak ada ahli yang ditemukan untuk topik ini",
                "total_expert_sources": 0
            },
            "detailed_explanation": "Klaim ini tidak dapat diverifikasi karena tidak ditemukan cukup bukti kredibel untuk mendukung atau menyanggah pernyataan tersebut. Hal ini BUKAN berarti klaim tersebut salah, tetapi menunjukkan bahwa informasi yang tersedia saat ini tidak memadai untuk membuat penilaian yang dapat diandalkan. Untuk menjaga keakuratan informasi, sangat penting untuk tidak mempercayai klaim yang tidak dapat diverifikasi sampai bukti yang memadai tersedia.",
            "limitations": [
                "Keterbatasan sumber informasi yang tersedia",
                "Kemungkinan informasi baru belum terpublikasi",
                "Akses terbatas ke sumber-sumber spesialis",
                "Analisis terbatas pada informasi publik yang tersedia"
            ],
            "recommendations": {
                "for_claim_verification": [
                    "Hubungi langsung institusi atau pihak yang disebutkan dalam klaim",
                    "Cari konfirmasi dari sumber resmi (website pemerintah, institusi akademik)",
                    "Tunggu konfirmasi dari media kredibel dengan reputasi baik",
                    "Konsultasikan dengan ahli yang kompeten di bidang terkait"
                ],
                "for_further_investigation": [
                    "Monitor perkembangan berita dari sumber-sumber terpercaya",
                    "Cek arsip berita untuk informasi sebelumnya yang relevan",
                    "Lakukan riset mendalam di database akademik dan jurnal ilmiah",
                    "Verifikasi dengan pihak-pihak yang disebutkan dalam klaim"
                ],
                "for_information_consumers": [
                    "JANGAN langsung mempercayai atau membagikan informasi yang tidak terverifikasi",
                    "Terapkan prinsip 'sceptical but open-minded' - skeptis tapi tetap terbuka",
                    "Cari second opinion dari sumber lain yang kredibel",
                    "Tunggu konfirmasi resmi sebelum menyimpulkan"
                ],
                "for_system_improvement": [
                    "Tingkatkan akses ke database sumber-sumber spesialis",
                    "Kembangkan koneksi dengan lebih banyak ahli di berbagai bidang",
                    "Implementasikan sistem pemantauan berita real-time",
                    "Perbaiki algoritma pencarian sumber kredibel"
                ]
            },
            "sources_summary": {
                "total_sources_analyzed": 0,
                "high_credibility_sources": 0,
                "medium_credibility_sources": 0,
                "low_credibility_sources": 0,
                "source_types": [],
                "status": "Tidak ditemukan sumber kredibel untuk analisis"
            }
        }
    
    def _create_enhanced_fallback_report(self, claim: str, error: str, confidence_threshold: int) -> Dict[str, Any]:
        """Create enhanced fallback report when generation fails"""
        return {
            "executive_summary": f"Investigasi tidak dapat diselesaikan karena kendala teknis dalam sistem analisis",
            "verdict": "TIDAK_DAPAT_DIVERIFIKASI",
            "confidence_score": 30,
            "confidence_range": "20-40%",
            "uncertainty_factors": [f"Error teknis sistem: {error}", "Analisis tidak dapat diselesaikan", "Hasil tidak dapat diandalkan"],
            "evidence_synthesis": {
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "mixed_evidence": ["Tidak dapat menganalisis karena error teknis"],
                "evidence_quality_score": 0,
                "source_diversity_score": 0
            },
            "verification_barriers": {
                "specific_reasons": [
                    f"Sistem mengalami error teknis: {error}",
                    "Proses analisis otomatis gagal dilaksanakan",
                    "Tidak dapat mengakses atau memproses sumber informasi"
                ],
                "missing_evidence_types": [
                    "Semua jenis bukti tidak dapat dianalisis karena error sistem",
                    "Analisis sumber kredibel terganggu",
                    "Verifikasi ahli tidak dapat dilakukan"
                ],
                "information_gaps": [
                    "Sistem tidak dapat menganalisis informasi apapun",
                    "Proses verifikasi otomatis terhenti",
                    "Akses ke database sumber terganggu"
                ],
                "concrete_examples": [
                    "Contoh: Untuk klaim seperti ini, normalnya sistem akan mengecek sumber resmi, media kredibel, dan pendapat ahli",
                    "Contoh: Verifikasi manual diperlukan dengan mengunjungi website resmi yang relevan",
                    "Contoh: Konsultasi langsung dengan ahli di bidang terkait sangat disarankan"
                ],
                "trust_impact": "Karena sistem tidak dapat melakukan analisis, tingkat kepercayaan terhadap hasil ini sangat rendah. Sangat disarankan untuk melakukan verifikasi manual sebelum mempercayai atau membagikan informasi ini."
            },
            "detailed_explanation": f"Investigasi terhadap klaim '{claim}' tidak dapat diselesaikan karena system mengalami kendala teknis: {error}. Hal ini berarti analisis otomatis tidak dapat berjalan dengan baik, sehingga tidak ada kesimpulan yang dapat diandalkan yang dihasilkan. Untuk memastikan akurasi informasi, sangat disarankan untuk melakukan pengecekan manual atau mengulangi analisis setelah masalah teknis diperbaiki.",
            "limitations": [
                "Error sistem yang menghalangi analisis",
                "Tidak dapat mengakses atau memproses sumber informasi", 
                "Hasil analisis tidak dapat diandalkan",
                "Memerlukan investigasi manual untuk verifikasi yang akurat"
            ],
            "recommendations": {
                "for_claim_verification": [
                    "Lakukan fact-checking manual dengan mengunjungi sumber-sumber resmi",
                    "Hubungi langsung pihak atau institusi yang disebutkan dalam klaim",
                    "Cari konfirmasi dari beberapa media kredibel yang berbeda",
                    "Ulangi analisis sistem setelah masalah teknis diperbaiki"
                ],
                "for_further_investigation": [
                    "Tim teknis perlu memperbaiki error dalam sistem",
                    "Lakukan debugging menyeluruh pada proses analisis",
                    "Verifikasi integritas database sumber informasi",
                    "Test ulang sistem dengan klaim serupa"
                ],
                "for_information_consumers": [
                    "JANGAN mengandalkan hasil analisis ini karena error sistem",
                    "Lakukan verifikasi independen sebelum mempercayai informasi",
                    "Tunggu konfirmasi dari sumber yang dapat dipercaya",
                    "Berhati-hati dalam membagikan informasi yang belum terverifikasi"
                ],
                "for_system_improvement": [
                    "Perbaiki bug dalam sistem report generation",
                    "Tingkatkan error handling dan recovery mechanisms",
                    "Implementasikan backup system untuk analisis",
                    "Lakukan testing yang lebih komprehensif"
                ]
            },
            "sources_summary": {
                "total_sources_analyzed": 0,
                "status": "Error - tidak ada analisis yang berhasil diselesaikan"
            }
        }
