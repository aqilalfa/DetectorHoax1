# agents/enhanced_credibility_analyst.py
"""
Enhanced Credibility Analyst v2.0 - Advanced bias detection and source credibility analysis
"""

import json
import os
import re
import statistics
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


class EnhancedCredibilityAnalyst:
    """
    Enhanced Credibility Analyst v2.0 - Advanced source evaluation with bias detection
    
    Key Improvements:
    - Advanced bias detection (political, commercial, ideological)
    - Multi-dimensional credibility scoring
    - Temporal credibility assessment
    - Cross-domain expertise validation
    - Sophisticated conflict of interest detection
    - Advanced consistency analysis
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.05,  # Very low temperature for consistent analysis
            model_name="gemma2-9b-it",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Enhanced source credibility matrix
        self.credibility_matrix = {
            # Government & Official Sources
            'government': {'base_score': 90, 'factors': ['official', 'authoritative', 'policy']},
            'academic': {'base_score': 95, 'factors': ['peer-reviewed', 'research', 'scholarly']},
            'medical': {'base_score': 92, 'factors': ['clinical', 'medical', 'health']},
            'financial': {'base_score': 85, 'factors': ['economic', 'financial', 'market']},
            
            # Media Sources
            'established_media': {'base_score': 80, 'factors': ['news', 'journalism', 'editorial']},
            'fact_check': {'base_score': 95, 'factors': ['fact-check', 'verification', 'debunk']},
            'international': {'base_score': 85, 'factors': ['reuters', 'ap', 'bbc', 'who']},
            
            # Commercial & Other
            'commercial': {'base_score': 60, 'factors': ['company', 'corporate', 'business']},
            'social_media': {'base_score': 30, 'factors': ['twitter', 'facebook', 'instagram']},
            'blog': {'base_score': 40, 'factors': ['blog', 'personal', 'opinion']}
        }
        
        # Bias detection patterns
        self.bias_patterns = {
            'political': {
                'left_indicators': ['progressive', 'liberal', 'socialist', 'democrat'],
                'right_indicators': ['conservative', 'republican', 'traditional', 'nationalist'],
                'extreme_indicators': ['radical', 'extremist', 'militant', 'revolutionary']
            },
            'commercial': {
                'indicators': ['sponsored', 'advertisement', 'affiliate', 'promoted', 'partnership'],
                'disclosure_terms': ['disclosure', 'sponsored by', 'paid partnership', 'affiliate link']
            },
            'ideological': {
                'religious': ['faith', 'belief', 'doctrine', 'scripture', 'divine'],
                'conspiracy': ['conspiracy', 'cover-up', 'hidden agenda', 'secret', 'shadow'],
                'pseudoscience': ['alternative medicine', 'natural remedy', 'big pharma', 'mainstream science']
            },
            'emotional': {
                'sensational': ['shocking', 'unbelievable', 'amazing', 'incredible', 'stunning'],
                'fear_mongering': ['dangerous', 'threat', 'crisis', 'panic', 'alarming'],
                'clickbait': ['you won\'t believe', 'will shock you', 'this will change', 'must see']
            }
        }
        
        # Domain expertise validators
        self.domain_experts = {
            'medical': {
                'credentials': ['MD', 'PhD', 'Dr.', 'Professor', 'Researcher'],
                'institutions': ['hospital', 'medical center', 'university', 'research institute'],
                'authorities': ['WHO', 'CDC', 'FDA', 'NIH', 'medical association']
            },
            'economic': {
                'credentials': ['economist', 'PhD', 'CFA', 'analyst', 'professor'],
                'institutions': ['central bank', 'IMF', 'world bank', 'university', 'research institute'],
                'authorities': ['federal reserve', 'treasury', 'economic council', 'statistics office']
            },
            'environmental': {
                'credentials': ['PhD', 'researcher', 'scientist', 'climatologist', 'professor'],
                'institutions': ['NOAA', 'NASA', 'IPCC', 'university', 'research center'],
                'authorities': ['EPA', 'UNEP', 'climate center', 'meteorological office']
            }
        }
        
        # Enhanced credibility evaluation prompt
        self.enhanced_credibility_prompt = ChatPromptTemplate.from_template("""
        You are the Enhanced Credibility Analyst v2.0, specialized in advanced source evaluation and bias detection.

        ENHANCED CAPABILITIES:
        - Multi-dimensional credibility assessment
        - Advanced bias detection (political, commercial, ideological)
        - Temporal credibility evaluation
        - Cross-domain expertise validation
        - Sophisticated conflict of interest analysis

        RESEARCH DATA TO EVALUATE:
        {research_data}

        CLAIM BEING FACT-CHECKED: {claim}
        CONFIDENCE THRESHOLD: {confidence_threshold}%
        DOMAIN EXPERTISE: {domain}

        EVALUATION TASKS:
        1. Assess source credibility using multi-dimensional scoring
        2. Detect and classify any biases present
        3. Identify conflicts of interest or commercial influences
        4. Evaluate temporal relevance and currency
        5. Cross-validate domain expertise claims
        6. Synthesize findings with uncertainty quantification

        Provide comprehensive analysis with specific evidence for all assessments.
        """)
    
    def _detect_source_type(self, source: Dict[str, Any]) -> str:
        """Enhanced source type detection"""
        url = source.get('url', '').lower()
        title = source.get('title', '').lower()
        content = source.get('content', '').lower()
        domain = urlparse(url).netloc.lower().replace('www.', '')
        
        # Government sources
        if any(indicator in domain for indicator in ['gov.', '.gov', 'go.id', 'kemkes.', 'bnpb.']):
            return 'government'
        
        # Academic sources
        elif any(indicator in domain for indicator in ['edu.', '.edu', 'scholar.', 'researchgate.', 'pubmed.', 'arxiv.']):
            return 'academic'
        
        # Medical sources
        elif any(indicator in domain for indicator in ['who.int', 'cdc.gov', 'nih.gov', 'nejm.', 'bmj.', 'lancet.']):
            return 'medical'
        
        # Fact-checking sources
        elif any(indicator in domain for indicator in ['snopes.', 'factcheck.', 'politifact.', 'cekfakta.']):
            return 'fact_check'
        
        # International media
        elif any(indicator in domain for indicator in ['reuters.', 'ap.org', 'bbc.', 'afp.']):
            return 'international'
        
        # Established media
        elif any(indicator in domain for indicator in ['kompas.', 'detik.', 'tempo.', 'liputan6.', 'cnn.', 'nytimes.']):
            return 'established_media'
        
        # Social media
        elif any(indicator in domain for indicator in ['twitter.', 'facebook.', 'instagram.', 'tiktok.', 'youtube.']):
            return 'social_media'
        
        # Blog platforms
        elif any(indicator in domain for indicator in ['blogspot.', 'wordpress.', 'medium.', 'substack.']):
            return 'blog'
        
        # Commercial
        elif any(indicator in domain for indicator in ['.com', 'store', 'shop', 'market']):
            return 'commercial'
        
        else:
            return 'unknown'
    
    def _calculate_multi_dimensional_score(self, source: Dict[str, Any]) -> Dict[str, float]:
        """Calculate multi-dimensional credibility score"""
        source_type = self._detect_source_type(source)
        base_config = self.credibility_matrix.get(source_type, {'base_score': 50, 'factors': []})
        
        scores = {
            'authority': base_config['base_score'],
            'expertise': 50,
            'transparency': 50,
            'currency': 50,
            'independence': 50
        }
        
        url = source.get('url', '').lower()
        title = source.get('title', '').lower()
        content = source.get('content', '').lower()
        
        # Authority scoring
        if any(term in title or term in content for term in ['official', 'government', 'ministry', 'department']):
            scores['authority'] += 15
        if any(term in title or term in content for term in ['research', 'study', 'analysis', 'report']):
            scores['authority'] += 10
        
        # Expertise scoring
        expert_terms = ['expert', 'professor', 'dr.', 'phd', 'researcher', 'specialist']
        if any(term in title or term in content for term in expert_terms):
            scores['expertise'] += 20
        
        # Transparency scoring
        if any(term in content for term in ['methodology', 'source', 'reference', 'citation']):
            scores['transparency'] += 15
        if any(term in content for term in ['conflict of interest', 'disclosure', 'funding']):
            scores['transparency'] += 10
        
        # Currency scoring (temporal relevance)
        current_year = datetime.now().year
        if str(current_year) in title or str(current_year) in content:
            scores['currency'] += 20
        elif str(current_year - 1) in title or str(current_year - 1) in content:
            scores['currency'] += 10
        
        # Independence scoring (negative for bias indicators)
        bias_score = self._detect_bias_indicators(source)
        scores['independence'] = max(0, 100 - (bias_score * 2))
        
        # Normalize scores
        for key in scores:
            scores[key] = min(100, max(0, scores[key]))
        
        return scores
    
    def _detect_bias_indicators(self, source: Dict[str, Any]) -> float:
        """Detect and quantify bias indicators"""
        title = source.get('title', '').lower()
        content = source.get('content', '').lower()
        url = source.get('url', '').lower()
        
        bias_score = 0
        detected_biases = []
        
        # Political bias
        for direction, indicators in self.bias_patterns['political'].items():
            if direction == 'extreme_indicators':
                matches = sum(1 for term in indicators if term in title or term in content)
                if matches > 0:
                    bias_score += matches * 15  # High penalty for extremism
                    detected_biases.append(f'extreme_political({matches})')
            else:
                matches = sum(1 for term in indicators if term in title or term in content)
                if matches > 2:  # Multiple political indicators
                    bias_score += matches * 5
                    detected_biases.append(f'{direction}_political({matches})')
        
        # Commercial bias
        commercial_matches = sum(1 for term in self.bias_patterns['commercial']['indicators'] 
                               if term in title or term in content or term in url)
        if commercial_matches > 0:
            bias_score += commercial_matches * 10
            detected_biases.append(f'commercial({commercial_matches})')
        
        # Ideological bias
        for ideology, indicators in self.bias_patterns['ideological'].items():
            matches = sum(1 for term in indicators if term in title or term in content)
            if matches > 1:
                bias_score += matches * 8
                detected_biases.append(f'{ideology}({matches})')
        
        # Emotional manipulation
        emotional_score = 0
        for emotion_type, indicators in self.bias_patterns['emotional'].items():
            matches = sum(1 for term in indicators if term in title or term in content)
            if matches > 0:
                emotional_score += matches * 3
                detected_biases.append(f'{emotion_type}({matches})')
        
        bias_score += emotional_score
        
        # Store detected biases in source for later reference
        source['detected_biases'] = detected_biases
        source['bias_score'] = bias_score
        
        return bias_score
    
    def _validate_domain_expertise(self, source: Dict[str, Any], domain: str) -> float:
        """Validate domain-specific expertise"""
        if domain not in self.domain_experts:
            return 50  # Neutral score for unknown domains
        
        title = source.get('title', '').lower()
        content = source.get('content', '').lower()
        url = source.get('url', '').lower()
        
        expertise_config = self.domain_experts[domain]
        expertise_score = 0
        
        # Check credentials
        credential_matches = sum(1 for cred in expertise_config['credentials']
                               if cred.lower() in title or cred.lower() in content)
        expertise_score += credential_matches * 15
        
        # Check institutions
        institution_matches = sum(1 for inst in expertise_config['institutions']
                                if inst.lower() in url or inst.lower() in title or inst.lower() in content)
        expertise_score += institution_matches * 10
        
        # Check authorities
        authority_matches = sum(1 for auth in expertise_config['authorities']
                              if auth.lower() in url or auth.lower() in title or auth.lower() in content)
        expertise_score += authority_matches * 20
        
        return min(100, max(0, 50 + expertise_score))
    
    def _perform_consistency_analysis(self, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Enhanced consistency analysis across sources"""
        if len(sources) < 2:
            return {'consistency_score': 100, 'conflicts': [], 'consensus_points': []}
        
        # Extract key claims and positions from each source
        source_positions = []
        for source in sources:
            content = source.get('content', '').lower()
            title = source.get('title', '').lower()
            
            # Simple position detection (can be enhanced with NLP)
            position = {
                'source_id': sources.index(source),
                'positive_indicators': sum(1 for term in ['true', 'confirmed', 'verified', 'accurate', 'correct']
                                         if term in content or term in title),
                'negative_indicators': sum(1 for term in ['false', 'fake', 'incorrect', 'misleading', 'debunked']
                                         if term in content or term in title),
                'uncertainty_indicators': sum(1 for term in ['unclear', 'uncertain', 'unverified', 'alleged', 'claimed']
                                            if term in content or term in title)
            }
            source_positions.append(position)
        
        # Calculate consistency
        positive_sources = sum(1 for pos in source_positions if pos['positive_indicators'] > pos['negative_indicators'])
        negative_sources = sum(1 for pos in source_positions if pos['negative_indicators'] > pos['positive_indicators'])
        uncertain_sources = len(source_positions) - positive_sources - negative_sources
        
        # Consistency score based on agreement
        max_agreement = max(positive_sources, negative_sources, uncertain_sources)
        consistency_score = (max_agreement / len(sources)) * 100
        
        return {
            'consistency_score': consistency_score,
            'source_distribution': {
                'positive': positive_sources,
                'negative': negative_sources,
                'uncertain': uncertain_sources
            },
            'dominant_position': 'positive' if positive_sources >= max_agreement else 'negative' if negative_sources >= max_agreement else 'uncertain',
            'agreement_level': 'high' if consistency_score >= 80 else 'medium' if consistency_score >= 60 else 'low'
        }
    
    def _generate_enhanced_summary(self, credible_sources: List[Dict], analysis_results: Dict) -> str:
        """Generate enhanced analysis summary with bias and quality insights"""
        
        total_sources = len(credible_sources)
        if total_sources == 0:
            return "No credible sources found for analysis."
        
        # Quality distribution
        avg_authority = statistics.mean([s.get('multi_dimensional_scores', {}).get('authority', 0) for s in credible_sources])
        avg_expertise = statistics.mean([s.get('multi_dimensional_scores', {}).get('expertise', 0) for s in credible_sources])
        avg_independence = statistics.mean([s.get('multi_dimensional_scores', {}).get('independence', 0) for s in credible_sources])
        
        # Bias analysis
        biased_sources = sum(1 for s in credible_sources if s.get('bias_score', 0) > 10)
        high_bias_sources = sum(1 for s in credible_sources if s.get('bias_score', 0) > 25)
        
        # Source type distribution
        source_types = {}
        for source in credible_sources:
            stype = self._detect_source_type(source)
            source_types[stype] = source_types.get(stype, 0) + 1
        
        consistency_info = analysis_results.get('consistency_analysis', {})
        
        summary_lines = [
            f"Enhanced Credibility Analysis Summary",
            f"=" * 45,
            f"Total Credible Sources: {total_sources}",
            f"Average Authority Score: {avg_authority:.1f}/100",
            f"Average Expertise Score: {avg_expertise:.1f}/100", 
            f"Average Independence Score: {avg_independence:.1f}/100",
            "",
            f"Bias Assessment:",
            f"- Sources with bias indicators: {biased_sources}/{total_sources}",
            f"- Sources with high bias: {high_bias_sources}/{total_sources}",
            f"- Bias-free sources: {total_sources - biased_sources}/{total_sources}",
            "",
            f"Source Type Distribution:"
        ]
        
        for stype, count in source_types.items():
            summary_lines.append(f"- {stype.replace('_', ' ').title()}: {count}")
        
        summary_lines.extend([
            "",
            f"Consistency Analysis:",
            f"- Agreement level: {consistency_info.get('agreement_level', 'unknown')}",
            f"- Consistency score: {consistency_info.get('consistency_score', 0):.1f}%",
            f"- Dominant position: {consistency_info.get('dominant_position', 'unclear')}"
        ])
        
        return "\n".join(summary_lines)
    
    def evaluate_credibility(self, research_data, claim: str = "", 
                           confidence_threshold: int = 70, domain: str = "general") -> Dict[str, Any]:
        """
        Enhanced credibility evaluation with multi-dimensional analysis and bias detection
        
        Args:
            research_data: Data from research agent OR direct list of sources
            claim: Original claim being fact-checked
            confidence_threshold: Minimum confidence threshold
            domain: Domain expertise required (medical, economic, etc.)
        """
        try:
            print(f"⚖️ Enhanced Credibility Analyst v2.0: Advanced evaluation starting...")
            print(f"🎯 Domain: {domain} | Threshold: {confidence_threshold}%")
            
            # Handle different input formats
            sources = []
            if isinstance(research_data, list):
                # Direct list of sources
                sources = research_data
            elif isinstance(research_data, dict):
                # From research agent results
                if 'collected_data' in research_data:
                    sources = research_data.get('collected_data', [])
                elif 'data_collections' in research_data:
                    data_collections = research_data.get('data_collections', [])
                    for collection in data_collections:
                        collection_sources = collection.get('raw_search_results', [])
                        sources.extend(collection_sources)
            
            if not sources:
                print("⚠️ No sources to evaluate")
                return {
                    "status": "completed",
                    "agent": "enhanced_credibility_analyst_v2",
                    "results": {
                        "overall_credibility": "insufficient_data",
                        "evidence_strength": "none",
                        "credible_sources": [],
                        "analysis_summary": "No sources available for credibility analysis."
                    }
                }
            
            print(f"📊 Evaluating {len(sources)} sources...")
            
            # Enhanced source evaluation
            evaluated_sources = []
            total_bias_score = 0
            domain_expertise_scores = []
            
            for source in sources:
                # Multi-dimensional scoring
                multi_scores = self._calculate_multi_dimensional_score(source)
                source['multi_dimensional_scores'] = multi_scores
                
                # Overall credibility score (weighted average)
                overall_score = (
                    multi_scores['authority'] * 0.25 +
                    multi_scores['expertise'] * 0.20 +
                    multi_scores['transparency'] * 0.20 +
                    multi_scores['currency'] * 0.15 +
                    multi_scores['independence'] * 0.20
                )
                source['enhanced_credibility_score'] = overall_score
                
                # Domain expertise validation
                domain_score = self._validate_domain_expertise(source, domain)
                source['domain_expertise_score'] = domain_score
                domain_expertise_scores.append(domain_score)
                
                # Bias detection (already done in multi_dimensional_score)
                bias_score = source.get('bias_score', 0)
                total_bias_score += bias_score
                
                # Grade assignment
                if overall_score >= 85:
                    grade = 'A'
                elif overall_score >= 70:
                    grade = 'B'
                elif overall_score >= 50:
                    grade = 'C'
                else:
                    grade = 'D'
                
                source['enhanced_grade'] = grade
                evaluated_sources.append(source)
            
            # Filter by confidence threshold
            credible_sources = [s for s in evaluated_sources 
                              if s.get('enhanced_credibility_score', 0) >= confidence_threshold]
            
            filtered_count = len(sources) - len(credible_sources)
            
            print(f"🔍 Enhanced evaluation completed:")
            print(f"   📊 {len(credible_sources)} sources passed threshold ({confidence_threshold}%)")
            print(f"   🚫 {filtered_count} sources filtered out")
            print(f"   ⭐ Average domain expertise: {statistics.mean(domain_expertise_scores):.1f}")
            print(f"   🎯 Average bias score: {total_bias_score/len(sources):.1f}")
            
            # Consistency analysis
            consistency_analysis = self._perform_consistency_analysis(credible_sources)
            
            # Overall assessments
            if len(credible_sources) >= 3:
                evidence_strength = "Strong"
                overall_credibility = "High"
            elif len(credible_sources) >= 2:
                evidence_strength = "Moderate"
                overall_credibility = "Medium"
            elif len(credible_sources) >= 1:
                evidence_strength = "Limited"
                overall_credibility = "Low"
            else:
                evidence_strength = "Insufficient"
                overall_credibility = "Very Low"
            
            # Enhanced comprehensive summary
            analysis_summary = self._generate_enhanced_summary(credible_sources, {
                'consistency_analysis': consistency_analysis,
                'domain_expertise_scores': domain_expertise_scores,
                'bias_analysis': {'total_bias': total_bias_score, 'average_bias': total_bias_score/len(sources)}
            })
            
            return {
                "status": "completed",
                "agent": "enhanced_credibility_analyst_v2",
                "domain_analyzed": domain,
                "confidence_threshold_applied": confidence_threshold,
                "sources_evaluated": len(sources),
                "sources_after_threshold": len(credible_sources),
                "filtered_out_sources": filtered_count,
                "results": {
                    "overall_credibility": overall_credibility,
                    "evidence_strength": evidence_strength,
                    "consistency_score": consistency_analysis['consistency_score'],
                    "average_domain_expertise": statistics.mean(domain_expertise_scores) if domain_expertise_scores else 0,
                    "average_bias_score": total_bias_score/len(sources) if sources else 0,
                    "credible_sources": credible_sources,
                    "filtered_sources": [s for s in evaluated_sources if s not in credible_sources],
                    "consistency_analysis": consistency_analysis,
                    "enhanced_analysis_summary": analysis_summary,
                    "evaluation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "version": "2.0_enhanced"
                }
            }
            
        except Exception as e:
            print(f"❌ Enhanced Credibility Analyst Error: {str(e)}")
            return {
                "status": "error",
                "agent": "enhanced_credibility_analyst_v2",
                "error": str(e),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
