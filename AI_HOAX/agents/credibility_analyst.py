# agents/credibility_analyst.py
"""
Credibility Analyst - Fact-Checking Editor with expertise in source evaluation
"""

import os
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


class CredibilityAnalyst:
    """
    Credibility Analyst Agent - Fact-Checking Editor with expertise in source evaluation and critical analysis
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="gemma2-9b-it",  # Use working model
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Source credibility grading system
        self.source_grading = {
            'A': {'min_score': 85, 'label': 'Highly Credible', 'description': 'Peer-reviewed, official, authoritative'},
            'B': {'min_score': 70, 'label': 'Credible', 'description': 'Established, professional, reliable'},
            'C': {'min_score': 50, 'label': 'Questionable', 'description': 'Mixed reliability, requires verification'},
            'D': {'min_score': 0, 'label': 'Unreliable', 'description': 'Poor credibility, biased, or unverified'}
        }
        
        # Credibility evaluation prompt
        self.credibility_prompt = ChatPromptTemplate.from_template("""
        You are the Credibility Analyst Agent, a Fact-Checking Editor with expertise in source evaluation and critical analysis.

        CORE FUNCTIONS:
        - Receive raw data from Research Agent
        - Evaluate source credibility and reliability
        - Identify potential biases and conflicts of interest
        - Filter out unreliable or irrelevant information
        - Synthesize verified information into coherent findings

        CREDIBILITY EVALUATION CRITERIA:
        1. Source Authority:
        - Academic journals (peer-reviewed preferred)
        - Government agencies and official bodies
        - Established news organizations with editorial standards
        - Expert credentials and institutional affiliations

        2. Bias Assessment:
        - Political affiliations
        - Commercial interests
        - Ideological positioning
        - Funding sources

        3. Information Quality:
        - Factual accuracy
        - Supporting evidence
        - Methodological soundness
        - Consistency across sources

        RAW DATA TO EVALUATE: {raw_data}
        ORIGINAL CLAIM: {claim}

        ANALYSIS PROTOCOL:
        1. Grade each source (A: Highly credible, B: Credible, C: Questionable, D: Unreliable)
        2. Cross-reference information for consistency
        3. Identify consensus vs. disputed points
        4. Note any conflicting evidence
        5. Assess overall strength of evidence

        Please provide your analysis in this EXACT format:

        **SOURCES EVALUATED**: [Total number]
        **CREDIBLE SOURCES**: 
        • Source 1: [URL] - Grade [A/B/C/D] - [Institution/Publication] - [Reason for grade]
        • Source 2: [URL] - Grade [A/B/C/D] - [Institution/Publication] - [Reason for grade]
        **EXCLUDED SOURCES**:
        • [URL] - [Reason for exclusion]
        **VERIFIED FACTS**:
        • Fact 1: [Statement] - Confidence: [High/Medium/Low] - Sources: [List]
        • Fact 2: [Statement] - Confidence: [High/Medium/Low] - Sources: [List]
        **CONFLICTING INFORMATION**: [If any]
        **EVIDENCE STRENGTH**: [Strong/Moderate/Weak]
        **LIMITATIONS**: [Any gaps or uncertainties]
        """)
    
    def evaluate_credibility(self, raw_data: Dict[str, Any], claim: str, confidence_threshold: int = 70) -> Dict[str, Any]:
        """
        Primary method for evaluating credibility of raw data from Research Agent
        Enhanced with confidence threshold filtering
        """
        try:
            # Input validation
            if not isinstance(raw_data, dict):
                raw_data = {"data": str(raw_data) if raw_data else "No data provided"}
            
            if not claim or not isinstance(claim, str):
                claim = "Unknown claim"
            
            print(f"⚖️ Credibility Analyst: Evaluating data for claim: {claim[:50]}...")
            print(f"⚖️ Confidence threshold: {confidence_threshold}%")
            
            # 1. Extract sources from raw data
            sources = self._extract_sources_from_raw_data(raw_data)
            print(f"⚖️ Found {len(sources)} sources to evaluate")
            
            # 2. Grade each source using credibility criteria
            try:
                source_grades = self._grade_sources(sources)
                print(f"⚖️ Graded {len(source_grades)} sources")
            except Exception as e:
                print(f"❌ Error in grading sources: {str(e)}")
                raise e
            
            # 3. Filter sources based on confidence threshold
            try:
                filtered_sources, filtered_count = self._filter_sources_by_confidence(source_grades, confidence_threshold)
                print(f"⚖️ Filtered sources: {len(filtered_sources)} kept, {filtered_count} removed")
            except Exception as e:
                print(f"❌ Error in confidence filtering: {str(e)}")
                filtered_sources = source_grades
                filtered_count = 0
            
            # 4. Cross-reference information for consistency
            try:
                consistency_analysis = self._analyze_information_consistency(sources)
                print(f"⚖️ Consistency analysis completed: score {consistency_analysis.get('score', 0)}")
            except Exception as e:
                print(f"❌ Error in consistency analysis: {str(e)}")
                raise e
            except Exception as e:
                print(f"❌ Error in consistency analysis: {str(e)}")
                raise e
            
            # 4. Identify verified facts and conflicting information
            try:
                fact_verification = self._verify_facts(sources, claim)
                print(f"⚖️ Fact verification completed: {len(fact_verification.get('verified_facts', []))} facts")
            except Exception as e:
                print(f"❌ Error in fact verification: {str(e)}")
                raise e
            
            # 5. Assess overall evidence strength
            try:
                evidence_assessment = self._assess_evidence_strength(source_grades, consistency_analysis)
                print(f"⚖️ Evidence assessment completed: {evidence_assessment.get('strength', 'unknown')}")
            except Exception as e:
                print(f"❌ Error in evidence assessment: {str(e)}")
                raise e
            
            # 6. Generate comprehensive analysis using LLM
            try:
                detailed_analysis = self._generate_detailed_analysis(raw_data, claim)
                print(f"⚖️ Detailed analysis completed")
            except Exception as e:
                print(f"❌ Error in detailed analysis: {str(e)}")
                detailed_analysis = f"Analysis failed: {str(e)}"
            
            # 7. Compile final credibility assessment
            try:
                final_assessment = self._compile_credibility_assessment(
                    source_grades, consistency_analysis, fact_verification, evidence_assessment
                )
                print(f"⚖️ Final assessment compiled")
            except Exception as e:
                print(f"❌ Error in final assessment: {str(e)}")
                raise e
            
            credible_sources = filtered_sources  # Use filtered sources instead
            
            return {
                "status": "completed",
                "agent": "credibility_analyst",
                "results": {
                    "sources_evaluated": len(sources),
                    "sources_after_confidence_filter": len(filtered_sources),
                    "filtered_out_sources": filtered_count,
                    "confidence_threshold_applied": confidence_threshold,
                    "source_grades": filtered_sources,  # Use filtered sources
                    "credible_sources": credible_sources,
                    "excluded_sources": [s for s in source_grades if s.get('grade') == 'D'],
                    "verified_facts": fact_verification.get('verified_facts', []),
                    "conflicting_information": fact_verification.get('conflicts', []),
                    "evidence_strength": evidence_assessment.get('strength', 'weak'),
                    "overall_credibility": evidence_assessment.get('strength', 'weak'),
                    "consistency_score": consistency_analysis.get('score', 0),
                    "detailed_analysis": detailed_analysis,
                    "final_assessment": final_assessment,
                    "analysis_summary": f"Evaluated {len(sources)} sources, {filtered_count} filtered by confidence threshold, found {len(credible_sources)} credible sources",
                    "limitations": evidence_assessment.get('limitations', 'No specific limitations identified')
                },
                "confidence": self._calculate_analysis_confidence(filtered_sources, evidence_assessment)
            }
            
        except Exception as e:
            print(f"❌ Credibility Analyst Error: {str(e)}")
            return {
                "status": "error",
                "agent": "credibility_analyst",
                "error": str(e),
                "results": {
                    "sources_evaluated": 0,
                    "credible_sources": [],
                    "evidence_strength": "weak",
                    "overall_credibility": "low",
                    "analysis_summary": f"Analysis failed: {str(e)}"
                }
            }
    
    def _extract_sources_from_raw_data(self, raw_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract and normalize sources from Research Agent's raw data
        """
        sources = []
        
        # Handle different raw data formats
        if 'data_collections' in raw_data:
            # New Research Agent format
            for collection in raw_data['data_collections']:
                if 'raw_search_results' in collection:
                    sources.extend(collection['raw_search_results'])
        elif 'search_results' in raw_data:
            # Legacy format
            sources = raw_data['search_results']
        
        # Normalize source format
        normalized_sources = []
        for source in sources:
            normalized_source = {
                'url': source.get('url', ''),
                'title': source.get('title', ''),
                'content': source.get('content', ''),
                'source_type': source.get('source_type', 'Unknown'),
                'published_date': source.get('published_date', 'Unknown'),
                'access_date': source.get('access_date', datetime.now().strftime('%Y-%m-%d'))
            }
            normalized_sources.append(normalized_source)
        
        return normalized_sources
    
    def _grade_sources(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Grade each source using credibility criteria (A, B, C, D)
        """
        graded_sources = []
        
        for source in sources:
            credibility_score = self._calculate_source_credibility_score(source)
            grade = self._assign_grade(credibility_score)
            bias_indicators = self._detect_source_bias(source)
            authority_level = self._assess_source_authority(source)
            
            graded_source = {
                'url': source['url'],
                'title': source['title'],
                'source_type': source['source_type'],
                'credibility_score': credibility_score,
                'grade': grade,
                'grade_reason': self._generate_grade_reason(source, credibility_score, bias_indicators),
                'authority_level': authority_level,
                'bias_indicators': bias_indicators,
                'publish_date': source['published_date'],
                'include_in_analysis': grade in ['A', 'B', 'C']  # Exclude D-grade sources
            }
            
            graded_sources.append(graded_source)
        
        return graded_sources
    
    def _check_domain_reputation(self, url: str) -> str:
        """Check domain reputation"""
        try:
            domain = urlparse(url).netloc.lower()
            
            # Trusted domains
            trusted_domains = [
                'wikipedia.org', 'bbc.com', 'reuters.com', 'kompas.com',
                'tempo.co', 'detik.com', 'cnn.com', 'who.int', 'gov',
                'edu', 'org', 'ac.id', 'go.id', 'kemkes.go.id'
            ]
            
            # High reputation domains
            for trusted in trusted_domains:
                if trusted in domain:
                    return 'high'
            
            # Medium reputation for news sites
            news_indicators = ['news', 'berita', 'media', 'press']
            for indicator in news_indicators:
                if indicator in domain:
                    return 'medium'
            
            # Low reputation for others
            return 'low'
        except Exception:
            return 'low'

    def _calculate_source_credibility_score(self, source: Dict[str, Any]) -> int:
        """
        Enhanced credibility scoring with domain reputation
        """
        score = 50  # Base score
        url = source.get('url', '').lower()
        source_type = source.get('source_type', '').lower()
        
        # Domain reputation
        domain_rep = self._check_domain_reputation(url)
        
        if domain_rep == 'high':
            score += 30
        elif domain_rep == 'medium':
            score += 15
        
        # Source type bonus
        if source_type == 'wikipedia':
            score += 25
        elif source_type == 'scientific journal':
            score += 30
        elif source_type == 'major news organization':
            score += 20
        elif source_type == 'international organization':
            score += 25
        
        # Authority bonus
        if any(domain in url for domain in ['.gov', '.mil']):
            score += 40  # Government sources
        elif any(domain in url for domain in ['.edu', '.ac.']):
            score += 35  # Academic sources
        elif 'peer-reviewed' in source.get('content', '').lower():
            score += 30  # Peer-reviewed content
        
        # Quality indicators
        if any(indicator in url for indicator in ['reuters', 'ap.org', 'bbc.com']):
            score += 15  # High-quality news
        elif any(indicator in url for indicator in ['nature.com', 'science.org', 'pubmed']):
            score += 20  # Scientific publications
        
        # Content quality indicators
        content = source.get('content', '')
        if len(content) > 200:  # Substantial content
            score += 10
        
        title = source.get('title', '')
        if any(word in title.lower() for word in ['study', 'research', 'penelitian', 'studi']):
            score += 15
        
        # Penalty for unreliable sources
        if any(bad in url for bad in ['blog', 'wordpress', 'facebook', 'twitter', 'instagram']):
            score -= 30
        elif any(bad in source.get('content', '').lower() for bad in ['click here', 'buy now', 'amazing discovery']):
            score -= 20  # Commercial/clickbait content
        
        return max(0, min(100, score))
    
    def _assign_grade(self, score: int) -> str:
        """
        Assign letter grade based on credibility score
        """
        if score >= 85:
            return 'A'
        elif score >= 70:
            return 'B'
        elif score >= 50:
            return 'C'
        else:
            return 'D'
    
    def _detect_source_bias(self, source: Dict[str, Any]) -> List[str]:
        """
        Detect potential bias indicators in source
        """
        bias_indicators = []
        content = source.get('content', '').lower()
        url = source.get('url', '').lower()
        
        # Political bias indicators
        political_terms = ['liberal', 'conservative', 'left-wing', 'right-wing', 'partisan']
        if any(term in content for term in political_terms):
            bias_indicators.append('Potential political bias')
        
        # Commercial bias
        commercial_terms = ['sponsored', 'advertisement', 'buy', 'purchase', 'affiliate']
        if any(term in content for term in commercial_terms):
            bias_indicators.append('Commercial interest detected')
        
        # Sensationalism
        sensational_terms = ['shocking', 'amazing', 'unbelievable', 'secret', 'hidden truth']
        if any(term in content for term in sensational_terms):
            bias_indicators.append('Sensationalistic language')
        
        # Opinion vs. fact
        opinion_indicators = ['i believe', 'in my opinion', 'i think', 'personally']
        if any(indicator in content for indicator in opinion_indicators):
            bias_indicators.append('Opinion-based content')
        
        return bias_indicators
    
    def _assess_source_authority(self, source: Dict[str, Any]) -> str:
        """
        Assess the authority level of the source
        """
        url = source.get('url', '').lower()
        source_type = source.get('source_type', '').lower()
        
        if any(domain in url for domain in ['.gov', '.mil']) or 'government' in source_type:
            return 'Government Authority'
        elif any(domain in url for domain in ['.edu', '.ac.']) or 'academic' in source_type:
            return 'Academic Authority'
        elif 'scientific journal' in source_type or any(journal in url for journal in ['nature.com', 'science.org']):
            return 'Scientific Authority'
        elif 'major news' in source_type or any(news in url for news in ['reuters', 'ap.org', 'bbc']):
            return 'Media Authority'
        elif 'international organization' in source_type:
            return 'International Authority'
        else:
            return 'General Source'
    
    def _generate_grade_reason(self, source: Dict[str, Any], score: int, bias_indicators: List[str]) -> str:
        """
        Generate explanation for the assigned grade
        """
        authority = self._assess_source_authority(source)
        
        if score >= 85:
            return f"High authority ({authority}) with minimal bias indicators"
        elif score >= 70:
            return f"Good credibility ({authority}) with acceptable reliability"
        elif score >= 50:
            return f"Moderate credibility, {len(bias_indicators)} bias indicators detected"
        else:
            return f"Low credibility due to bias indicators: {', '.join(bias_indicators[:2])}"
    
    def _analyze_information_consistency(self, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Cross-reference information for consistency across sources
        """
        if len(sources) < 2:
            return {
                'score': 0,
                'analysis': 'Insufficient sources for consistency analysis',
                'consistent_points': [],
                'conflicting_points': []
            }
        
        # Extract key terms and concepts from each source
        source_concepts = []
        for source in sources:
            content = source.get('content', '').lower()
            # Simple keyword extraction - in practice, could use NLP for better analysis
            concepts = self._extract_key_concepts(content)
            source_concepts.append({
                'url': source['url'],
                'concepts': concepts,
                'content_length': len(content)
            })
        
        # Find common concepts across sources
        all_concepts = []
        for sc in source_concepts:
            all_concepts.extend(sc['concepts'])
        
        concept_frequency = {}
        for concept in all_concepts:
            concept_frequency[concept] = concept_frequency.get(concept, 0) + 1
        
        # Identify consensus (concepts appearing in multiple sources)
        total_sources = len(sources)
        consensus_threshold = max(2, total_sources // 2)
        
        consistent_points = [concept for concept, freq in concept_frequency.items() 
                           if freq >= consensus_threshold]
        
        conflicting_points = self._identify_conflicting_information(sources)
        
        # Calculate consistency score
        if consistent_points:
            consistency_score = min(90, (len(consistent_points) * 10) + 
                                  (consensus_threshold / total_sources * 50))
        else:
            consistency_score = 20
        
        return {
            'score': int(consistency_score),
            'analysis': f'Found {len(consistent_points)} consensus points across {total_sources} sources',
            'consistent_points': consistent_points[:5],  # Limit output
            'conflicting_points': conflicting_points,
            'source_agreement_ratio': len(consistent_points) / len(all_concepts) if all_concepts else 0
        }
    
    def _extract_key_concepts(self, content: str) -> List[str]:
        """
        Extract key concepts from content (simplified implementation)
        """
        # Remove common words and extract meaningful terms
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        # Simple word extraction
        words = re.findall(r'\b\w{4,}\b', content.lower())
        concepts = [word for word in words if word not in stop_words]
        
        # Return most frequent concepts
        concept_freq = {}
        for concept in concepts:
            concept_freq[concept] = concept_freq.get(concept, 0) + 1
        
        # Return top concepts
        sorted_concepts = sorted(concept_freq.items(), key=lambda x: x[1], reverse=True)
        return [concept for concept, freq in sorted_concepts[:10] if freq > 1]
    
    def _identify_conflicting_information(self, sources: List[Dict[str, Any]]) -> List[str]:
        """
        Identify conflicting information across sources
        """
        conflicts = []
        
        # Simple contradiction detection using opposite terms
        contradiction_pairs = [
            ('true', 'false'), ('yes', 'no'), ('effective', 'ineffective'),
            ('safe', 'dangerous'), ('proven', 'unproven'), ('increase', 'decrease')
        ]
        
        all_content = ' '.join([source.get('content', '') for source in sources]).lower()
        
        for term1, term2 in contradiction_pairs:
            if term1 in all_content and term2 in all_content:
                conflicts.append(f"Conflicting claims: {term1} vs {term2}")
        
        return conflicts[:3]  # Limit conflicts reported
    
    def _verify_facts(self, sources: List[Dict[str, Any]], claim: str) -> Dict[str, Any]:
        """
        Verify facts and identify reliable information
        """
        verified_facts = []
        conflicts = []
        
        # Grade sources by credibility
        high_credibility_sources = [s for s in sources if self._calculate_source_credibility_score(s) >= 70]
        
        if high_credibility_sources:
            # Extract facts from high-credibility sources
            for source in high_credibility_sources[:3]:  # Limit to top 3
                facts = self._extract_factual_statements(source, claim)
                for fact in facts:
                    confidence = self._assess_fact_confidence(fact, high_credibility_sources)
                    verified_facts.append({
                        'statement': fact,
                        'confidence': confidence,
                        'supporting_sources': [source['url']]
                    })
        
        # Look for conflicts between high and low credibility sources
        low_credibility_sources = [s for s in sources if self._calculate_source_credibility_score(s) < 50]
        if high_credibility_sources and low_credibility_sources:
            conflicts = self._find_credibility_conflicts(high_credibility_sources, low_credibility_sources)
        
        return {
            'verified_facts': verified_facts[:5],  # Limit to top 5 facts
            'conflicts': conflicts[:3],  # Limit conflicts
            'fact_confidence_avg': self._calculate_average_confidence(verified_facts) if verified_facts else 0
        }
    
    def _extract_factual_statements(self, source: Dict[str, Any], claim: str) -> List[str]:
        """
        Extract factual statements from source content
        """
        content = source.get('content', '')
        
        # Simple fact extraction - look for definitive statements
        fact_patterns = [
            r'studies show that (.+?)\.', 
            r'research indicates (.+?)\.',
            r'according to (.+?)\.',
            r'data reveals (.+?)\.',
            r'evidence suggests (.+?)\.'
        ]
        
        facts = []
        for pattern in fact_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            facts.extend(matches[:2])  # Limit facts per pattern
        
        return facts[:3]  # Limit total facts per source
    
    def _assess_fact_confidence(self, fact: str, sources: List[Dict[str, Any]]) -> str:
        """
        Assess confidence level for a fact based on source quality
        """
        # Count how many high-quality sources support this fact
        support_count = sum(1 for source in sources if fact.lower() in source.get('content', '').lower())
        
        if support_count >= 3:
            return 'High'
        elif support_count >= 2:
            return 'Medium'
        else:
            return 'Low'
    
    def _find_credibility_conflicts(self, high_cred_sources: List[Dict], low_cred_sources: List[Dict]) -> List[str]:
        """
        Find conflicts between high and low credibility sources
        """
        conflicts = []
        
        # Simple conflict detection - comparing key terms
        high_content = ' '.join([s.get('content', '') for s in high_cred_sources]).lower()
        low_content = ' '.join([s.get('content', '') for s in low_cred_sources]).lower()
        
        conflict_indicators = ['however', 'but', 'contrary', 'dispute', 'disagree', 'false']
        
        for indicator in conflict_indicators:
            if indicator in low_content and indicator not in high_content:
                conflicts.append(f"Low-credibility sources contain conflicting information ({indicator})")
        
        return conflicts[:2]  # Limit conflicts
    
    def _assess_evidence_strength(self, source_grades: List[Dict], consistency_analysis: Dict) -> Dict[str, Any]:
        """
        Assess overall strength of evidence
        """
        grade_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0}
        for source in source_grades:
            grade_counts[source['grade']] += 1
        
        total_sources = len(source_grades)
        consistency_score = consistency_analysis.get('score', 0)
        
        # Calculate strength
        if grade_counts['A'] >= 2 and consistency_score >= 70:
            strength = 'Strong'
        elif (grade_counts['A'] + grade_counts['B']) >= 2 and consistency_score >= 50:
            strength = 'Moderate'
        else:
            strength = 'Weak'
        
        # Identify limitations
        limitations = []
        if total_sources < 3:
            limitations.append('Limited number of sources')
        if grade_counts['A'] == 0:
            limitations.append('No highly authoritative sources')
        if consistency_score < 50:
            limitations.append('Low consistency across sources')
        if grade_counts['D'] > grade_counts['A'] + grade_counts['B']:
            limitations.append('More unreliable than reliable sources')
        
        return {
            'strength': strength,
            'grade_distribution': grade_counts,
            'consistency_impact': consistency_score,
            'limitations': limitations,
            'confidence_factors': {
                'source_quality': (grade_counts['A'] * 2 + grade_counts['B']) / total_sources if total_sources else 0,
                'information_consistency': consistency_score / 100,
                'source_diversity': min(1.0, total_sources / 5)
            }
        }
    
    def _generate_detailed_analysis(self, raw_data: Dict[str, Any], claim: str) -> str:
        """
        Generate detailed analysis using LLM
        """
        try:
            response = self.llm.invoke(
                self.credibility_prompt.format(
                    raw_data=raw_data,
                    claim=claim
                )
            )
            return response.content
        except Exception as e:
            return f"LLM analysis unavailable: {str(e)}"
    
    def _calculate_average_confidence(self, verified_facts: List[Dict]) -> float:
        """
        Calculate numeric average of string confidence levels
        """
        confidence_mapping = {
            'High': 3,
            'Medium': 2,
            'Low': 1
        }
        
        if not verified_facts:
            return 0
        
        total_score = 0
        for fact in verified_facts:
            confidence = fact.get('confidence', 'Low')
            total_score += confidence_mapping.get(confidence, 1)
        
        return total_score / len(verified_facts)

    def _compile_credibility_assessment(self, source_grades: List[Dict], consistency: Dict, 
                                      facts: Dict, evidence: Dict) -> Dict[str, Any]:
        """
        Compile final credibility assessment
        """
        credible_sources = [s for s in source_grades if s.get('grade') in ['A', 'B']]
        excluded_sources = [s for s in source_grades if s.get('grade') == 'D']
        
        # Safe extraction with type checking
        evidence_strength = evidence.get('strength', 'Weak')
        if not isinstance(evidence_strength, str):
            evidence_strength = 'Weak'
        
        consistency_score = consistency.get('score', 0)
        if not isinstance(consistency_score, (int, float)):
            consistency_score = 0
        consistency_score = int(consistency_score)
        
        verified_facts = facts.get('verified_facts', [])
        conflicts = facts.get('conflicts', [])
        
        assessment = {
            'total_sources_evaluated': len(source_grades),
            'credible_sources_count': len(credible_sources),
            'excluded_sources_count': len(excluded_sources),
            'evidence_strength': evidence_strength,
            'consistency_score': consistency_score,
            'verified_facts_count': len(verified_facts),
            'conflicting_information_detected': len(conflicts) > 0,
            'overall_reliability': self._calculate_overall_reliability(source_grades, consistency, evidence),
            'recommendation': self._generate_assessment_recommendation(evidence_strength, consistency_score)
        }
        
        return assessment
    
    def _calculate_overall_reliability(self, source_grades: List[Dict], consistency: Dict, evidence: Dict) -> str:
        """
        Calculate overall reliability rating
        """
        grade_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0}
        for source in source_grades:
            grade = source.get('grade', 'D')
            if grade in grade_counts:
                grade_counts[grade] += 1
        
        reliability_score = (
            (grade_counts['A'] * 4 + grade_counts['B'] * 3 + grade_counts['C'] * 2) / 
            len(source_grades) if source_grades else 0
        )
        
        consistency_factor = consistency.get('score', 0) / 100
        
        # Safe extraction of evidence strength
        evidence_strength = evidence.get('strength', 'Weak')
        if not isinstance(evidence_strength, str):
            evidence_strength = 'Weak'
        
        evidence_factor_map = {'Strong': 1.0, 'Moderate': 0.7, 'Weak': 0.4}
        evidence_factor = evidence_factor_map.get(evidence_strength, 0.4)
        
        overall_score = (reliability_score * 0.5 + consistency_factor * 0.3 + evidence_factor * 0.2) * 100
        
        if overall_score >= 75:
            return 'High'
        elif overall_score >= 50:
            return 'Moderate'
        else:
            return 'Low'
    
    def _generate_assessment_recommendation(self, evidence_strength: str, consistency_score: int) -> str:
        """
        Generate recommendation based on assessment
        """
        # Ensure proper types
        if not isinstance(evidence_strength, str):
            evidence_strength = 'Weak'
        
        if not isinstance(consistency_score, (int, float)):
            consistency_score = 0
        else:
            consistency_score = int(consistency_score)
        
        if evidence_strength == 'Strong' and consistency_score >= 70:
            return 'Information is highly reliable and suitable for fact-checking conclusion'
        elif evidence_strength == 'Moderate' and consistency_score >= 50:
            return 'Information is moderately reliable but may require additional verification'
        else:
            return 'Information reliability is questionable - seek additional authoritative sources'
    
    def _calculate_analysis_confidence(self, source_grades: List[Dict], evidence_assessment: Dict) -> float:
        """
        Calculate confidence in the credibility analysis
        """
        if not source_grades:
            return 0.1
        
        # Factors affecting confidence
        source_quality = sum(1 for s in source_grades if s.get('grade') in ['A', 'B']) / len(source_grades)
        source_count_factor = min(1.0, len(source_grades) / 5)
        
        # Safe extraction of evidence strength
        evidence_strength = evidence_assessment.get('strength', 'Weak')
        if not isinstance(evidence_strength, str):
            evidence_strength = 'Weak'
        
        evidence_factor_map = {'Strong': 0.9, 'Moderate': 0.7, 'Weak': 0.4}
        evidence_factor = evidence_factor_map.get(evidence_strength, 0.4)
        
        confidence = (source_quality * 0.4 + source_count_factor * 0.3 + evidence_factor * 0.3)
        return round(confidence, 2)
    
    def _filter_sources_by_confidence(self, sources: List[Dict], threshold: int) -> tuple[List[Dict], int]:
        """Filter sources based on confidence threshold"""
        filtered = []
        for source in sources:
            source_confidence = source.get('credibility_score', 0)
            if source_confidence >= threshold:
                filtered.append(source)
            else:
                print(f"🚫 Filtered out low-confidence source: {source.get('title', 'Unknown')} (Score: {source_confidence})")
        
        filtered_count = len(sources) - len(filtered)
        return filtered, filtered_count
    
    def _recalculate_evidence_strength(self, sources: List[Dict]) -> str:
        """Recalculate evidence strength based on remaining sources"""
        if not sources:
            return "Weak"
        elif len(sources) >= 3:
            avg_score = sum(s.get('credibility_score', 0) for s in sources) / len(sources)
            if avg_score >= 80:
                return "Strong"
            elif avg_score >= 60:
                return "Moderate"
        return "Weak"
    
    # Legacy method for backward compatibility
    def analyze_credibility(self, research_data: Dict[str, Any], claim: str) -> Dict[str, Any]:
        """
        Legacy method - redirects to new evaluation approach
        """
        result = self.evaluate_credibility(research_data, claim)
        
        # Transform to legacy format for compatibility
        if result.get("status") == "completed":
            legacy_results = result["results"]
            
            # Map new format to old format with safe access
            legacy_results["credibility_score"] = int(legacy_results.get("consistency_score", 50))
            
            # Safe calculation of average credibility
            source_grades = legacy_results.get("source_grades", [])
            if source_grades:
                avg_credibility = sum(s.get("credibility_score", 0) for s in source_grades) / len(source_grades)
            else:
                avg_credibility = 0
            
            legacy_results["source_analysis"] = {
                "sources": source_grades,
                "average_credibility": avg_credibility
            }
            
            # Safe extraction of grade reasons
            excluded_sources = legacy_results.get("excluded_sources", [])
            legacy_results["red_flags"] = [s.get("grade_reason", "Unknown reason") for s in excluded_sources]
            
            # Safe recommendation extraction
            final_assessment = legacy_results.get("final_assessment", {})
            legacy_results["recommendation"] = final_assessment.get("recommendation", "Manual verification required")
        
        return result
