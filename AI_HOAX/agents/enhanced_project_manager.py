# agents/enhanced_project_manager.py
"""
Enhanced Project Manager v2.0 - Advanced claim analysis and workflow orchestration
"""

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Enhanced with Complexity Analyzer
try:
    from .complexity_analyzer import ClaimComplexityAnalyzer
    COMPLEXITY_ANALYZER_AVAILABLE = True
    print("✅ Enhanced Complexity Analyzer imported successfully")
except ImportError as e:
    COMPLEXITY_ANALYZER_AVAILABLE = False
    print(f"⚠️ Enhanced Complexity Analyzer not available: {e}")

class EnhancedProjectManagerAgent:
    """
    Enhanced Project Manager Agent v2.0 - Advanced Editor-in-Chief with strategic analysis
    
    Key Improvements:
    - Advanced claim decomposition with semantic analysis
    - Multi-perspective research query generation
    - Enhanced complexity analysis integration
    - Strategic investigation planning
    - Cross-domain expertise coordination
    - Advanced workflow optimization
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="gemma2-9b-it",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Initialize Enhanced Complexity Analyzer
        if COMPLEXITY_ANALYZER_AVAILABLE:
            try:
                self.complexity_analyzer = ClaimComplexityAnalyzer()
                print("✅ Enhanced Project Manager initialized with Complexity Analyzer")
            except Exception as e:
                print(f"⚠️ Enhanced Complexity Analyzer initialization failed: {e}")
                self.complexity_analyzer = None
        else:
            self.complexity_analyzer = None
        
        # Enhanced claim analysis prompt with multi-perspective approach
        self.enhanced_analysis_prompt = ChatPromptTemplate.from_template("""
        You are the Enhanced Project Manager Agent v2.0, the Editor-in-Chief of an advanced fact-checking newsroom.

        ENHANCED CAPABILITIES:
        - Advanced claim decomposition with semantic analysis
        - Multi-perspective research strategy development
        - Strategic investigation planning based on complexity
        - Cross-domain expertise coordination
        - Comprehensive workflow optimization

        CLAIM TO ANALYZE: "{claim}"
        INVESTIGATION MODE: {investigation_mode}
        COMPLEXITY ANALYSIS: {complexity_insights}

        ADVANCED ANALYSIS PROTOCOL:
        1. **Semantic Claim Decomposition**:
           - Identify core factual assertions
           - Extract implicit assumptions and premises
           - Map logical dependencies between sub-claims
           - Identify potential points of contention

        2. **Multi-Perspective Research Strategy**:
           - Generate diverse research approaches
           - Consider opposing viewpoints and counterarguments
           - Plan evidence triangulation strategy
           - Identify key stakeholders and expert sources

        3. **Investigation Complexity Assessment**:
           - Evaluate required domain expertise
           - Assess investigation timeline and resources
           - Identify potential challenges and limitations
           - Plan risk mitigation strategies

        4. **Quality Assurance Framework**:
           - Establish verification standards
           - Define evidence quality thresholds
           - Plan consistency checking procedures
           - Set fact-checking validation criteria

        Provide response in this enhanced JSON format:
        {{
            "original_claim": "Restate user's claim exactly",
            "claim_type": "Primary domain (health/politics/science/finance/technology/social/etc.)",
            "secondary_domains": ["Additional relevant domains"],
            "complexity_assessment": "Simple/Moderate/Complex/Very Complex",
            "semantic_decomposition": {{
                "core_assertions": ["Primary factual claims"],
                "implicit_assumptions": ["Underlying assumptions"],
                "logical_dependencies": ["How sub-claims relate"],
                "contentious_points": ["Likely points of disagreement"]
            }},
            "multi_perspective_strategy": {{
                "primary_research_angles": ["Main investigation approaches"],
                "opposing_viewpoints": ["Counter-perspectives to consider"],
                "triangulation_plan": ["How to cross-verify evidence"],
                "expert_stakeholders": ["Key expert sources to consult"]
            }},
            "research_queries": {{
                "factual_verification": ["Direct fact-checking queries"],
                "context_analysis": ["Background and context queries"],
                "expert_opinions": ["Expert perspective queries"],
                "counter_evidence": ["Opposing evidence queries"]
            }},
            "investigation_strategy": {{
                "priority_level": "Critical/High/Medium/Low",
                "estimated_complexity": "Based on analysis",
                "required_expertise": ["Domain expertise needed"],
                "potential_challenges": ["Expected difficulties"],
                "success_criteria": "What constitutes thorough investigation"
            }},
            "quality_assurance": {{
                "verification_standards": ["Evidence quality standards"],
                "consistency_requirements": ["Cross-source validation needs"],
                "confidence_thresholds": "Recommended confidence levels",
                "validation_checkpoints": ["Key verification steps"]
            }},
            "editorial_guidance": "Strategic recommendations for investigation team"
        }}
        """)
        
        # Enhanced workflow coordination prompt
        self.enhanced_coordination_prompt = ChatPromptTemplate.from_template("""
        As Enhanced Editor-in-Chief v2.0, provide strategic coordination for the investigation workflow.
        
        Current Investigation State: {current_state}
        Claim Analysis Results: {claim_analysis}
        Investigation Mode: {investigation_mode}
        
        Provide enhanced coordination instructions in JSON format:
        {{
            "workflow_strategy": "Overall investigation approach",
            "agent_coordination": {{
                "research_agent_instructions": "Specific guidance for data collection",
                "credibility_analyst_instructions": "Focus areas for source evaluation",
                "report_writer_instructions": "Reporting standards and format"
            }},
            "quality_controls": ["Quality checkpoints throughout workflow"],
            "risk_mitigation": ["Strategies to handle potential issues"],
            "success_metrics": ["How to measure investigation success"],
            "timeline_optimization": "Recommended pacing and priorities"
        }}
        """)
    
    def _generate_enhanced_research_queries(self, claim: str, complexity_analysis: Dict) -> Dict[str, List[str]]:
        """Generate enhanced, multi-perspective research queries"""
        
        # Basic query generation based on claim
        base_query = claim.strip()
        
        # Domain-specific query enhancement
        domain = complexity_analysis.get('required_expertise', 'general')
        
        query_categories = {
            "factual_verification": [],
            "context_analysis": [],
            "expert_opinions": [],
            "counter_evidence": []
        }
        
        # Factual verification queries
        query_categories["factual_verification"].extend([
            f"{base_query} facts verification",
            f"{base_query} evidence research",
            f"is {base_query} true or false",
            f"{base_query} official sources"
        ])
        
        # Context analysis queries
        query_categories["context_analysis"].extend([
            f"{base_query} background context",
            f"{base_query} historical perspective",
            f"{base_query} current situation analysis",
            f"why {base_query} matters"
        ])
        
        # Expert opinion queries
        if domain == 'medical':
            query_categories["expert_opinions"].extend([
                f"{base_query} medical expert opinion",
                f"{base_query} clinical research",
                f"{base_query} healthcare professional perspective"
            ])
        elif domain == 'economic':
            query_categories["expert_opinions"].extend([
                f"{base_query} economist analysis",
                f"{base_query} financial expert view",
                f"{base_query} economic impact assessment"
            ])
        elif domain == 'political':
            query_categories["expert_opinions"].extend([
                f"{base_query} political analysis",
                f"{base_query} policy expert opinion",
                f"{base_query} government perspective"
            ])
        else:
            query_categories["expert_opinions"].extend([
                f"{base_query} expert analysis",
                f"{base_query} professional opinion",
                f"{base_query} specialist perspective"
            ])
        
        # Counter evidence queries
        query_categories["counter_evidence"].extend([
            f"{base_query} debunked false",
            f"{base_query} opposing evidence",
            f"criticism of {base_query}",
            f"{base_query} alternative explanation"
        ])
        
        # Limit queries based on investigation mode
        max_queries_per_category = {
            "Cepat": 2,
            "Standar": 3,
            "Mendalam": 4,
            "Otomatis": 3  # Will be determined by complexity
        }
        
        limit = max_queries_per_category.get("Standar", 3)  # Default
        
        for category in query_categories:
            query_categories[category] = query_categories[category][:limit]
        
        return query_categories
    
    def _perform_semantic_decomposition(self, claim: str) -> Dict[str, List[str]]:
        """Perform semantic decomposition of the claim"""
        
        # Simple heuristic-based decomposition (can be enhanced with NLP)
        claim_lower = claim.lower()
        words = claim.split()
        
        decomposition = {
            "core_assertions": [],
            "implicit_assumptions": [],
            "logical_dependencies": [],
            "contentious_points": []
        }
        
        # Core assertions - identify main factual claims
        if any(word in claim_lower for word in ['is', 'are', 'will', 'can', 'causes', 'leads to']):
            decomposition["core_assertions"].append(f"Primary assertion: {claim}")
        
        # Look for causal relationships
        if any(phrase in claim_lower for phrase in ['because', 'due to', 'causes', 'leads to', 'results in']):
            decomposition["core_assertions"].append("Causal relationship claimed")
        
        # Look for comparative statements
        if any(word in claim_lower for word in ['more', 'less', 'better', 'worse', 'than', 'compared']):
            decomposition["core_assertions"].append("Comparative claim made")
        
        # Implicit assumptions
        if any(word in claim_lower for word in ['should', 'must', 'need', 'important']):
            decomposition["implicit_assumptions"].append("Normative assumption present")
        
        if any(word in claim_lower for word in ['all', 'every', 'always', 'never', 'none']):
            decomposition["implicit_assumptions"].append("Universal quantification used")
        
        # Contentious points
        controversial_topics = ['vaccine', 'covid', 'climate', 'politics', 'government', 'conspiracy']
        if any(topic in claim_lower for topic in controversial_topics):
            decomposition["contentious_points"].append("Potentially controversial topic")
        
        if any(word in claim_lower for word in ['secret', 'hidden', 'cover-up', 'conspiracy']):
            decomposition["contentious_points"].append("Conspiracy-related claim")
        
        # Logical dependencies
        if 'if' in claim_lower or 'when' in claim_lower:
            decomposition["logical_dependencies"].append("Conditional relationship present")
        
        if len(words) > 15:
            decomposition["logical_dependencies"].append("Complex multi-part claim requiring breakdown")
        
        return decomposition
    
    def analyze_claim(self, claim: str, investigation_mode: str = "Standar") -> Dict[str, Any]:
        """
        Enhanced claim analysis with advanced decomposition and strategy development
        
        Args:
            claim: The claim to analyze
            investigation_mode: Investigation mode - "Otomatis", "Cepat", "Standar", or "Mendalam"
        """
        try:
            print("🧠 Enhanced Project Manager v2.0: Advanced claim analysis starting...")
            print(f"🎯 Investigation Mode: {investigation_mode}")
            
            # Perform enhanced complexity analysis
            complexity_analysis = None
            if self.complexity_analyzer:
                try:
                    complexity_analysis = self.complexity_analyzer.analyze_claim_complexity(claim)
                    if complexity_analysis and 'complexity_score' in complexity_analysis:
                        print(f"📊 Enhanced Complexity Score: {complexity_analysis.get('complexity_score', 'N/A')}")
                        print(f"🎯 Enhanced Recommended Threshold: {complexity_analysis.get('confidence_adjustment', {}).get('suggested_threshold', 'N/A')}%")
                    else:
                        print("⚠️ Enhanced complexity analysis returned invalid result")
                        complexity_analysis = None
                except Exception as comp_error:
                    print(f"⚠️ Enhanced complexity analysis failed: {comp_error}")
                    complexity_analysis = None
            
            # Handle "Otomatis" mode - auto-select based on complexity
            final_investigation_mode = investigation_mode
            if investigation_mode == "Otomatis" and complexity_analysis:
                complexity_score = complexity_analysis.get('complexity_score', 0)
                if complexity_score >= 7.0:
                    final_investigation_mode = "Mendalam"
                    print(f"🤖 Enhanced Auto-selected: Mendalam (Score: {complexity_score})")
                elif complexity_score >= 5.0:
                    final_investigation_mode = "Standar"
                    print(f"🤖 Enhanced Auto-selected: Standar (Score: {complexity_score})")
                else:
                    final_investigation_mode = "Cepat"
                    print(f"🤖 Enhanced Auto-selected: Cepat (Score: {complexity_score})")
            elif investigation_mode == "Otomatis":
                final_investigation_mode = "Standar"
                print("🤖 Enhanced Auto-selected: Standar (fallback - no complexity analysis)")
            
            # Prepare complexity insights for LLM
            complexity_insights = json.dumps(complexity_analysis) if complexity_analysis else "No complexity analysis available"
            
            # Enhanced LLM analysis
            response = self.llm.invoke(self.enhanced_analysis_prompt.format(
                claim=claim,
                investigation_mode=final_investigation_mode,
                complexity_insights=complexity_insights
            ))
            
            # Parse LLM response
            enhanced_analysis = self._parse_json_response(response.content)
            
            # Validate and enhance analysis
            enhanced_analysis = self._validate_enhanced_analysis(enhanced_analysis, claim)
            
            # Generate enhanced research queries
            if not enhanced_analysis.get('research_queries'):
                enhanced_analysis['research_queries'] = self._generate_enhanced_research_queries(claim, complexity_analysis or {})
            
            # Perform semantic decomposition if not provided by LLM
            if not enhanced_analysis.get('semantic_decomposition'):
                enhanced_analysis['semantic_decomposition'] = self._perform_semantic_decomposition(claim)
            
            # Flatten research queries for workflow compatibility
            flat_research_queries = []
            for category, queries in enhanced_analysis.get('research_queries', {}).items():
                flat_research_queries.extend(queries)
            
            print(f"✅ Enhanced analysis completed:")
            print(f"   🎯 Final mode: {final_investigation_mode}")
            print(f"   📝 Research queries generated: {len(flat_research_queries)}")
            print(f"   🧠 Semantic decomposition completed")
            print(f"   ⚖️ Multi-perspective strategy developed")
            
            return {
                'status': 'completed',
                'version': '2.0_enhanced',
                'analysis': enhanced_analysis,
                'complexity_analysis': complexity_analysis,
                'research_queries': flat_research_queries,
                'enhanced_research_queries': enhanced_analysis.get('research_queries', {}),
                'investigation_strategy': enhanced_analysis.get('investigation_strategy', {}),
                'recommended_confidence_threshold': complexity_analysis.get('confidence_adjustment', {}).get('suggested_threshold', 70) if complexity_analysis else 70,
                'investigation_mode': final_investigation_mode,
                'mode_selection_method': 'auto' if investigation_mode == "Otomatis" else 'manual',
                'semantic_decomposition': enhanced_analysis.get('semantic_decomposition', {}),
                'multi_perspective_strategy': enhanced_analysis.get('multi_perspective_strategy', {}),
                'quality_assurance': enhanced_analysis.get('quality_assurance', {})
            }
            
        except Exception as e:
            print(f"❌ Enhanced Project Manager Error: {str(e)}")
            # Enhanced fallback analysis
            fallback_analysis = self._create_enhanced_fallback_analysis(claim, str(e), investigation_mode)
            
            return {
                'status': 'error',
                'version': '2.0_enhanced',
                'error': str(e),
                'analysis': fallback_analysis,
                'complexity_analysis': complexity_analysis,
                'investigation_mode': final_investigation_mode if 'final_investigation_mode' in locals() else investigation_mode,
                'mode_selection_method': 'auto' if investigation_mode == "Otomatis" else 'manual'
            }
    
    def _parse_json_response(self, response_content: str) -> Dict[str, Any]:
        """Enhanced JSON parsing with better error handling"""
        try:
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
            print(f"⚠️ Enhanced JSON parsing failed: {e}")
            return self._extract_fallback_info(response_content)
    
    def _extract_fallback_info(self, content: str) -> Dict[str, Any]:
        """Enhanced fallback information extraction"""
        return {
            "original_claim": "Unable to parse claim",
            "claim_type": "unknown", 
            "complexity_assessment": "moderate",
            "semantic_decomposition": {
                "core_assertions": ["Analysis parsing failed"],
                "implicit_assumptions": [],
                "logical_dependencies": [],
                "contentious_points": []
            },
            "research_queries": {
                "factual_verification": [content[:100] if content else "basic verification"],
                "context_analysis": [],
                "expert_opinions": [],
                "counter_evidence": []
            },
            "investigation_strategy": {
                "priority_level": "medium",
                "required_expertise": ["general"],
                "potential_challenges": ["parsing_error"]
            }
        }
    
    def _validate_enhanced_analysis(self, analysis: Dict[str, Any], claim: str) -> Dict[str, Any]:
        """Validate and enhance the analysis results"""
        
        # Ensure required fields exist
        required_fields = [
            'original_claim', 'claim_type', 'complexity_assessment', 
            'semantic_decomposition', 'research_queries', 'investigation_strategy'
        ]
        
        for field in required_fields:
            if field not in analysis:
                analysis[field] = {}
        
        # Validate claim
        if not analysis.get('original_claim'):
            analysis['original_claim'] = claim
        
        # Validate research queries structure
        if not isinstance(analysis.get('research_queries'), dict):
            analysis['research_queries'] = {
                "factual_verification": [claim + " verification"],
                "context_analysis": [claim + " context"],
                "expert_opinions": [claim + " expert opinion"],
                "counter_evidence": [claim + " opposing evidence"]
            }
        
        return analysis
    
    def _create_enhanced_fallback_analysis(self, claim: str, error: str, investigation_mode: str) -> Dict[str, Any]:
        """Create enhanced fallback analysis when LLM fails"""
        
        return {
            "original_claim": claim,
            "claim_type": "unknown",
            "secondary_domains": [],
            "complexity_assessment": "moderate",
            "semantic_decomposition": {
                "core_assertions": [claim],
                "implicit_assumptions": ["Analysis failed - using basic approach"],
                "logical_dependencies": [],
                "contentious_points": ["Unable to determine due to parsing error"]
            },
            "multi_perspective_strategy": {
                "primary_research_angles": ["Basic fact verification"],
                "opposing_viewpoints": ["Counter-evidence search"],
                "triangulation_plan": ["Cross-source validation"],
                "expert_stakeholders": ["Domain experts"]
            },
            "research_queries": {
                "factual_verification": [claim + " facts", claim + " verification"],
                "context_analysis": [claim + " background"],
                "expert_opinions": [claim + " expert opinion"],
                "counter_evidence": [claim + " false", claim + " debunked"]
            },
            "investigation_strategy": {
                "priority_level": "medium",
                "estimated_complexity": "unknown_due_to_error",
                "required_expertise": ["general"],
                "potential_challenges": [f"LLM parsing error: {error}"],
                "success_criteria": "Basic fact verification completion"
            },
            "quality_assurance": {
                "verification_standards": ["Multiple source confirmation"],
                "consistency_requirements": ["Cross-source agreement"],
                "confidence_thresholds": "70% minimum",
                "validation_checkpoints": ["Source credibility check"]
            },
            "editorial_guidance": f"Fallback analysis due to error: {error}. Proceed with standard investigation protocols."
        }
