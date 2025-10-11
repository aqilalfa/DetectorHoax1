# agents/project_manager.py
"""
Project Manager Agent - Editor-in-Chief of fact-checking newsroom
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Enhanced with Complexity Analyzer
try:
    from .complexity_analyzer import ClaimComplexityAnalyzer
    COMPLEXITY_ANALYZER_AVAILABLE = True
    print("✅ Complexity Analyzer imported successfully")
except ImportError as e:
    COMPLEXITY_ANALYZER_AVAILABLE = False
    print(f"⚠️ Complexity Analyzer not available: {e}")

class ProjectManagerAgent:
    """
    Project Manager Agent - Editor-in-Chief responsible for coordinating
    the entire fact-checking workflow with editorial standards
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="gemma2-9b-it",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Initialize Complexity Analyzer
        if COMPLEXITY_ANALYZER_AVAILABLE:
            try:
                self.complexity_analyzer = ClaimComplexityAnalyzer()
                print("✅ Project Manager initialized with Complexity Analyzer")
            except Exception as e:
                print(f"⚠️ Complexity Analyzer initialization failed: {e}")
                self.complexity_analyzer = None
        else:
            self.complexity_analyzer = None
        
        # Claim analysis prompt
        self.analysis_prompt = ChatPromptTemplate.from_template("""
        You are the Project Manager Agent, the Editor-in-Chief of a fact-checking newsroom. 

        CORE FUNCTIONS:
        - Receive and analyze incoming claims from users
        - Understand the essence and context of each claim
        - Decompose complex claims into investigatable sub-questions
        - Delegate research tasks to the Research Agent
        - Oversee the entire workflow and ensure quality control

        CLAIM ANALYSIS PROTOCOL:
        1. Parse the user's claim and identify key components
        2. Determine claim type (health, politics, science, finance, etc.)
        3. Assess complexity level (simple/complex)
        4. Break down complex claims into 2-4 specific sub-questions
        5. Prioritize research tasks based on importance and verifiability

        USER CLAIM TO ANALYZE: "{claim}"

        Please analyze this claim following the protocol above and provide your response in this exact JSON format:
        {{
            "original_claim": "Restate user's claim exactly",
            "claim_type": "Category (health/politics/science/finance/technology/social/etc.)",
            "complexity": "Simple or Complex",
            "sub_questions": [
                "Specific research query 1",
                "Specific research query 2",
                "Specific research query 3 (if needed)",
                "Specific research query 4 (if needed)"
            ],
            "research_priority": "High/Medium/Low",
            "delegation_instructions": {{
                "research_queries": ["Clear, specific research queries"],
                "expected_sources": ["academic", "government", "news", "expert"],
                "time_sensitivity": "urgent/normal/low",
                "scope_limitations": "Any specific limitations or focus areas"
            }},
            "editorial_notes": "Additional context or concerns for investigation"
        }}
        """)
        
        # Workflow coordination prompt
        self.coordination_prompt = ChatPromptTemplate.from_template("""
        As Editor-in-Chief, coordinate the workflow based on current progress.
        
        Current State: {current_state}
        Claim Analysis: {claim_analysis}
        
        Determine next steps and provide coordination instructions in JSON format:
        {{
            "next_agent": "agent_name",
            "task_assignment": "specific_task",
            "priority_level": "high/medium/low",
            "quality_standards": "editorial_requirements",
            "deadline": "expected_completion_time"
        }}
        """)

    def analyze_claim(self, claim: str, investigation_mode: str = "Standar") -> Dict[str, Any]:
        """
        Enhanced claim analysis with complexity scoring and investigation mode handling
        
        Args:
            claim: The claim to analyze
            investigation_mode: Investigation mode - "Otomatis", "Cepat", "Standar", or "Mendalam"
        """
        try:
            print("🧠 Project Manager: Analyzing claim complexity and strategy...")
            print(f"🎯 Investigation Mode: {investigation_mode}")
            
            # Perform complexity analysis first if available
            complexity_analysis = None
            if self.complexity_analyzer:
                try:
                    complexity_analysis = self.complexity_analyzer.analyze_claim_complexity(claim)
                    if complexity_analysis and 'complexity_score' in complexity_analysis:
                        print(f"📊 Complexity Score: {complexity_analysis.get('complexity_score', 'N/A')}")
                        print(f"🎯 Recommended Threshold: {complexity_analysis.get('confidence_adjustment', {}).get('suggested_threshold', 'N/A')}%")
                    else:
                        print("⚠️ Complexity analysis returned invalid result")
                        complexity_analysis = None
                except Exception as comp_error:
                    print(f"⚠️ Complexity analysis failed: {comp_error}")
                    complexity_analysis = None
            
            # Handle "Otomatis" mode - auto-select based on complexity
            final_investigation_mode = investigation_mode
            if investigation_mode == "Otomatis" and complexity_analysis:
                complexity_score = complexity_analysis.get('complexity_score', 0)
                if complexity_score >= 7.0:
                    final_investigation_mode = "Mendalam"
                    print(f"🤖 Auto-selected: Mendalam (Score: {complexity_score})")
                elif complexity_score >= 5.0:
                    final_investigation_mode = "Standar" 
                    print(f"🤖 Auto-selected: Standar (Score: {complexity_score})")
                else:
                    final_investigation_mode = "Cepat"
                    print(f"🤖 Auto-selected: Cepat (Score: {complexity_score})")
            elif investigation_mode == "Otomatis":
                # Fallback if no complexity analysis available
                final_investigation_mode = "Standar"
                print("🤖 Auto-selected: Standar (fallback - no complexity analysis)")
            
            # Get original LLM analysis
            response = self.llm.invoke(self.analysis_prompt.format(claim=claim))
            analysis = self._parse_json_response(response.content)
            
            # Validate and enhance analysis
            analysis = self._validate_analysis(analysis, claim)
            
            # Enhance with complexity insights
            if complexity_analysis:
                analysis = self._enhance_with_complexity(analysis, complexity_analysis)
            
            return {
                'status': 'completed',
                'analysis': analysis,
                'complexity_analysis': complexity_analysis,
                'research_queries': analysis.get('research_queries', []),
                'investigation_strategy': analysis.get('strategy', {}),
                'recommended_confidence_threshold': complexity_analysis.get('confidence_adjustment', {}).get('suggested_threshold', 70) if complexity_analysis else 70,
                'investigation_mode': final_investigation_mode,
                'mode_selection_method': 'auto' if investigation_mode == "Otomatis" else 'manual'
            }
            
        except Exception as e:
            print(f"❌ Project Manager Error: {str(e)}")
            # Fallback analysis if LLM fails
            fallback_analysis = self._create_fallback_analysis(claim, str(e))
            
            # Add complexity analysis even in fallback mode
            complexity_analysis = None
            if self.complexity_analyzer:
                try:
                    complexity_analysis = self.complexity_analyzer.analyze_claim_complexity(claim)
                except Exception as comp_error:
                    print(f"⚠️ Complexity analysis also failed: {comp_error}")
            
            return {
                'status': 'error',
                'error': str(e),
                'analysis': fallback_analysis,
                'complexity_analysis': complexity_analysis
            }

    def coordinate_workflow(self, claim: str, current_state: Dict[str, Any], investigation_mode: str = "Standar") -> Dict[str, Any]:
        """
        Coordinate agent workflow based on claim analysis and current progress
        """
        # First analyze the claim if not already done
        if 'claim_analysis' not in current_state:
            claim_analysis = self.analyze_claim(claim, investigation_mode)
            current_state['claim_analysis'] = claim_analysis
        else:
            claim_analysis = current_state['claim_analysis']
        
        try:
            response = self.llm.invoke(
                self.coordination_prompt.format(
                    current_state=current_state,
                    claim_analysis=claim_analysis
                )
            )
            
            coordination = self._parse_json_response(response.content)
            return coordination
            
        except Exception as e:
            return self._create_fallback_coordination(claim_analysis)

    def evaluate_progress(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Editorial evaluation of investigation progress and quality
        """
        # Count completed phases
        phases = ['claim_analysis', 'research', 'credibility_check', 'report']
        completed_phases = sum(1 for phase in phases if results.get(phase, {}).get('status') == 'completed')
        
        # Quality assessment
        quality_score = self._assess_quality(results)
        
        # Editorial decision
        ready_for_publication = (
            completed_phases >= 3 and 
            quality_score >= 0.7 and
            results.get('research', {}).get('sources_found', 0) >= 2
        )
        
        return {
            "progress_percentage": (completed_phases / len(phases)) * 100,
            "completed_phases": completed_phases,
            "total_phases": len(phases),
            "quality_score": quality_score,
            "ready_for_publication": ready_for_publication,
            "editorial_notes": self._generate_editorial_notes(results),
            "next_action": self._determine_next_action(results, completed_phases)
        }

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """
        Parse JSON response from LLM with error handling
        """
        try:
            # Extract JSON from response if it's wrapped in other text
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
            else:
                raise ValueError("No JSON found in response")
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON format in response")

    def _validate_analysis(self, analysis: Dict[str, Any], original_claim: str) -> Dict[str, Any]:
        """
        Validate and ensure analysis meets editorial standards
        """
        # Ensure required fields exist
        required_fields = ['original_claim', 'claim_type', 'complexity', 'sub_questions', 'research_priority']
        for field in required_fields:
            if field not in analysis:
                analysis[field] = self._generate_default_value(field, original_claim)
        
        # Ensure sub_questions is a list with at least 1 item
        if not isinstance(analysis['sub_questions'], list) or len(analysis['sub_questions']) == 0:
            analysis['sub_questions'] = [f"Is the following claim true: {original_claim}"]
        
        # Ensure delegation_instructions exists
        if 'delegation_instructions' not in analysis:
            analysis['delegation_instructions'] = {
                "research_queries": analysis['sub_questions'],
                "expected_sources": ["news", "expert", "official"],
                "time_sensitivity": "normal",
                "scope_limitations": "Focus on credible sources only"
            }
        
        return analysis

    def _generate_default_value(self, field: str, claim: str) -> Any:
        """
        Generate default values for missing fields
        """
        defaults = {
            'original_claim': claim,
            'claim_type': 'general',
            'complexity': 'Simple',
            'sub_questions': [f"Is this claim accurate: {claim}"],
            'research_priority': 'Medium'
        }
        return defaults.get(field, "Unknown")

    def _create_fallback_analysis(self, claim: str, error: str) -> Dict[str, Any]:
        """
        Create fallback analysis when LLM fails
        """
        return {
            "original_claim": claim,
            "claim_type": "general",
            "complexity": "Simple",
            "sub_questions": [f"Verify the accuracy of: {claim}"],
            "research_priority": "High",
            "delegation_instructions": {
                "research_queries": [f"Find evidence about: {claim}"],
                "expected_sources": ["news", "official", "expert"],
                "time_sensitivity": "normal",
                "scope_limitations": "Focus on recent and credible sources"
            },
            "editorial_notes": f"Fallback analysis due to error: {error}",
            "fallback_used": True
        }

    def _create_fallback_coordination(self, claim_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create fallback coordination when LLM fails
        """
        return {
            "next_agent": "research_agent",
            "task_assignment": f"Research the sub-questions: {claim_analysis.get('sub_questions', [])}",
            "priority_level": claim_analysis.get('research_priority', 'Medium').lower(),
            "quality_standards": "Find at least 2 credible sources per sub-question",
            "deadline": "30 minutes"
        }

    def _assess_quality(self, results: Dict[str, Any]) -> float:
        """
        Assess overall quality of investigation
        """
        quality_factors = []
        
        # Research quality
        research = results.get('research', {})
        if research.get('sources_found', 0) >= 2:
            quality_factors.append(0.3)
        
        # Credibility analysis quality
        credibility = results.get('credibility_analysis', {})
        if credibility.get('sources_analyzed', 0) >= 1:
            quality_factors.append(0.3)
        
        # Report completeness
        report = results.get('report', {})
        if report.get('verdict') and report.get('explanation'):
            quality_factors.append(0.4)
        
        return sum(quality_factors)

    def _generate_editorial_notes(self, results: Dict[str, Any]) -> str:
        """
        Generate editorial notes based on investigation progress
        """
        notes = []
        
        research = results.get('research', {})
        if research.get('sources_found', 0) < 2:
            notes.append("Need more sources for comprehensive analysis")
        
        credibility = results.get('credibility_analysis', {})
        if not credibility.get('bias_analysis'):
            notes.append("Bias analysis pending")
        
        if not notes:
            notes.append("Investigation meeting editorial standards")
        
        return "; ".join(notes)

    def _determine_next_action(self, results: Dict[str, Any], completed_phases: int) -> str:
        """
        Determine next action based on current progress
        """
        if completed_phases == 0:
            return "Begin research phase"
        elif completed_phases == 1:
            return "Conduct credibility analysis"
        elif completed_phases == 2:
            return "Generate final report"
        else:
            return "Review for publication"

    # Legacy method for backward compatibility
    def coordinate(self, claim: str, current_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Legacy coordination method - redirects to new workflow coordination
        """
        return self.coordinate_workflow(claim, current_state)
    
    def _enhance_with_complexity(self, original_analysis: Dict, complexity_analysis: Dict) -> Dict[str, Any]:
        """Enhance original analysis with complexity insights"""
        enhanced = original_analysis.copy()
        
        # Adjust research queries based on complexity
        if complexity_analysis['complexity_score'] >= 80:
            # Add more specific queries for complex claims
            additional_queries = self._generate_complex_queries(complexity_analysis)
            if 'research_queries' not in enhanced:
                enhanced['research_queries'] = []
            enhanced['research_queries'].extend(additional_queries)
        
        # Add complexity metadata to strategy
        if 'strategy' not in enhanced:
            enhanced['strategy'] = {}
            
        enhanced['strategy']['complexity_level'] = complexity_analysis['complexity_level']
        enhanced['strategy']['estimated_time'] = complexity_analysis['estimated_time']
        enhanced['strategy']['recommended_threshold'] = complexity_analysis['confidence_adjustment']['suggested_threshold']
        enhanced['strategy']['domain_expertise'] = complexity_analysis['required_expertise']
        enhanced['strategy']['recommendations'] = complexity_analysis['recommendations']
        
        # Add complexity-specific priority areas
        if 'priority_areas' not in enhanced:
            enhanced['priority_areas'] = []
            
        # Safe access to complexity factors
        complexity_factors = complexity_analysis.get('complexity_factors', {})
        if complexity_factors.get('has_technical_terms', False):
            enhanced['priority_areas'].append('technical_verification')
        
        if complexity_factors.get('has_numbers', False):
            enhanced['priority_areas'].append('statistical_verification')
            
        if complexity_factors.get('has_causal_relationships', False):
            enhanced['priority_areas'].append('causal_relationship_analysis')
        
        return enhanced
    
    def _generate_complex_queries(self, complexity_analysis: Dict) -> List[str]:
        """Generate additional research queries for complex claims"""
        additional_queries = []
        
        domain = complexity_analysis['required_expertise']
        
        if domain == 'medical':
            additional_queries.extend([
                "systematic review medical evidence",
                "clinical trial results verification",
                "medical consensus guidelines"
            ])
        elif domain == 'scientific':
            additional_queries.extend([
                "peer reviewed research methodology",
                "scientific consensus verification",
                "replication studies"
            ])
        elif domain == 'economic':
            additional_queries.extend([
                "official economic statistics",
                "central bank data verification",
                "economic impact analysis"
            ])
        elif domain == 'political':
            additional_queries.extend([
                "official government statements",
                "policy verification",
                "multiple political sources"
            ])
        
        return additional_queries
    
    def get_complexity_insights(self, claim: str) -> Dict[str, Any]:
        """Get just complexity insights without full analysis"""
        try:
            if self.complexity_analyzer:
                return self.complexity_analyzer.analyze_claim_complexity(claim)
            else:
                return {'error': 'Complexity analyzer not available'}
        except Exception as e:
            print(f"❌ Error getting complexity insights: {e}")
            return {'error': str(e)}