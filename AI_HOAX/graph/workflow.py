# graph/workflow.py
"""
Multi-Agent Workflow Orchestration using LangGraph
"""

from typing import Dict, Any
from datetime import datetime
try:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolExecutor
    LANGGRAPH_AVAILABLE = True
except ImportError:
    print("Warning: LangGraph not available. Using simplified workflow.")
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    END = None
    ToolExecutor = None

from graph.state import FactCheckState
from agents.enhanced_project_manager import EnhancedProjectManagerAgent
from agents.enhanced_research_agent import EnhancedResearchAgent

# Memory system integration
try:
    from memory import MemorySystem
    MEMORY_AVAILABLE = True
    print("✅ Memory system available for workflow")
except ImportError:
    MEMORY_AVAILABLE = False
    print("⚠️ Memory system not available")
from agents.enhanced_credibility_analyst import EnhancedCredibilityAnalyst
from agents.enhanced_report_writer import EnhancedReportWriter

class FactCheckWorkflow:
    """
    Orchestrates the multi-agent fact-checking workflow
    """
    
    def __init__(self, enable_memory: bool = True):
        # Initialize all enhanced agents
        self.project_manager = EnhancedProjectManagerAgent()
        self.research_agent = EnhancedResearchAgent()
        self.credibility_analyst = EnhancedCredibilityAnalyst()
        self.report_writer = EnhancedReportWriter()
        
        print("✅ Enhanced Agents v2.0 initialized in workflow")
        
        # Initialize memory system
        self.enable_memory = enable_memory and MEMORY_AVAILABLE
        if self.enable_memory:
            try:
                self.memory_system = MemorySystem()
                print("✅ Memory system initialized in workflow")
            except Exception as e:
                print(f"⚠️ Memory system disabled due to error: {e}")
                self.memory_system = None
                self.enable_memory = False
        else:
            self.memory_system = None
            print("ℹ️ Memory system disabled")
        
        # Build the workflow graph
        self.workflow = self._build_workflow()
        
        # Progress callback for real-time updates
        self.progress_callback = None
    
    def set_progress_callback(self, callback_func):
        """
        Set progress callback function for real-time updates
        """
        self.progress_callback = callback_func

    def _update_progress(self, message: str, percentage: float = None):
        """
        Update progress if callback is set
        """
        if hasattr(self, 'progress_callback') and self.progress_callback:
            self.progress_callback(message, percentage)
    
    def _build_workflow(self):
        """
        Build the fact-checking workflow graph with conditional edge conditions
        """
        if not LANGGRAPH_AVAILABLE:
            print("Using simplified sequential workflow")
            return None
        
        # Create the state graph
        workflow = StateGraph(FactCheckState)
        
        # Node 1: start_node - Project Manager Agent
        workflow.add_node("start_node", self._project_manager_node)
        
        # Node 2: research_node - Research Agent  
        workflow.add_node("research_node", self._research_agent_node)
        
        # Node 3: analysis_node - Credibility Analyst Agent
        workflow.add_node("analysis_node", self._credibility_analyst_node)
        
        # Node 4: writing_node - Report Writer Agent
        workflow.add_node("writing_node", self._report_writer_node)
        
        # Node 5: quality_check - Final validation
        workflow.add_node("quality_check", self._quality_check_node)
        
        # Node 6: end_node - Output delivery
        workflow.add_node("end_node", self._end_node)
        
        # Define the workflow edges with conditional routing
        workflow.set_entry_point("start_node")
        
        # 1. start → research (Always after claim decomposition)
        workflow.add_edge("start_node", "research_node")
        
        # 2. research → analysis (When sufficient data collected)
        workflow.add_conditional_edges(
            "research_node",
            self._research_completion_router,
            {
                "sufficient_data": "analysis_node",
                "need_more_data": "research_node"  # Loop back for more data
            }
        )
        
        # 3. analysis → research OR analysis → writing (Conditional)
        workflow.add_conditional_edges(
            "analysis_node",
            self._analysis_completion_router,
            {
                "verification_complete": "writing_node",
                "need_more_data": "research_node"  # Loop back if more data needed
            }
        )
        
        # 4. writing → quality_check (Always after report generation)
        workflow.add_edge("writing_node", "quality_check")
        
        # 5. quality_check → end OR quality_check → writing (Conditional)
        workflow.add_conditional_edges(
            "quality_check",
            self._quality_check_router,
            {
                "quality_met": "end_node",
                "need_revision": "writing_node"  # Loop back if revisions needed
            }
        )
        
        workflow.add_edge("end_node", END)
        
        return workflow.compile()
    
    # Node 1: Project Manager Agent - Claim analysis and task delegation
    def _project_manager_node(self, state: FactCheckState) -> Dict[str, Any]:
        """
        Enhanced Project Manager node with complexity analysis
        """
        try:
            self._update_progress("🎯 Project Manager analyzing claim and complexity...", 10)
            
            # Analyze the claim with complexity scoring
            investigation_mode = state.get("investigation_mode", "Standar")
            analysis = self.project_manager.analyze_claim(state["claim"], investigation_mode)
            
            # Update state with analysis
            state["claim_analysis"] = analysis.get('analysis', analysis)
            state["current_agent"] = "project_manager"
            state["workflow_stage"] = "claim_analysis_completed"
            
            # Store complexity analysis if available
            complexity_analysis = analysis.get('complexity_analysis')
            if complexity_analysis:
                print(f"📊 Complexity Score: {complexity_analysis.get('complexity_score', 'N/A')}")
                print(f"🎯 Recommended Threshold: {complexity_analysis.get('confidence_adjustment', {}).get('suggested_threshold', 'N/A')}%")
                print(f"⏱️ Estimated Time: {complexity_analysis.get('estimated_time', {}).get('total_formatted', 'N/A')}")
            
            # Add to agent results with complexity information
            state["agent_results"]["project_manager"] = {
                "status": analysis.get('status', 'completed'),
                "analysis": analysis.get('analysis', analysis),
                "complexity_analysis": complexity_analysis,
                "sub_questions": analysis.get('analysis', analysis).get("sub_questions", []),
                "research_queries": analysis.get("research_queries", []),
                "recommended_confidence_threshold": analysis.get('recommended_confidence_threshold', 70)
            }
            
            state["messages"].append({
                "agent": "project_manager",
                "action": "claim_analyzed_with_complexity",
                "details": f"Complexity: {complexity_analysis.get('complexity_score', 'N/A')}, Queries: {len(analysis.get('research_queries', []))}",
                "timestamp": self._get_timestamp()
            })
            
            self._update_progress("✅ Project Manager completed analysis", 25)
            return state
            
        except Exception as e:
            state["errors"].append(f"Project Manager error: {str(e)}")
            state["workflow_stage"] = "error"
            self._update_progress(f"❌ Project Manager error: {str(e)}", 25)
            return state
    
    # Node 2: Research Agent - Data collection
    def _research_agent_node(self, state: FactCheckState) -> Dict[str, Any]:
        """
        Research node: Research Agent collects raw data based on PM's queries
        """
        try:
            self._update_progress("🔍 Research Agent collecting data...", 35)
            
            # Get research queries from project manager results
            project_manager_results = state.get("agent_results", {}).get("project_manager", {})
            research_queries = project_manager_results.get("research_queries", [])
            
            # Fallback if no research queries found
            if not research_queries:
                claim_analysis = state.get("claim_analysis", {})
                research_queries = claim_analysis.get("research_queries", [])
                
            # Final fallback to the original claim
            if not research_queries:
                research_queries = [state["claim"]]
            
            # Collect data using all queries at once (more efficient)
            self._update_progress(f"🔍 Researching {len(research_queries)} queries...", 35)
            research_result = self.research_agent.collect_data(research_queries, state["claim"])
            
            # Compile research results
            research_results = {
                "status": research_result.get("status", "completed"),
                "data_collections": research_result.get("data_collections", []),
                "total_queries": research_result.get("total_queries", len(research_queries)),
                "total_sources": research_result.get("total_sources", 0),
                "queries_processed": research_queries
            }
            
            state["research_data"] = research_results
            state["current_agent"] = "research_agent"
            state["workflow_stage"] = "research_completed"
            state["agent_results"]["research_agent"] = research_results
            
            state["messages"].append({
                "agent": "research_agent", 
                "action": "data_collected",
                "details": f"Collected {research_results['total_sources']} sources from {len(research_queries)} queries",
                "timestamp": self._get_timestamp()
            })
            
            self._update_progress(f"✅ Research completed: {research_results['total_sources']} sources found", 50)
            return state
            
        except Exception as e:
            state["errors"].append(f"Research Agent error: {str(e)}")
            state["workflow_stage"] = "error"
            self._update_progress(f"❌ Research Agent error: {str(e)}", 50)
            return state
    
    # Node 3: Credibility Analyst Agent - Source evaluation and fact verification
    def _credibility_analyst_node(self, state: FactCheckState) -> Dict[str, Any]:
        """
        Analysis node: Credibility Analyst evaluates sources and verifies facts
        """
        try:
            self._update_progress("⚖️ Credibility Analyst evaluating sources...", 60)
            
            research_data = state.get("research_data", {})
            claim = state["claim"]
            
            # Evaluate credibility of collected data
            credibility_results = self.credibility_analyst.evaluate_credibility(research_data, claim)
            
            state["credibility_analysis"] = credibility_results
            state["current_agent"] = "credibility_analyst"
            state["workflow_stage"] = "analysis_completed"
            state["agent_results"]["credibility_analyst"] = credibility_results
            
            # Extract key metrics for progress tracking
            if credibility_results.get("status") == "completed":
                results = credibility_results.get("results", {})
                credible_sources = len(results.get("credible_sources", []))
                evidence_strength = results.get("evidence_strength", "Unknown")
                
                state["messages"].append({
                    "agent": "credibility_analyst",
                    "action": "sources_analyzed", 
                    "details": f"Found {credible_sources} credible sources, Evidence: {evidence_strength}",
                    "timestamp": self._get_timestamp()
                })
                
                self._update_progress(f"✅ Analysis completed: {credible_sources} credible sources, {evidence_strength} evidence", 75)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Credibility Analyst error: {str(e)}")
            state["workflow_stage"] = "error"
            self._update_progress(f"❌ Credibility Analyst error: {str(e)}", 75)
            return state
    
    # Node 4: Report Writer Agent - Indonesian fact-check report generation
    def _report_writer_node(self, state: FactCheckState) -> Dict[str, Any]:
        """
        Writing node: Enhanced Report Writer creates final Indonesian fact-check report
        """
        try:
            claim = state["claim"]
            all_results = state["agent_results"]
            
            # Generate the enhanced final report
            report_results = self.report_writer.write_enhanced_report(all_results, claim)
            
            state["final_report"] = report_results
            state["current_agent"] = "report_writer"
            state["workflow_stage"] = "report_completed"
            state["agent_results"]["report_writer"] = report_results
            
            # Extract verdict and confidence for tracking
            if report_results.get("status") == "completed":
                report = report_results.get("report", {})
                verdict = report.get("verdict", "Unknown")
                confidence = report.get("confidence_score", 0)
                
                state["messages"].append({
                    "agent": "report_writer",
                    "action": "report_generated",
                    "details": f"Verdict: {verdict}, Confidence: {confidence}%",
                    "timestamp": self._get_timestamp()
                })
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Report Writer error: {str(e)}")
            state["workflow_stage"] = "error"
            return state
    
    # Node 5: Quality Check - Final validation
    def _quality_check_node(self, state: FactCheckState) -> Dict[str, Any]:
        """
        Quality check: Validate the investigation meets editorial standards
        """
        try:
            # Use Project Manager's evaluation capabilities
            evaluation = self.project_manager.evaluate_progress(state["agent_results"])
            
            state["quality_evaluation"] = evaluation
            state["current_agent"] = "quality_check"
            state["workflow_stage"] = "quality_checked"
            
            # Determine if quality standards are met
            ready_for_publication = evaluation.get("ready_for_publication", False)
            quality_score = evaluation.get("quality_score", 0)
            
            state["quality_passed"] = ready_for_publication
            state["quality_score"] = quality_score
            
            state["messages"].append({
                "agent": "quality_check",
                "action": "quality_evaluated",
                "details": f"Quality Score: {quality_score:.1f}, Ready: {ready_for_publication}",
                "timestamp": self._get_timestamp()
            })
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Quality Check error: {str(e)}")
            state["workflow_stage"] = "error"
            return state
    
    # Node 6: End Node - Output delivery
    def _end_node(self, state: FactCheckState) -> Dict[str, Any]:
        """
        End node: Finalize output and prepare for delivery
        """
        state["workflow_stage"] = "completed"
        state["current_agent"] = "workflow_completed"
        state["completion_time"] = self._get_timestamp()
        
        # Calculate final metrics
        total_agents = len([k for k in state["agent_results"].keys() if k != "quality_check"])
        successful_agents = len([v for v in state["agent_results"].values() 
                               if v.get("status") == "completed"])
        
        state["final_metrics"] = {
            "total_agents_executed": total_agents,
            "successful_agents": successful_agents,
            "total_sources_analyzed": self._count_total_sources(state),
            "workflow_success_rate": successful_agents / total_agents if total_agents > 0 else 0,
            "quality_score": state.get("quality_score", 0)
        }
        
        state["messages"].append({
            "agent": "workflow",
            "action": "completed",
            "details": f"Fact-check completed with {successful_agents}/{total_agents} agents successful",
            "timestamp": self._get_timestamp()
        })
        
        return state
    
    # Router Methods for Conditional Edges
    def _research_completion_router(self, state: FactCheckState) -> str:
        """
        Determine if research has collected sufficient data
        """
        research_data = state.get("research_data", {})
        total_sources = research_data.get("total_sources", 0)
        
        # Criteria for sufficient data: minimum 3 sources
        if total_sources >= 3:
            return "sufficient_data"
        else:
            return "need_more_data"
    
    def _analysis_completion_router(self, state: FactCheckState) -> str:
        """
        Determine if analysis is complete or needs more data
        """
        credibility_analysis = state.get("credibility_analysis", {})
        
        if credibility_analysis.get("status") == "completed":
            results = credibility_analysis.get("results", {})
            credible_sources = len(results.get("credible_sources", []))
            
            # Need at least 2 credible sources for verification complete
            if credible_sources >= 2:
                return "verification_complete"
            else:
                return "need_more_data"
        else:
            return "need_more_data"
    
    # Quality Check Router - Enhanced for conditional routing
    def _quality_check_router(self, state: FactCheckState) -> str:
        """
        Route based on quality check results
        """
        if state.get("workflow_stage") == "error":
            return "quality_met"  # End on error
        
        quality_passed = state.get("quality_passed", False)
        quality_score = state.get("quality_score", 0)
        
        if quality_passed and quality_score >= 0.7:
            return "quality_met"
        else:
            return "need_revision"  # Need report revisions
    
    def _get_timestamp(self) -> str:
        """Get current timestamp for logging"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def _count_total_sources(self, state: FactCheckState) -> int:
        """Count total sources processed across all agents"""
        research_data = state.get("research_data", {})
        return research_data.get("total_sources", 0)
    
    # Main execution method
    def run_fact_check(self, claim: str) -> Dict[str, Any]:
        """
        Execute the complete fact-checking workflow
        """
        if LANGGRAPH_AVAILABLE and self.workflow:
            return self._run_with_langgraph(claim)
        else:
            return self._run_simple_workflow(claim)
    
    def _run_with_langgraph(self, claim: str) -> Dict[str, Any]:
        """Run with LangGraph workflow"""
        # Initialize state
        initial_state = FactCheckState(
            claim=claim,
            current_agent="starting",
            workflow_stage="initialized",
            agent_results={},
            messages=[{
                "agent": "workflow",
                "action": "started",
                "details": f"Beginning fact-check for: {claim[:100]}...",
                "timestamp": self._get_timestamp()
            }],
            errors=[]
        )
        
        # Execute the workflow
        final_state = self.workflow.invoke(initial_state)
        
        return final_state
    
    def _run_simple_workflow(self, claim: str, investigation_mode: str = "Standar", confidence_threshold: int = 70) -> Dict[str, Any]:
        """Simple sequential workflow fallback with configurable investigation mode"""
        print(f"Running simple sequential workflow with {investigation_mode} mode...")
        
        # Initialize state with investigation mode
        state = {
            "claim": claim,
            "current_agent": "starting",
            "workflow_stage": "initialized",
            "investigation_mode": investigation_mode,
            "confidence_threshold": confidence_threshold,
            "agent_results": {},
            "messages": [],
            "errors": []
        }
        
        try:
            # Step 1: Project Manager
            print("Step 1: Project Manager analysis...")
            # Ensure claim is a string
            claim_str = str(claim) if claim else "Unknown claim"
            investigation_mode = state.get("investigation_mode", "Standar")
            pm_result = self.project_manager.analyze_claim(claim_str, investigation_mode)
            
            # Store with correct structure for UI display
            final_mode = pm_result.get('investigation_mode', investigation_mode)  # Use final selected mode
            state["agent_results"]["project_manager"] = {
                "status": pm_result.get('status', 'completed'),
                "analysis": pm_result.get('analysis', pm_result),  # Extract analysis from pm_result
                "complexity_analysis": pm_result.get('complexity_analysis'),
                "sub_questions": pm_result.get('analysis', pm_result).get("sub_questions", []),
                "research_queries": pm_result.get("research_queries", [claim_str]),
                "recommended_confidence_threshold": pm_result.get('recommended_confidence_threshold', 70),
                "investigation_mode": final_mode,
                "mode_selection_method": pm_result.get('mode_selection_method', 'manual')
            }
            state["claim_analysis"] = pm_result.get('analysis', pm_result)
            # Update state with final investigation mode (in case of "Otomatis" auto-selection)
            state["investigation_mode"] = final_mode
            
            # Step 2: Research Agent
            print(f"Step 2: Research Agent data collection with {final_mode} mode...")
            research_queries = pm_result.get("research_queries", [claim_str])
            research_result = self.research_agent.collect_data(research_queries, claim_str, final_mode)
            state["agent_results"]["research_agent"] = research_result
            state["research_data"] = research_result
            
            # Step 3: Credibility Analyst
            print("Step 3: Credibility analysis...")
            confidence_threshold = state.get("confidence_threshold", 70)
            credibility_result = self.credibility_analyst.evaluate_credibility(research_result, claim_str, confidence_threshold)
            state["agent_results"]["credibility_analyst"] = credibility_result
            state["credibility_analysis"] = credibility_result
            
            # Step 4: Enhanced Report Writer
            print("Step 4: Enhanced report generation...")
            report_result = self.report_writer.write_enhanced_report(state["agent_results"], claim_str, confidence_threshold)
            state["agent_results"]["report_writer"] = report_result
            state["final_report"] = report_result
            
            # Extract and set final confidence from report results
            if report_result.get("status") == "completed":
                report = report_result.get("report", {})
                final_confidence = report.get("confidence_score", 0)
                final_verdict = report.get("verdict", "TIDAK_DAPAT_DIVERIFIKASI")
                
                # Set confidence and verdict in state for UI display
                state["final_confidence"] = final_confidence
                state["final_verdict"] = final_verdict
                
                print(f"📊 Final confidence extracted: {final_confidence}%")
                print(f"📋 Final verdict: {final_verdict}")
            
            state["workflow_stage"] = "completed"
            
            # Set completion time
            state["completion_time"] = datetime.now()
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Workflow error: {str(e)}")
            state["workflow_stage"] = "error"
            return state
    
    def get_workflow_status(self, state: FactCheckState) -> Dict[str, Any]:
        """
        Get current workflow status for real-time updates
        """
        return {
            "current_stage": state.get("workflow_stage", "unknown"),
            "current_agent": state.get("current_agent", "none"),
            "progress_percentage": self._calculate_progress(state),
            "agents_completed": len([k for k, v in state.get("agent_results", {}).items() 
                                   if v.get("status") == "completed"]),
            "total_agents": 4,  # PM, Research, Credibility, Report Writer
            "recent_messages": state.get("messages", [])[-3:],  # Last 3 messages
            "errors": state.get("errors", []),
            "quality_score": state.get("quality_score", 0)
        }
    
    def _calculate_progress(self, state: FactCheckState) -> float:
        """Calculate workflow progress percentage"""
        stage_progress = {
            "initialized": 0,
            "claim_analysis_completed": 25,
            "research_completed": 50,
            "analysis_completed": 75,
            "report_completed": 90,
            "quality_checked": 95,
            "completed": 100,
            "error": 0
        }
        
        current_stage = state.get("workflow_stage", "initialized")
        return stage_progress.get(current_stage, 0)
    
    def run_investigation_sync(self, claim: str, investigation_id: str = None, confidence_threshold: int = 70, investigation_mode: str = "Standar") -> FactCheckState:
        """
        Run synchronous investigation with memory integration and investigation mode
        """
        from graph.state import FactCheckState
        from datetime import datetime
        
        # Check for similar claims if memory is enabled
        similar_claims = []
        if self.enable_memory and self.memory_system:
            try:
                similar_claims = self.memory_system.find_similar_claims(claim, limit=3)
                if similar_claims:
                    print(f"🧠 Found {len(similar_claims)} similar claims from memory")
            except Exception as e:
                print(f"⚠️ Error finding similar claims: {e}")
        
        # Create initial state with proper initialization
        initial_state = FactCheckState(
            claim=claim,
            current_agent="starting",
            workflow_stage="initialized",
            investigation_id=investigation_id or f"inv_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            confidence_threshold=confidence_threshold,
            agent_results={},
            total_agents=4,
            start_time=datetime.now(),  # Set start time when investigation begins
            messages=[{
                "agent": "workflow",
                "action": "started",
                "details": f"Beginning fact-check for: {claim[:100]}... (Confidence Threshold: {confidence_threshold}%)",
                "timestamp": self._get_timestamp()
            }],
            errors=[]
        )
        
        # Add similar claims info to messages if found
        if similar_claims:
            initial_state.messages.append({
                "agent": "memory_system",
                "action": "similar_claims_found",
                "details": f"Found {len(similar_claims)} similar claims in memory",
                "timestamp": self._get_timestamp()
            })
        
        # Run the fact-check using the simple workflow with investigation mode
        result = self._run_simple_workflow(claim, investigation_mode, confidence_threshold)
        
        # Update the state object with results
        initial_state.workflow_stage = result.get("workflow_stage", "completed")
        initial_state.current_agent = result.get("current_agent", "completed")
        initial_state.agent_results = result.get("agent_results", {})
        initial_state.messages = result.get("messages", [])
        initial_state.errors = result.get("errors", [])
        initial_state.final_report = result.get("final_report")
        initial_state.credibility_analysis = result.get("credibility_analysis")
        initial_state.research_data = result.get("research_data")
        initial_state.claim_analysis = result.get("claim_analysis")
        initial_state.completion_time = result.get("completion_time")
        
        # Import VerificationResult at the beginning for verdict mapping
        from graph.state import VerificationResult
        
        # Extract and set final confidence and verdict from report results
        final_confidence = result.get("final_confidence", 0)
        final_verdict = result.get("final_verdict", "TIDAK_DAPAT_DIVERIFIKASI") 
        
        # If not set in result, try to extract from final_report
        if final_confidence == 0 and initial_state.final_report:
            report_data = initial_state.final_report
            if isinstance(report_data, dict):
                if "report" in report_data:
                    report = report_data["report"]
                    final_confidence = report.get("confidence_score", 0)
                    final_verdict = report.get("verdict", "TIDAK_DAPAT_DIVERIFIKASI")
                else:
                    # Report data might be directly the report
                    final_confidence = report_data.get("confidence_score", 0)
                    final_verdict = report_data.get("verdict", "TIDAK_DAPAT_DIVERIFIKASI")
        
        # Set the extracted values in state
        initial_state.final_confidence = final_confidence
        if hasattr(initial_state, 'final_verdict'):
            # Convert string verdict to enum
            verdict_mapping = {
                "BENAR": VerificationResult.FAKTA,
                "SALAH": VerificationResult.HOAX, 
                "MENYESATKAN": VerificationResult.HOAX,
                "TIDAK_DAPAT_DIVERIFIKASI": VerificationResult.TIDAK_DAPAT_DIVERIFIKASI,
                "SEBAGIAN_BENAR": VerificationResult.FAKTA
            }
            initial_state.final_verdict = verdict_mapping.get(final_verdict, VerificationResult.TIDAK_DAPAT_DIVERIFIKASI)
        
        print(f"🔍 State updated with final_confidence: {final_confidence}% and verdict: {final_verdict}")
        
        # Update agent completion tracking
        for agent_name, agent_result in initial_state.agent_results.items():
            if isinstance(agent_result, dict) and agent_result.get("status") == "completed":
                if agent_name not in initial_state.agents_completed:
                    initial_state.agents_completed.append(agent_name)
        
        # Store results in memory if enabled and investigation was successful
        memory_id = None
        if self.enable_memory and self.memory_system and initial_state.workflow_stage == "completed":
            try:
                investigation_data = {
                    'agent_results': initial_state.agent_results,
                    'final_report': initial_state.final_report,
                    'credibility_analysis': initial_state.credibility_analysis,
                    'research_data': initial_state.research_data,
                    'metadata': {
                        'processing_time': len(initial_state.messages),  # Simple metric
                        'confidence_threshold': confidence_threshold
                    }
                }
                memory_id = self.memory_system.store_investigation(claim, investigation_data)
                if memory_id:
                    print(f"🧠 Investigation stored in memory: {memory_id}")
                    initial_state.messages.append({
                        "agent": "memory_system",
                        "action": "investigation_stored",
                        "details": f"Investigation stored with ID: {memory_id}",
                        "timestamp": self._get_timestamp()
                    })
            except Exception as e:
                print(f"⚠️ Error storing investigation in memory: {e}")
        
        # Add memory-related data to state
        initial_state.similar_claims = similar_claims
        initial_state.memory_id = memory_id
        
        return initial_state
    
    def store_user_feedback(self, memory_id: str, feedback_type: str, comment: str = None) -> bool:
        """Store user feedback for learning"""
        if self.enable_memory and self.memory_system and memory_id:
            return self.memory_system.store_user_feedback(
                memory_id, feedback_type, comment=comment
            )
        return False
    
    def get_learning_insights(self) -> Dict[str, Any]:
        """Get learning insights from memory system"""
        if self.enable_memory and self.memory_system:
            return self.memory_system.get_learning_insights()
        return {
            'total_claims': 0,
            'total_investigations': 0,
            'common_verdicts': {},
            'top_credible_domains': {},
            'feedback_stats': {}
        }
    
    def get_enhanced_credibility_score(self, domain: str) -> int:
        """Get credibility score enhanced by learning"""
        base_score = 50  # Default base score
        
        if self.enable_memory and self.memory_system:
            learned_data = self.memory_system.get_source_credibility(domain)
            if learned_data.get('learned'):
                # Use learned score if available
                learned_score = learned_data['credibility_score']
                usage_count = learned_data['usage_count']
                
                # Weight learned score more heavily with more usage
                weight = min(0.8, usage_count * 0.1)
                final_score = (1 - weight) * base_score + weight * learned_score
                return int(final_score)
        
        return base_score