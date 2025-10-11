# graph/state.py
"""
State management untuk sistem multi-agent cek fakta
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class InvestigationStatus(Enum):
    """Status investigasi"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ERROR = "error"

class VerificationResult(Enum):
    """Hasil verifikasi"""
    FAKTA = "FAKTA"
    HOAX = "HOAX"
    TIDAK_DAPAT_DIVERIFIKASI = "TIDAK_DAPAT_DIVERIFIKASI"
    PENDING = "PENDING"

@dataclass
class AgentResult:
    """Hasil dari satu agent"""
    agent_name: str
    status: InvestigationStatus
    results: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    execution_time: Optional[float] = None
    error_message: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class FactCheckState:
    """
    State utama untuk sistem multi-agent cek fakta
    Menyimpan semua informasi tentang investigasi yang sedang berjalan
    """
    
    # Input utama
    claim: str = ""
    user_input: str = ""
    confidence_threshold: int = 70  # Add confidence threshold support
    investigation_mode: str = "Standar"  # Add investigation mode support
    
    # Status investigasi
    investigation_status: InvestigationStatus = InvestigationStatus.PENDING
    current_agent: Optional[str] = None
    next_agent: Optional[str] = None
    
    # Workflow management (for compatibility with workflow.py)
    workflow_stage: str = "initialized"
    investigation_id: Optional[str] = None
    
    # State data for workflow compatibility
    claim_analysis: Optional[Dict[str, Any]] = None
    research_data: Optional[Dict[str, Any]] = None
    credibility_analysis: Optional[Dict[str, Any]] = None
    final_report: Optional[Dict[str, Any]] = None
    quality_evaluation: Optional[Dict[str, Any]] = None
    quality_passed: Optional[bool] = None
    quality_score: Optional[float] = None
    messages: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    start_time: Optional[datetime] = None
    completion_time: Optional[datetime] = None
    final_metrics: Optional[Dict[str, Any]] = None
    
    # Memory & Learning System fields
    similar_claims: List[Dict[str, Any]] = field(default_factory=list)
    memory_id: Optional[str] = None
    
    # Hasil dari setiap agent
    agent_results: Dict[str, AgentResult] = field(default_factory=dict)
    
    # Hasil akhir
    final_verdict: VerificationResult = VerificationResult.PENDING
    final_confidence: float = 0.0
    end_time: Optional[datetime] = None
    
    # Context dan instruksi
    context: Dict[str, Any] = field(default_factory=dict)
    agent_instructions: Dict[str, str] = field(default_factory=dict)
    
    # Progress tracking
    agents_completed: List[str] = field(default_factory=list)
    agents_failed: List[str] = field(default_factory=list)
    total_agents: int = 0
    
    def add_agent_result(self, agent_name: str, result: AgentResult) -> None:
        """
        Menambahkan hasil dari agent
        """
        self.agent_results[agent_name] = result
        
        if result.status == InvestigationStatus.COMPLETED:
            if agent_name not in self.agents_completed:
                self.agents_completed.append(agent_name)
        elif result.status == InvestigationStatus.ERROR:
            if agent_name not in self.agents_failed:
                self.agents_failed.append(agent_name)
    
    def get_agent_result(self, agent_name: str) -> Optional[AgentResult]:
        """
        Mendapatkan hasil dari agent tertentu
        """
        return self.agent_results.get(agent_name)
    
    def is_agent_completed(self, agent_name: str) -> bool:
        """
        Cek apakah agent sudah selesai
        """
        return agent_name in self.agents_completed
    
    def is_agent_failed(self, agent_name: str) -> bool:
        """
        Cek apakah agent gagal
        """
        return agent_name in self.agents_failed
    
    def get_completion_percentage(self) -> float:
        """
        Mendapatkan persentase penyelesaian
        """
        if self.total_agents == 0:
            return 0.0
        return (len(self.agents_completed) / self.total_agents) * 100
    
    def is_investigation_complete(self) -> bool:
        """
        Cek apakah investigasi sudah selesai
        """
        # Investigasi selesai jika semua agent selesai atau minimal agent kritis selesai
        critical_agents = ["research_agent", "credibility_analyst"]
        critical_completed = all(self.is_agent_completed(agent) for agent in critical_agents)
        
        return (
            len(self.agents_completed) >= 2 and critical_completed
        ) or len(self.agents_completed) == self.total_agents
    
    def can_generate_report(self) -> bool:
        """
        Cek apakah sudah bisa generate laporan
        """
        # Bisa generate laporan jika minimal research_agent selesai
        return self.is_agent_completed("research_agent")
    
    def get_next_agent_priority(self) -> Optional[str]:
        """
        Menentukan agent mana yang harus dijalankan selanjutnya
        """
        # Prioritas agent berdasarkan dependency
        agent_priority = [
            "research_agent",
            "credibility_analyst", 
            "report_writer"
        ]
        
        for agent in agent_priority:
            if not self.is_agent_completed(agent) and not self.is_agent_failed(agent):
                return agent
        
        return None
    
    def update_context(self, key: str, value: Any) -> None:
        """
        Update context investigasi
        """
        self.context[key] = value
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """
        Mendapatkan nilai dari context
        """
        return self.context.get(key, default)
    
    def set_agent_instruction(self, agent_name: str, instruction: str) -> None:
        """
        Set instruksi untuk agent tertentu
        """
        self.agent_instructions[agent_name] = instruction
    
    def get_agent_instruction(self, agent_name: str) -> str:
        """
        Mendapatkan instruksi untuk agent
        """
        return self.agent_instructions.get(agent_name, "")
    
    def mark_investigation_complete(self, verdict: VerificationResult, confidence: float, report: str) -> None:
        """
        Menandai investigasi sebagai selesai
        """
        self.investigation_status = InvestigationStatus.COMPLETED
        self.final_verdict = verdict
        self.final_confidence = confidence
        self.final_report = report
        self.end_time = datetime.now()
        if not self.start_time:  # Set start_time if not already set
            self.start_time = datetime.now()
    
    # Dictionary-style access for workflow compatibility
    def __getitem__(self, key):
        """Allow dictionary-style access for workflow compatibility"""
        return getattr(self, key, None)
    
    def __setitem__(self, key, value):
        """Allow dictionary-style assignment for workflow compatibility"""
        setattr(self, key, value)
    
    def get(self, key, default=None):
        """Dictionary-style get method for workflow compatibility"""
        return getattr(self, key, default)
    
    def mark_investigation_failed(self, error_message: str) -> None:
        """
        Menandai investigasi sebagai gagal
        """
        self.investigation_status = InvestigationStatus.ERROR
        self.context["error_message"] = error_message
        self.end_time = datetime.now()
    
    def get_investigation_duration(self) -> Optional[float]:
        """
        Mendapatkan durasi investigasi dalam detik
        """
        if self.end_time and self.start_time:
            return (self.end_time - self.start_time).total_seconds()
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Konversi state ke dictionary untuk serialisasi
        """
        return {
            "claim": self.claim,
            "investigation_status": self.investigation_status.value,
            "final_verdict": self.final_verdict.value,
            "final_confidence": self.final_confidence,
            "completion_percentage": self.get_completion_percentage(),
            "agents_completed": self.agents_completed,
            "agents_failed": self.agents_failed,
            "investigation_duration": self.get_investigation_duration(),
            "agent_results": {
                name: {
                    "agent_name": result.agent_name,
                    "status": result.status.value,
                    "confidence": result.confidence,
                    "execution_time": result.execution_time,
                    "error_message": result.error_message
                }
                for name, result in self.agent_results.items()
            }
        }
    
    @classmethod
    def from_claim(cls, claim: str, investigation_id: str = None) -> "FactCheckState":
        """
        Membuat state baru dari klaim
        """
        if investigation_id is None:
            investigation_id = f"inv_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return cls(
            claim=claim,
            user_input=claim,
            investigation_id=investigation_id,
            investigation_status=InvestigationStatus.PENDING,
            start_time=datetime.now(),  # Set start time when creating new investigation
            total_agents=3  # research_agent, credibility_analyst, report_writer
        )
