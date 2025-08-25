# main_app.py
"""
Aplikasi utama sistem multi-agent cek fakta
"""

# Critical imports that must be available globally
import os
import sys
import warnings

# Ensure os is available
if 'os' not in globals():
    import os

# Advanced warning suppression MUST be first
try:
    from advanced_warning_suppression import suppress_all_warnings
    suppress_all_warnings()
except ImportError:
    # Fallback warning suppression
    warnings.filterwarnings("ignore", message=".*torch.*")
    warnings.filterwarnings("ignore", message=".*_classes.*")
    warnings.filterwarnings("ignore", message=".*__path__._path.*")
    warnings.filterwarnings("ignore", message=".*streamlit.*")
    warnings.filterwarnings("ignore", message=".*event loop.*")
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import streamlit as st
from dotenv import load_dotenv
from datetime import datetime
import time
from typing import Dict, Any

# Import sistem multi-agent
from graph.workflow import FactCheckWorkflow
from graph.state import FactCheckState, VerificationResult
from typing import List

# Import analytics system
try:
    from analytics.advanced_analytics import AdvancedAnalytics, create_advanced_analytics_dashboard
    ANALYTICS_AVAILABLE = True
except ImportError:
    ANALYTICS_AVAILABLE = False
    st.warning("Analytics system tidak tersedia")

# Load environment variables
load_dotenv()

# Konfigurasi Streamlit
st.set_page_config(
    page_title="Multi-Agent Fact Checker",
    page_icon="🕵️‍♂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS untuk styling
st.markdown("""
<style>
.main-header {
    text-align: center;
    color: #1f77b4;
    margin-bottom: 2rem;
}

.verdict-box {
    padding: 1.5rem;
    border-radius: 0.5rem;
    margin: 1rem 0;
    text-align: center;
    font-size: 1.2rem;
    font-weight: bold;
}

.verdict-fakta {
    background-color: #d4edda;
    color: #155724;
    border: 2px solid #28a745;
}

.verdict-hoax {
    background-color: #f8d7da;
    color: #721c24;
    border: 2px solid #dc3545;
}

.verdict-unverified {
    background-color: #fff3cd;
    color: #856404;
    border: 2px solid #ffc107;
}
</style>
""", unsafe_allow_html=True)

def check_api_keys():
    """Cek ketersediaan API keys"""
    import os  # Explicit import to prevent NameError
    from dotenv import load_dotenv
    
    # Ensure environment variables are loaded
    load_dotenv()
    
    required_keys = ["GROQ_API_KEY", "TAVILY_API_KEY"]
    missing_keys = []
    
    for key in required_keys:
        value = os.getenv(key)
        if not value or value.strip() == "":
            missing_keys.append(key)
    
    if missing_keys:
        st.error(f"⚠️ API Keys tidak ditemukan: {', '.join(missing_keys)}")
        st.info("Pastikan file .env berisi API keys yang diperlukan:")
        st.code("""
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
        """)
        return False
    
    st.success("✅ Semua API keys sudah dikonfigurasi dengan benar")
    return True

def display_progress_bar(state: FactCheckState):
    """Enhanced progress bar with source validation info"""
    progress = state.get_completion_percentage() / 100
    st.progress(progress)
    
    # Get research results for source validation info
    research_results = state.agent_results.get("research_agent", {})
    dead_links = research_results.get("dead_links_filtered", 0)
    backup_sources = research_results.get("backup_sources_added", 0)
    
    # Get confidence threshold info
    confidence_threshold = getattr(state, 'confidence_threshold', 70)
    
    progress_text = f"Progress: {state.get_completion_percentage():.1f}% ({len(state.agents_completed)}/{state.total_agents} agent selesai)"
    
    if dead_links > 0 or backup_sources > 0:
        progress_text += f" | 🔗 {dead_links} link difilter"
        if backup_sources > 0:
            progress_text += f" | 📚 {backup_sources} sumber cadangan"
    
    progress_text += f" | 🎯 Confidence threshold: {confidence_threshold}%"
    
    st.caption(progress_text)

def display_final_results(state: FactCheckState):
    """Menampilkan hasil akhir dengan error handling yang robust"""
    if not state or state.final_verdict == VerificationResult.PENDING:
        return
    
    try:
        st.divider()
        st.subheader("🎯 Hasil Investigasi")

        # Verdict box
        verdict_classes = {
            VerificationResult.FAKTA: "verdict-fakta",
            VerificationResult.HOAX: "verdict-hoax", 
            VerificationResult.TIDAK_DAPAT_DIVERIFIKASI: "verdict-unverified"
        }

        verdict_icons = {
            VerificationResult.FAKTA: "✅",
            VerificationResult.HOAX: "❌",
            VerificationResult.TIDAK_DAPAT_DIVERIFIKASI: "❓"
        }

        verdict_class = verdict_classes.get(state.final_verdict, "verdict-unverified")
        verdict_icon = verdict_icons.get(state.final_verdict, "❓")

        # Safe confidence access
        confidence = getattr(state, 'final_confidence', 0)
        
        # Gabungkan confidence dan threshold ke dalam verdict box
        threshold = 70
        confidence_status = ""
        if confidence < threshold:
            confidence_status = f"<div class='confidence-warning'><b>Confidence di bawah threshold</b> ({confidence:.1f}% &lt; {threshold}%)</div>"
        verdict_html = f"""
        <div class="verdict-box {verdict_class}">
            <span style='font-size:2rem'>{verdict_icon}</span> <span style='font-size:1.5rem'>{state.final_verdict.value}</span>
            <br>
            <div style='margin-top:1rem;'>
                <span style='font-size:2rem;font-weight:bold'>{confidence:.1f}%</span>
                <span style='color: #28a745; font-size:1rem;'>↑ Threshold: {threshold}%</span>
            </div>
            {confidence_status}
        </div>
        """
        st.markdown(verdict_html, unsafe_allow_html=True)

        # Gabungkan seluruh hasil laporan ke dalam satu box utama
        if hasattr(state, 'final_report') and state.final_report:
            if isinstance(state.final_report, dict):
                report_content = state.final_report.get('report', {})
                if isinstance(report_content, dict):
                    with st.container():
                        st.markdown("<h3 style='margin-bottom:0.5rem;'>📋 Laporan Lengkap Report Writer</h3>", unsafe_allow_html=True)
                        # Executive summary
                        summary = report_content.get('executive_summary', 'Laporan tidak tersedia')
                        st.info(summary)
                        # Alasan spesifik
                        verification_barriers = report_content.get('verification_barriers', {})
                        if verification_barriers:
                            specific_reasons = verification_barriers.get('specific_reasons', [])
                            if specific_reasons:
                                st.write("**🚫 Alasan Spesifik:**")
                                for i, reason in enumerate(specific_reasons, 1):
                                    st.markdown(f"{i}. {reason}")
                            missing_evidence = verification_barriers.get('missing_evidence_types', [])
                            if missing_evidence:
                                st.write("**📋 Jenis Bukti yang Diperlukan:**")
                                for evidence in missing_evidence:
                                    st.markdown(f"• {evidence}")
                            concrete_examples = verification_barriers.get('concrete_examples', [])
                            if concrete_examples:
                                st.write("**💡 Contoh Konkret:**")
                                for example in concrete_examples:
                                    st.info(example)
                            trust_impact = verification_barriers.get('trust_impact', '')
                            if trust_impact:
                                st.warning(f"**⚠️ Dampak terhadap Kepercayaan:** {trust_impact}")
                        # Rekomendasi
                        recommendations = report_content.get('recommendations', {})
                        if recommendations:
                            st.write("**💡 Rekomendasi Tindakan:**")
                            verification_recs = recommendations.get('for_claim_verification', [])
                            if verification_recs:
                                st.write("🔍 Untuk Verifikasi Klaim:")
                                for rec in verification_recs:
                                    st.markdown(f"• {rec}")
                            consumer_recs = recommendations.get('for_information_consumers', [])
                            if consumer_recs:
                                st.write("👥 Untuk Konsumen Informasi:")
                                for rec in consumer_recs:
                                    st.markdown(f"• {rec}")
                        # Penjelasan detail
                        detailed_explanation = report_content.get('detailed_explanation', '')
                        if detailed_explanation:
                            st.write("**📄 Penjelasan Detail:**")
                            st.markdown(detailed_explanation)
                else:
                    st.markdown(str(state.final_report))
            else:
                st.markdown(str(state.final_report))

        # Metadata dengan error handling
        with st.expander("🔍 Detail Investigasi"):
            col1, col2 = st.columns(2)

            with col1:
                try:
                    agents_completed = getattr(state, 'agents_completed', [])
                    agents_failed = getattr(state, 'agents_failed', [])
                    st.metric("Agent Berhasil", len(agents_completed))
                    st.metric("Agent Gagal", len(agents_failed))
                    st.metric("Confidence Score", f"{confidence}%")
                except Exception as e:
                    st.error(f"Error displaying agent metrics: {e}")

            with col2:
                try:
                    # Safe duration calculation
                    duration = None
                    if hasattr(state, 'get_investigation_duration'):
                        try:
                            duration = state.get_investigation_duration()
                        except:
                            pass
                    
                    if duration and duration > 0:
                        st.metric("Durasi Investigasi", f"{duration:.1f} detik")
                    else:
                        st.metric("Durasi Investigasi", "N/A")
                    
                    # Safe investigation ID
                    investigation_id = getattr(state, 'investigation_id', None)
                    st.metric("ID Investigasi", investigation_id or "N/A")
                    
                    # Super safe start_time handling
                    start_time_display = "N/A"
                    try:
                        if hasattr(state, 'start_time'):
                            start_time = getattr(state, 'start_time', None)
                            if start_time:
                                if isinstance(start_time, str):
                                    start_time_display = start_time
                                elif hasattr(start_time, 'strftime'):
                                    start_time_display = start_time.strftime("%H:%M:%S")
                                else:
                                    start_time_display = str(start_time)
                    except Exception:
                        start_time_display = "N/A"
                    
                    st.metric("Waktu Mulai", start_time_display)
                    
                except Exception as e:
                    st.error(f"Error displaying investigation metadata: {e}")
                    
    except Exception as e:
        st.error(f"Error displaying final results: {e}")
        # Emergency fallback display
        if hasattr(state, 'final_verdict') and state.final_verdict != VerificationResult.PENDING:
            st.write(f"**Verdict**: {state.final_verdict.value}")
            if hasattr(state, 'final_confidence'):
                st.write(f"**Confidence**: {state.final_confidence}%")

def display_complexity_analysis(complexity_data: Dict[str, Any]):
    """Display claim complexity analysis"""
    if not complexity_data:
        return
    
    st.subheader("🧠 Analisis Kompleksitas Klaim")
    
    # Main complexity metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        complexity_score = complexity_data.get('complexity_score', 0)
        st.metric(
            "Skor Kompleksitas", 
            f"{complexity_score}/100",
            delta=f"{complexity_data.get('complexity_level', 'medium').replace('_', ' ').title()}"
        )
    
    with col2:
        domain = complexity_data.get('required_expertise', 'general')
        st.metric("Domain Expertise", domain.title())
    
    with col3:
        time_info = complexity_data.get('estimated_time', {})
        estimated_time = time_info.get('total_formatted', 'N/A')
        st.metric("Estimasi Waktu", estimated_time)
    
    with col4:
        confidence_adj = complexity_data.get('confidence_adjustment', {})
        suggested_threshold = confidence_adj.get('suggested_threshold', 70)
        st.metric("Threshold Disarankan", f"{suggested_threshold}%")
    
    # Complexity factors breakdown
    factors = complexity_data.get('complexity_factors', {})
    if factors:
        st.write("**📊 Detail Faktor Kompleksitas:**")
        
        factor_cols = st.columns(2)
        
        with factor_cols[0]:
            st.write("**Struktur Klaim:**")
            st.write(f"• Jumlah kata: {factors.get('word_count', 'N/A')}")
            st.write(f"• Jumlah kalimat: {factors.get('sentence_count', 'N/A')}")
            st.write(f"• Mengandung angka: {'✅' if factors.get('has_numbers') else '❌'}")
            st.write(f"• Multiple assertions: {'✅' if factors.get('multiple_assertions') else '❌'}")
        
        with factor_cols[1]:
            st.write("**Konten Kompleks:**")
            st.write(f"• Term teknis: {'✅' if factors.get('has_technical_terms') else '❌'}")
            st.write(f"• Hubungan kausal: {'✅' if factors.get('has_causal_relationships') else '❌'}")
            st.write(f"• Referensi temporal: {'✅' if factors.get('temporal_references') else '❌'}")
    
    # Recommendations
    recommendations = complexity_data.get('recommendations', [])
    if recommendations:
        st.write("**💡 Rekomendasi Investigasi:**")
        for rec in recommendations:
            st.write(f"• {rec}")

def display_project_manager_results_enhanced(result: dict):
    """Enhanced project manager results display with complexity"""
    st.subheader("🎯 Analisis Project Manager")
    
    # Display complexity analysis if available
    complexity_analysis = result.get('complexity_analysis')
    if complexity_analysis:
        display_complexity_analysis(complexity_analysis)
        st.markdown("---")
    
    # Original project manager results
    analysis = result.get('analysis', {})
    
    # Research queries
    research_queries = result.get('research_queries', [])
    if not research_queries:
        research_queries = analysis.get('research_queries', [])
        
    if research_queries:
        st.write("**Query Penelitian yang Dibuat:**")
        for i, query in enumerate(research_queries, 1):
            st.write(f"{i}. {query}")

def display_agent_details(state: FactCheckState):
    """Menampilkan detail hasil setiap agent"""
    st.subheader("🔍 Detail Hasil Agent")
    
    # Get agent results from state
    agent_results = state.agent_results
    
    # Display each agent's work
    agents_info = [
        ("project_manager", "🎯 Project Manager", "Analisis Klaim"),
        ("research_agent", "🔍 Research Agent", "Pengumpulan Data"),
        ("credibility_analyst", "⚖️ Credibility Analyst", "Analisis Kredibilitas"),
        ("report_writer", "📝 Report Writer", "Penulisan Laporan")
    ]
    
    for agent_key, agent_icon, agent_name in agents_info:
        with st.expander(f"{agent_icon} {agent_name}", expanded=False):
            agent_result = agent_results.get(agent_key)
            
            if agent_result:
                # Handle dictionary-style results
                if isinstance(agent_result, dict):
                    status = agent_result.get("status", "unknown")
                    
                    if status == "completed":
                        # Display specific results based on agent type
                        if agent_key == "project_manager":
                            display_project_manager_results_enhanced(agent_result)
                        elif agent_key == "research_agent":
                            display_research_results(agent_result)
                        elif agent_key == "credibility_analyst":
                            display_credibility_results(agent_result)
                        elif agent_key == "report_writer":
                            display_report_results(agent_result)
                    else:
                        st.error(f"❌ {agent_name} mengalami masalah: {status}")
                        
                        # Show error details if available
                        error_details = agent_result.get("error", "Tidak ada detail error")
                        st.error(f"Detail error: {error_details}")
                
                # Handle object-style results (legacy compatibility)
                else:
                    try:
                        if hasattr(agent_result, 'status'):
                            status_value = agent_result.status.value if hasattr(agent_result.status, 'value') else str(agent_result.status)
                            
                            if status_value == "completed" and hasattr(agent_result, 'results'):
                                # Display results directly without redundant success message
                                results = agent_result.results
                                if isinstance(results, dict):
                                    for key, value in results.items():
                                        st.write(f"**{key}:** {value}")
                                else:
                                    st.write(results)
                            else:
                                st.error(f"❌ {agent_name} status: {status_value}")
                        else:
                            st.warning(f"⚠️ {agent_name}: Format hasil tidak dikenali")
                            st.json(agent_result)
                    except Exception as e:
                        st.error(f"❌ Error menampilkan hasil {agent_name}: {str(e)}")
                        st.json(agent_result)
            else:
                st.warning(f"⚠️ {agent_name} belum menyelesaikan tugasnya")

def display_project_manager_results(result: dict):
    """Display Project Manager specific results"""
    analysis = result.get("analysis", {})
    
    if analysis:
        st.subheader("📋 Analisis Klaim")
        
        # Claim breakdown
        sub_questions = analysis.get("sub_questions", [])
        if sub_questions:
            st.write("**Sub-pertanyaan yang diidentifikasi:**")
            for i, question in enumerate(sub_questions, 1):
                st.write(f"{i}. {question}")
        
        # Research queries
        delegation = analysis.get("delegation_instructions", {})
        research_queries = delegation.get("research_queries", [])
        if research_queries:
            st.write("**Query penelitian:**")
            for i, query in enumerate(research_queries, 1):
                st.write(f"{i}. {query}")
        
        # Investigation priority
        priority = analysis.get("investigation_priority", "Medium")
        st.write(f"**Prioritas investigasi:** {priority}")

def display_research_results(result: dict):
    """Display Research Agent specific results with source validation info"""
    st.subheader("🔍 Hasil Penelitian")
    
    # Add source quality warning
    st.warning("⚠️ **Catatan:** Sistem telah memvalidasi URL dan memfilter link yang tidak dapat diakses.")
    
    total_sources = result.get("total_sources", 0)
    dead_links = result.get("dead_links_filtered", 0)
    backup_sources = result.get("backup_sources_added", 0)
    total_queries = result.get("total_queries", 0)
    
    # Metrics with source quality info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Sumber Valid", total_sources)
    
    with col2:
        st.metric("Total Query", total_queries)
    
    with col3:
        st.metric("Link Mati Difilter", dead_links, delta=f"-{dead_links}" if dead_links > 0 else None)
    
    with col4:
        st.metric("Sumber Cadangan", backup_sources, delta=f"+{backup_sources}" if backup_sources > 0 else None)
    
    # Source quality indicator
    if dead_links > 0:
        st.info(f"ℹ️ Sistem telah memfilter {dead_links} sumber dengan link yang tidak valid")
    
    if backup_sources > 0:
        st.success(f"✅ Ditambahkan {backup_sources} sumber berkualitas tinggi dari Wikipedia")
    
    # Data collections display with source validation status
    data_collections = result.get("data_collections", [])
    
    if data_collections:
        st.write("**Detail Pengumpulan Data:**")
        for i, collection in enumerate(data_collections, 1):
            # Use container with markdown instead of nested expander
            with st.container():
                st.markdown(f"**Query {i}:** {collection.get('query', 'Unknown')[:80]}...")
                sources_found = collection.get('sources_count', 0)
                dead_filtered = collection.get('dead_links_filtered', 0)
                backup_added = collection.get('backup_sources_added', 0)
                
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.write(f"Sumber valid: {sources_found}")
                with col_b:
                    st.write(f"Link mati: {dead_filtered}")
                with col_c:
                    st.write(f"Backup: {backup_added}")
                
                sources = collection.get("raw_search_results", [])
                if sources:
                    for j, source in enumerate(sources[:3], 1):  # Show top 3 sources
                        title = source.get('title', 'No title') if isinstance(source, dict) else str(source)
                        url = source.get('url', 'No URL') if isinstance(source, dict) else ''
                        source_type = source.get('source_type', 'web') if isinstance(source, dict) else 'web'
                        
                        # Add source type indicator
                        type_icon = "📚" if source_type == 'wikipedia' else "🌐"
                        st.write(f"  {j}. {type_icon} {title}")
                        st.caption(f"   🔗 {url}")
                
                if i < len(data_collections):  # Add separator between collections
                    st.markdown("---")

def display_credibility_results(result: dict):
    """Display Credibility Analyst specific results with confidence filtering info"""
    st.subheader("⚖️ Analisis Kredibilitas")
    
    results = result.get("results", {})
    if results:
        # Overall assessment
        evidence_strength = results.get("evidence_strength", "Unknown")
        overall_credibility = results.get("overall_credibility", "Unknown")
        confidence_threshold = results.get("confidence_threshold_applied", 70)
        filtered_count = results.get("filtered_out_sources", 0)
        sources_after_filter = results.get("sources_after_confidence_filter", 0)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Kekuatan Bukti", evidence_strength)
        
        with col2:
            st.metric("Kredibilitas Keseluruhan", overall_credibility)
            
        with col3:
            st.metric("Confidence Threshold", f"{confidence_threshold}%")
        
        # Show confidence filtering effects
        if filtered_count > 0:
            st.info(f"🚫 **{filtered_count} sumber difilter** karena skor confidence < {confidence_threshold}%")
            st.write(f"Sumber yang tersisa setelah filtering: **{sources_after_filter}**")
        
        # Credible sources
        credible_sources = results.get("credible_sources", [])
        if credible_sources:
            st.write(f"**Sumber Kredibel ({len(credible_sources)}):**")
            for i, source in enumerate(credible_sources[:5], 1):  # Show top 5
                title = source.get('title', 'No title') if isinstance(source, dict) else str(source)
                
                # Get enhanced credibility score with fallback
                enhanced_score = source.get('enhanced_credibility_score', 'N/A') if isinstance(source, dict) else 'N/A'
                legacy_score = source.get('credibility_score', 'N/A') if isinstance(source, dict) else 'N/A'
                score = enhanced_score if enhanced_score != 'N/A' else legacy_score
                
                # Generate grade based on score
                if isinstance(score, (int, float)):
                    if score >= 90:
                        grade = "A+"
                    elif score >= 85:
                        grade = "A"
                    elif score >= 80:
                        grade = "A-"
                    elif score >= 75:
                        grade = "B+"
                    elif score >= 70:
                        grade = "B"
                    elif score >= 65:
                        grade = "B-"
                    elif score >= 60:
                        grade = "C+"
                    elif score >= 55:
                        grade = "C"
                    elif score >= 50:
                        grade = "C-"
                    else:
                        grade = "D"
                else:
                    grade = "N/A"
                
                st.write(f"{i}. {title} - **Grade: {grade}** (Score: {score})")
        
        # Analysis summary
        summary = results.get("analysis_summary", "")
        if summary:
            st.write("**Ringkasan Analisis:**")
            st.write(summary)

def display_report_results(result: dict):
    """Display Report Writer specific results with confidence threshold effects"""
    st.subheader("📝 Laporan Akhir")
    
    report = result.get("report", {})
    if report:
        verdict = report.get("verdict", "Unknown")
        original_verdict = report.get("original_verdict", "")
        confidence = report.get("confidence_score", 0)
        confidence_threshold = report.get("confidence_threshold", 70)
        confidence_applied = report.get("confidence_applied", False)
        
        # Show confidence threshold effects
        if confidence_applied and original_verdict:
            st.warning(f"⚠️ **Confidence Threshold Applied ({confidence_threshold}%)**")
            st.write(f"• **Verdict asli:** {original_verdict}")
            st.write(f"• **Verdict final:** {verdict}")
            st.write("• Verdict dibuat lebih hati-hati karena confidence rendah")
            st.markdown("---")
        
        # Verdict and confidence
        col1, col2 = st.columns(2)
        
        with col1:
            # Color code based on verdict
            if verdict == "BENAR":
                st.success(f"✅ Kesimpulan: {verdict}")
            elif verdict == "SALAH":
                st.error(f"❌ Kesimpulan: {verdict}")
            elif verdict == "MENYESATKAN":
                st.warning(f"⚠️ Kesimpulan: {verdict}")
            else:
                st.info(f"ℹ️ Kesimpulan: {verdict}")
        
        with col2:
            color = "normal" if confidence >= confidence_threshold else "inverse"
            st.metric("Tingkat Keyakinan", f"{confidence}%", delta=f"Threshold: {confidence_threshold}%")
        
        # Show confidence indicator
        if confidence < confidence_threshold:
            st.error(f"🔽 **Confidence di bawah threshold** ({confidence}% < {confidence_threshold}%)")
        else:
            st.success(f"🔝 **Confidence di atas threshold** ({confidence}% ≥ {confidence_threshold}%)")
        
        # Explanation
        explanation = report.get("explanation", "")
        if explanation:
            st.write("**Penjelasan:**")
            st.write(explanation)
        
        # Sources
        sources = report.get("sources", [])
        if sources:
            st.write("**Sumber Bukti:**")
            for i, source in enumerate(sources, 1):
                st.write(f"{i}. {source}")
        
        # Full report - Use container instead of nested expander
        full_report = report.get("full_report", "")
        if full_report:
            st.write("**📄 Laporan Lengkap:**")
            with st.container():
                st.markdown("---")  # Separator
                st.markdown(full_report)
                st.markdown("---")  # Separator

def display_memory_insights():
    """Display learning insights in sidebar"""
    with st.sidebar:
        st.header("🧠 Memory & Learning")
        
        try:
            workflow = FactCheckWorkflow(enable_memory=True)
            if workflow.enable_memory and workflow.memory_system:
                insights = workflow.get_learning_insights()
                
                # Display key metrics
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Claims", insights.get('total_claims', 0))
                with col2:
                    st.metric("Investigations", insights.get('total_investigations', 0))
                
                # Show common verdicts
                common_verdicts = insights.get('common_verdicts', {})
                if common_verdicts:
                    st.write("**Most Common Verdicts:**")
                    for verdict, count in list(common_verdicts.items())[:3]:
                        st.write(f"• {verdict}: {count}")
                
                # Show top domains (limit to prevent UI overflow)
                top_domains = insights.get('top_credible_domains', {})
                if top_domains:
                    st.write("**Most Trusted Domains:**")
                    for domain, score in list(top_domains.items())[:3]:
                        st.write(f"• {domain}: {score:.0f}%")
                
                # Show feedback stats
                feedback_stats = insights.get('feedback_stats', {})
                if feedback_stats:
                    st.write("**User Feedback:**")
                    for feedback_type, count in feedback_stats.items():
                        icon = "👍" if feedback_type == "thumbs_up" else "👎" if feedback_type == "thumbs_down" else "💬"
                        st.write(f"• {icon} {feedback_type}: {count}")
            else:
                st.info("Memory system not available")
                
        except Exception as e:
            st.error(f"Memory system error: {e}")

def display_similar_claims(similar_claims: List[Dict]):
    """Display similar claims found in memory"""
    if similar_claims:
        st.info("🧠 **Similar claims found in memory:**")
        
        for i, similar in enumerate(similar_claims, 1):
            similarity_pct = similar['similarity'] * 100
            if similarity_pct > 50:  # Only show reasonably similar claims
                with st.expander(f"Similar Claim {i} ({similarity_pct:.1f}% similar)"):
                    st.write(f"**Claim:** {similar['claim']}")
                    metadata = similar.get('metadata', {})
                    st.write(f"**Previous Verdict:** {metadata.get('verdict', 'Unknown')}")
                    confidence = metadata.get('confidence', 0)
                    if isinstance(confidence, (int, float)):
                        st.write(f"**Confidence:** {confidence:.1f}%")
                    timestamp = metadata.get('timestamp', '')
                    if timestamp:
                        try:
                            date_part = timestamp[:10]
                            st.write(f"**Date:** {date_part}")
                        except:
                            st.write(f"**Date:** {timestamp}")

def display_user_feedback_interface(memory_id: str):
    """Display user feedback interface"""
    if not memory_id:
        return
        
    st.subheader("📝 Help the System Learn")
    st.write("Your feedback helps improve future fact-checking accuracy:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("👍 This result is accurate", key=f"thumbs_up_{memory_id}"):
            try:
                workflow = FactCheckWorkflow(enable_memory=True)
                if workflow.store_user_feedback(memory_id, "thumbs_up"):
                    st.success("✅ Thanks! This helps the system learn.")
                    st.rerun()
                else:
                    st.error("❌ Could not store feedback")
            except Exception as e:
                st.error(f"Error storing feedback: {e}")
    
    with col2:
        if st.button("👎 This result is inaccurate", key=f"thumbs_down_{memory_id}"):
            try:
                workflow = FactCheckWorkflow(enable_memory=True)
                if workflow.store_user_feedback(memory_id, "thumbs_down"):
                    st.success("✅ Thanks! The system will learn from this.")
                    st.rerun()
                else:
                    st.error("❌ Could not store feedback")
            except Exception as e:
                st.error(f"Error storing feedback: {e}")
    
    # Optional comment
    user_comment = st.text_area(
        "Additional feedback (optional):",
        key=f"comment_{memory_id}",
        placeholder="Help us understand what was wrong or could be improved...",
        max_chars=500
    )
    
    if st.button("💬 Submit Comment", key=f"submit_comment_{memory_id}"):
        if user_comment.strip():
            try:
                workflow = FactCheckWorkflow(enable_memory=True)
                if workflow.store_user_feedback(memory_id, "comment", user_comment):
                    st.success("✅ Thank you for your detailed feedback!")
                    st.rerun()
                else:
                    st.error("❌ Could not store feedback")
            except Exception as e:
                st.error(f"Error storing feedback: {e}")
        else:
            st.warning("Please enter a comment before submitting.")

def log_investigation_to_analytics(claim: str, state: FactCheckState):
    """Log investigation to analytics database"""
    if not ANALYTICS_AVAILABLE:
        return
    
    try:
        analytics = AdvancedAnalytics()
        
        # Prepare investigation data
        investigation_data = {
            'investigation_id': getattr(state, 'investigation_id', 'unknown'),
            'claim': claim,
            'verdict': state.final_verdict.value if hasattr(state.final_verdict, 'value') else str(state.final_verdict),
            'confidence_score': state.final_confidence,
            'duration': state.get_investigation_duration(),
            'agent_results': state.agent_results,
            'timestamp': datetime.now().isoformat()
        }
        
        analytics.log_investigation(investigation_data)
    except Exception as e:
        # Don't break the main flow if analytics fails
        st.warning(f"Analytics logging failed: {e}")

def main():
    """Fungsi utama aplikasi"""
    
    # Header
    st.markdown('<h1 class="main-header">🕵️‍♂️ Multi-Agent Fact Checker v2.0 with Learning</h1>', unsafe_allow_html=True)
    st.markdown("**Sistem Cek Fakta Bertenaga Multi-Agent AI**")
    st.caption("Menggunakan Research Agent, Credibility Analyst, dan Report Writer untuk investigasi komprehensif")
    
    # Navigation tabs
    if ANALYTICS_AVAILABLE:
        tab1, tab2 = st.tabs(["🕵️ Fact Checking", "📊 Analytics Dashboard"])
        
        with tab1:
            main_fact_checking_interface()
            
        with tab2:
            create_advanced_analytics_dashboard()
    else:
        main_fact_checking_interface()

def main_fact_checking_interface():
    """Main fact checking interface"""
    
    # Cek API keys
    if not check_api_keys():
        st.stop()
    
    # Display memory insights in sidebar
    display_memory_insights()
    
    # Sidebar untuk kontrol
    with st.sidebar:
        st.header("⚙️ Pengaturan")
        
        # Opsi investigasi
        investigation_mode = st.selectbox(
            "Mode Investigasi",
            ["Otomatis", "Standar", "Mendalam", "Cepat"],
            key="investigation_mode_main",
            help="Otomatis: Sistem menentukan mode berdasarkan complexity score | Manual: Pilih mode sendiri"
        )
        
        # Threshold confidence
        confidence_threshold = st.slider(
            "Threshold Confidence",
            min_value=0,
            max_value=100,
            value=70,
            help="Minimum confidence untuk menentukan kredibilitas",
            key="confidence_threshold_main"
        )
        
        st.divider()
        
        # Session Management
        st.subheader("🔧 Session Management")
        if st.button("🔄 Reset Session", help="Clear cached data and reset the application"):
            # Clear all session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.success("✅ Session reset successfully!")
            st.rerun()
        
        st.divider()
        
        # Informasi sistem
        st.subheader("ℹ️ Tentang Sistem")
        st.info("""
        **Multi-Agent Fact Checker** menggunakan 4 agent khusus:
        - 🎯 Project Manager: Koordinasi
        - 🔍 Research Agent: Penelitian
        - ⚖️ Credibility Analyst: Analisis kredibilitas
        - ✍️ Report Writer: Pembuatan laporan
        
        **Fitur Memory & Learning:**
        - 🧠 Mengingat investigasi sebelumnya
        - 📈 Belajar dari feedback pengguna
        - 🔍 Deteksi klaim serupa
        - 📊 Analisis pola misinformasi
        """)
    
    # Input area
    st.subheader("📝 Input Klaim")
    user_claim = st.text_area(
        "Masukkan klaim yang ingin diverifikasi:",
        placeholder="Contoh: Vaksin COVID-19 mengandung microchip untuk melacak manusia",
        height=100,
        key="user_claim_input"
    )
    
    verify_button = st.button("🔍 Mulai Verifikasi Fakta", type="primary", use_container_width=True)
    
    # Status container untuk progress updates
    status_container = st.empty()
    
    # Initialize investigation state if not exists
    if 'investigation_state' not in st.session_state:
        st.session_state.investigation_state = None
    
    if verify_button and user_claim:
        
        # Reset state for new investigation
        st.session_state.investigation_state = None
        
        # Buat workflow
        workflow = FactCheckWorkflow(enable_memory=True)
        
        # Progress callback
        def progress_callback(state: FactCheckState, message: str):
            with status_container:
                st.info(f"🔄 {message}")
        
        workflow.set_progress_callback(progress_callback)
        
        # Jalankan investigasi
        with st.spinner("🔄 Memulai sistem multi-agent..."):
            try:
                state = workflow.run_investigation_sync(
                    claim=user_claim,
                    investigation_id=f"inv_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    confidence_threshold=confidence_threshold,
                    investigation_mode=investigation_mode  # Pass investigation mode
                )
                
                st.session_state.investigation_state = state
                
                # Log investigation data to analytics if available
                log_investigation_to_analytics(user_claim, state)
                
            except Exception as e:
                st.error(f"❌ Terjadi kesalahan: {str(e)}")
                st.exception(e)
    
    # Tampilkan hasil jika ada
    if st.session_state.investigation_state:
        state = st.session_state.investigation_state
        
        # Progress bar only
        display_progress_bar(state)
        
        # Hasil akhir
        display_final_results(state)
        
        # Detail agent (opsional)
        if st.checkbox("🔍 Tampilkan Detail Agent", key="show_agent_details"):
            display_agent_details(state)
        
        # Display memory-related UI components
        if hasattr(state, 'similar_claims') and state.similar_claims:
            st.markdown("---")
            display_similar_claims(state.similar_claims)
        
        if hasattr(state, 'memory_id') and state.memory_id:
            st.markdown("---")
            display_user_feedback_interface(state.memory_id)
    
    elif verify_button and not user_claim:
        st.warning("⚠️ Harap masukkan klaim untuk diverifikasi.")

if __name__ == "__main__":
    main()
