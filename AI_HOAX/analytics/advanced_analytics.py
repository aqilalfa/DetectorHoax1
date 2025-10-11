#!/usr/bin/env python3
"""
Advanced Analytics System for Multi-Agent Fact-Checking
Provides comprehensive analytics and visualizations for fact-checking data
"""

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


class AdvancedAnalytics:
    """
    Advanced Analytics System for comprehensive fact-checking insights
    """
    
    def __init__(self, db_path: str = "memory_data/fact_check_memory.db"):
        self.db_path = db_path
        self.ensure_database_exists()
    
    def ensure_database_exists(self):
        """Ensure the database and required tables exist"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create analytics tables if they don't exist
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS fact_check_analytics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    investigation_id TEXT,
                    claim TEXT,
                    verdict TEXT,
                    confidence_score REAL,
                    complexity_score REAL,
                    total_sources INTEGER,
                    credible_sources INTEGER,
                    processing_time REAL,
                    timestamp TEXT,
                    user_feedback TEXT,
                    claim_category TEXT,
                    language TEXT DEFAULT 'id'
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS source_analytics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    investigation_id TEXT,
                    source_url TEXT,
                    source_domain TEXT,
                    credibility_score REAL,
                    bias_score REAL,
                    timestamp TEXT
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS daily_stats (
                    date TEXT PRIMARY KEY,
                    total_investigations INTEGER,
                    avg_confidence REAL,
                    avg_complexity REAL,
                    true_claims INTEGER,
                    false_claims INTEGER,
                    mixed_claims INTEGER
                )
            """)
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            st.error(f"Database initialization error: {e}")
    
    def log_investigation(self, investigation_data: Dict[str, Any]):
        """Log investigation data for analytics"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Extract analytics data
            investigation_id = investigation_data.get('investigation_id', 'unknown')
            claim = investigation_data.get('claim', '')
            
            # Extract verdict from report
            report = investigation_data.get('agent_results', {}).get('report_writer', {})
            report_data = report.get('report', {}) if report else {}
            verdict = report_data.get('verdict', 'unknown')
            confidence_score = report_data.get('confidence_score', 0)
            
            # Extract complexity data
            pm_results = investigation_data.get('agent_results', {}).get('project_manager', {})
            complexity_analysis = pm_results.get('complexity_analysis', {})
            complexity_score = complexity_analysis.get('complexity_score', 0)
            
            # Extract source data
            research_results = investigation_data.get('agent_results', {}).get('research_agent', {})
            total_sources = research_results.get('total_sources', 0)
            
            credibility_results = investigation_data.get('agent_results', {}).get('credibility_analyst', {})
            credibility_data = credibility_results.get('results', {}) if credibility_results else {}
            credible_sources = len(credibility_data.get('credible_sources', []))
            
            # Determine claim category
            claim_category = self._categorize_claim(claim)
            
            # Insert main analytics
            cursor.execute("""
                INSERT INTO fact_check_analytics 
                (investigation_id, claim, verdict, confidence_score, complexity_score, 
                 total_sources, credible_sources, processing_time, timestamp, claim_category)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                investigation_id, claim[:500], verdict, confidence_score, complexity_score,
                total_sources, credible_sources, 0, datetime.now().isoformat(), claim_category
            ))
            
            # Insert source analytics if available
            if credibility_data.get('credible_sources'):
                for source in credibility_data['credible_sources']:
                    source_url = source.get('url', '')
                    source_domain = self._extract_domain(source_url)
                    credibility_score = source.get('credibility_score', 0)
                    
                    cursor.execute("""
                        INSERT INTO source_analytics 
                        (investigation_id, source_url, source_domain, credibility_score, timestamp)
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        investigation_id, source_url, source_domain, 
                        credibility_score, datetime.now().isoformat()
                    ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            st.warning(f"Analytics logging error: {e}")
    
    def _categorize_claim(self, claim: str) -> str:
        """Categorize claim based on keywords"""
        claim_lower = claim.lower()
        
        if any(word in claim_lower for word in ['vaksin', 'virus', 'covid', 'obat', 'kesehatan', 'medis']):
            return 'health'
        elif any(word in claim_lower for word in ['politik', 'presiden', 'pemilu', 'pemerintah', 'menteri']):
            return 'politics'
        elif any(word in claim_lower for word in ['ekonomi', 'harga', 'inflasi', 'rupiah', 'saham']):
            return 'economics'
        elif any(word in claim_lower for word in ['cuaca', 'gempa', 'banjir', 'alam', 'lingkungan']):
            return 'environment'
        elif any(word in claim_lower for word in ['teknologi', 'ai', 'internet', 'media', 'sosial']):
            return 'technology'
        else:
            return 'general'
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL"""
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc
        except:
            return 'unknown'
    
    def get_investigation_trends(self, days: int = 30) -> pd.DataFrame:
        """Get investigation trends over time"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = """
                SELECT DATE(timestamp) as date, 
                       COUNT(*) as investigations,
                       AVG(confidence_score) as avg_confidence,
                       AVG(complexity_score) as avg_complexity,
                       SUM(CASE WHEN verdict = 'BENAR' THEN 1 ELSE 0 END) as true_claims,
                       SUM(CASE WHEN verdict = 'SALAH' THEN 1 ELSE 0 END) as false_claims,
                       SUM(CASE WHEN verdict = 'SEBAGIAN BENAR' THEN 1 ELSE 0 END) as mixed_claims
                FROM fact_check_analytics 
                WHERE timestamp > datetime('now', '-{} days')
                GROUP BY DATE(timestamp)
                ORDER BY date
            """.format(days)
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            st.warning(f"Trend analysis error: {e}")
            return pd.DataFrame()
    
    def get_source_reliability_stats(self) -> pd.DataFrame:
        """Get source reliability statistics"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = """
                SELECT source_domain,
                       COUNT(*) as usage_count,
                       AVG(credibility_score) as avg_credibility,
                       MIN(credibility_score) as min_credibility,
                       MAX(credibility_score) as max_credibility
                FROM source_analytics 
                WHERE source_domain != 'unknown'
                GROUP BY source_domain
                HAVING usage_count >= 2
                ORDER BY avg_credibility DESC, usage_count DESC
                LIMIT 20
            """
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            st.warning(f"Source reliability error: {e}")
            return pd.DataFrame()
    
    def get_claim_complexity_distribution(self) -> pd.DataFrame:
        """Get claim complexity distribution"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = """
                SELECT claim_category,
                       COUNT(*) as count,
                       AVG(complexity_score) as avg_complexity,
                       AVG(confidence_score) as avg_confidence,
                       AVG(total_sources) as avg_sources
                FROM fact_check_analytics
                GROUP BY claim_category
                ORDER BY count DESC
            """
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            st.warning(f"Complexity analysis error: {e}")
            return pd.DataFrame()
    
    def get_verdict_distribution(self) -> pd.DataFrame:
        """Get verdict distribution"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = """
                SELECT verdict,
                       COUNT(*) as count,
                       AVG(confidence_score) as avg_confidence,
                       AVG(complexity_score) as avg_complexity
                FROM fact_check_analytics
                WHERE verdict != 'unknown'
                GROUP BY verdict
                ORDER BY count DESC
            """
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            st.warning(f"Verdict analysis error: {e}")
            return pd.DataFrame()
    
    def create_investigation_volume_chart(self, df: pd.DataFrame):
        """Create investigation volume over time chart"""
        if df.empty:
            st.info("Belum ada data investigasi untuk ditampilkan")
            return
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Volume Investigasi Harian', 'Rata-rata Skor Kepercayaan'),
            vertical_spacing=0.08
        )
        
        # Investigation volume
        fig.add_trace(
            go.Scatter(
                x=df['date'], 
                y=df['investigations'],
                mode='lines+markers',
                name='Jumlah Investigasi',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=6)
            ),
            row=1, col=1
        )
        
        # Average confidence
        fig.add_trace(
            go.Scatter(
                x=df['date'], 
                y=df['avg_confidence'],
                mode='lines+markers',
                name='Rata-rata Kepercayaan',
                line=dict(color='#ff7f0e', width=2),
                marker=dict(size=6)
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            height=500,
            title_text="📈 Tren Investigasi Fact-Check",
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Tanggal", row=2, col=1)
        fig.update_yaxes(title_text="Jumlah", row=1, col=1)
        fig.update_yaxes(title_text="Skor (%)", row=2, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_verdict_distribution_chart(self, df: pd.DataFrame):
        """Create verdict distribution pie chart"""
        if df.empty:
            st.info("Belum ada data verdict untuk ditampilkan")
            return
        
        fig = go.Figure(data=[go.Pie(
            labels=df['verdict'],
            values=df['count'],
            hole=0.4,
            textinfo='label+percent+value',
            textposition='auto'
        )])
        
        fig.update_layout(
            title_text="🎯 Distribusi Verdict Fact-Check",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_source_reliability_chart(self, df: pd.DataFrame):
        """Create source reliability chart"""
        if df.empty:
            st.info("Belum ada data sumber untuk ditampilkan")
            return
        
        fig = go.Figure()
        
        # Bubble chart: usage vs credibility
        fig.add_trace(go.Scatter(
            x=df['usage_count'],
            y=df['avg_credibility'],
            mode='markers+text',
            text=df['source_domain'],
            textposition='top center',
            marker=dict(
                size=df['usage_count'] * 3,
                sizemin=10,
                color=df['avg_credibility'],
                colorscale='RdYlGn',
                showscale=True,
                colorbar=dict(title="Kredibilitas")
            ),
            name='Sumber'
        ))
        
        fig.update_layout(
            title="🌐 Kredibilitas vs Penggunaan Sumber",
            xaxis_title="Jumlah Penggunaan",
            yaxis_title="Rata-rata Kredibilitas",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_complexity_category_chart(self, df: pd.DataFrame):
        """Create complexity by category chart"""
        if df.empty:
            st.info("Belum ada data kategori untuk ditampilkan")
            return
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Kompleksitas per Kategori', 'Jumlah Klaim per Kategori'),
            specs=[[{"secondary_y": False}, {"type": "pie"}]]
        )
        
        # Complexity bar chart
        fig.add_trace(
            go.Bar(
                x=df['claim_category'],
                y=df['avg_complexity'],
                name='Avg Kompleksitas',
                marker_color='skyblue'
            ),
            row=1, col=1
        )
        
        # Count pie chart
        fig.add_trace(
            go.Pie(
                labels=df['claim_category'],
                values=df['count'],
                name="Distribusi Kategori"
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="📊 Analisis Kategori Klaim",
            height=400,
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def display_key_metrics(self):
        """Display key performance metrics"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Get summary statistics
            cursor = conn.cursor()
            
            # Total investigations
            cursor.execute("SELECT COUNT(*) FROM fact_check_analytics")
            total_investigations = cursor.fetchone()[0]
            
            # Average confidence
            cursor.execute("SELECT AVG(confidence_score) FROM fact_check_analytics")
            avg_confidence = cursor.fetchone()[0] or 0
            
            # Average complexity
            cursor.execute("SELECT AVG(complexity_score) FROM fact_check_analytics")
            avg_complexity = cursor.fetchone()[0] or 0
            
            # Most reliable source
            cursor.execute("""
                SELECT source_domain, AVG(credibility_score) as avg_cred 
                FROM source_analytics 
                WHERE source_domain != 'unknown'
                GROUP BY source_domain 
                ORDER BY avg_cred DESC 
                LIMIT 1
            """)
            top_source = cursor.fetchone()
            top_source_name = top_source[0] if top_source else "N/A"
            
            conn.close()
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label="📊 Total Investigasi",
                    value=f"{total_investigations:,}",
                    help="Total fact-check yang telah dilakukan"
                )
            
            with col2:
                st.metric(
                    label="🎯 Rata-rata Kepercayaan",
                    value=f"{avg_confidence:.1f}%",
                    help="Rata-rata skor kepercayaan hasil investigasi"
                )
            
            with col3:
                st.metric(
                    label="🧠 Rata-rata Kompleksitas",
                    value=f"{avg_complexity:.1f}",
                    help="Rata-rata tingkat kompleksitas klaim"
                )
            
            with col4:
                st.metric(
                    label="🏆 Sumber Terpercaya",
                    value=top_source_name,
                    help="Domain sumber dengan kredibilitas tertinggi"
                )
                
        except Exception as e:
            st.error(f"Error displaying metrics: {e}")
    
    def generate_comprehensive_report(self) -> Dict[str, Any]:
        """Generate comprehensive analytics report"""
        try:
            trends_df = self.get_investigation_trends(30)
            sources_df = self.get_source_reliability_stats()
            complexity_df = self.get_claim_complexity_distribution()
            verdict_df = self.get_verdict_distribution()
            
            return {
                'trends': trends_df,
                'sources': sources_df,
                'complexity': complexity_df,
                'verdicts': verdict_df,
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            st.error(f"Report generation error: {e}")
            return {}

def create_advanced_analytics_dashboard():
    """Main function to create the advanced analytics dashboard"""
    st.title("📊 Advanced Analytics Dashboard")
    st.markdown("---")
    
    # Initialize analytics
    analytics = AdvancedAnalytics()
    
    # Display key metrics
    st.subheader("🎯 Metrik Utama")
    analytics.display_key_metrics()
    st.markdown("---")
    
    # Time range selector
    col1, col2 = st.columns([1, 3])
    with col1:
        days_range = st.selectbox(
            "📅 Rentang Waktu:",
            options=[7, 14, 30, 60, 90],
            index=2,
            format_func=lambda x: f"{x} hari terakhir"
        )
    
    # Get data for selected range
    trends_df = analytics.get_investigation_trends(days_range)
    sources_df = analytics.get_source_reliability_stats()
    complexity_df = analytics.get_claim_complexity_distribution()
    verdict_df = analytics.get_verdict_distribution()
    
    # Investigation trends
    st.subheader("📈 Tren Investigasi")
    analytics.create_investigation_volume_chart(trends_df)
    
    # Two columns for additional charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Distribusi Verdict")
        analytics.create_verdict_distribution_chart(verdict_df)
    
    with col2:
        st.subheader("📊 Kategori Klaim")
        analytics.create_complexity_category_chart(complexity_df)
    
    # Source reliability
    st.subheader("🌐 Analisis Kredibilitas Sumber")
    analytics.create_source_reliability_chart(sources_df)
    
    # Data tables
    st.markdown("---")
    st.subheader("📋 Tabel Data Detail")
    
    tab1, tab2, tab3 = st.tabs(["🌐 Sumber Terpercaya", "📊 Kategori Klaim", "📈 Tren Harian"])
    
    with tab1:
        if not sources_df.empty:
            st.dataframe(
                sources_df.round(2),
                use_container_width=True,
                column_config={
                    "source_domain": "Domain Sumber",
                    "usage_count": "Jumlah Penggunaan",
                    "avg_credibility": "Rata-rata Kredibilitas",
                    "min_credibility": "Kredibilitas Min",
                    "max_credibility": "Kredibilitas Max"
                }
            )
        else:
            st.info("Belum ada data sumber tersedia")
    
    with tab2:
        if not complexity_df.empty:
            st.dataframe(
                complexity_df.round(2),
                use_container_width=True,
                column_config={
                    "claim_category": "Kategori",
                    "count": "Jumlah",
                    "avg_complexity": "Rata-rata Kompleksitas",
                    "avg_confidence": "Rata-rata Kepercayaan",
                    "avg_sources": "Rata-rata Sumber"
                }
            )
        else:
            st.info("Belum ada data kategori tersedia")
    
    with tab3:
        if not trends_df.empty:
            st.dataframe(
                trends_df.round(2),
                use_container_width=True,
                column_config={
                    "date": "Tanggal",
                    "investigations": "Investigasi",
                    "avg_confidence": "Rata-rata Kepercayaan",
                    "avg_complexity": "Rata-rata Kompleksitas",
                    "true_claims": "Klaim Benar",
                    "false_claims": "Klaim Salah",
                    "mixed_claims": "Klaim Sebagian"
                }
            )
        else:
            st.info("Belum ada data tren tersedia")

# Export for use in main application
__all__ = ['AdvancedAnalytics', 'create_advanced_analytics_dashboard']
