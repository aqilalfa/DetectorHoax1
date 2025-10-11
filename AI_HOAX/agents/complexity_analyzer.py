# agents/complexity_analyzer.py
"""
Claim Complexity Analyzer - Analyzes claim complexity and provides investigation recommendations
"""

import math
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np


class ClaimComplexityAnalyzer:
    """
    Analyzes claim complexity and provides recommendations for investigation
    """
    
    def __init__(self):
        # Domain expertise requirements
        self.domain_expertise = {
            'medical': {'complexity_multiplier': 1.8, 'base_time': 15},
            'scientific': {'complexity_multiplier': 1.7, 'base_time': 12},
            'economic': {'complexity_multiplier': 1.6, 'base_time': 10},
            'political': {'complexity_multiplier': 1.4, 'base_time': 8},
            'technology': {'complexity_multiplier': 1.5, 'base_time': 9},
            'historical': {'complexity_multiplier': 1.3, 'base_time': 7},
            'social': {'complexity_multiplier': 1.2, 'base_time': 6},
            'general': {'complexity_multiplier': 1.0, 'base_time': 5}
        }
        
        # Complexity indicators
        self.complexity_keywords = {
            'high_complexity': [
                'penelitian', 'studi', 'jurnal', 'ilmiah', 'statistik', 'data',
                'analisis', 'korelasi', 'kausalitas', 'meta-analisis',
                'randomized', 'controlled', 'peer-reviewed', 'systematic review'
            ],
            'medium_complexity': [
                'laporan', 'survei', 'polling', 'trend', 'persentase',
                'mayoritas', 'sebagian besar', 'mengindikasikan'
            ],
            'technical_terms': [
                'algoritma', 'protein', 'molekul', 'genom', 'DNA', 'RNA',
                'quantum', 'neural', 'blockchain', 'AI', 'machine learning',
                'efikasi', 'prevalensi', 'korelasi', 'regresi'
            ]
        }
        
    def analyze_claim_complexity(self, claim: str) -> Dict[str, Any]:
        """
        Main method to analyze claim complexity - implements the requested function
        """
        try:
            # Input validation
            if not claim or not isinstance(claim, str):
                print(f"⚠️ Invalid claim input: {type(claim)}")
                claim = str(claim) if claim else "Unknown claim"
            
            # Calculate different aspects of complexity
            complexity_score = self.calculate_complexity(claim)
            required_expertise = self.determine_domain(claim)
            estimated_time = self.predict_investigation_time(claim)
            confidence_adjustment = self.suggest_threshold_adjustment(claim)
            
            # Additional analysis
            complexity_factors = self._analyze_complexity_factors(claim)
            recommendations = self._generate_recommendations(complexity_score, required_expertise)
            
            return {
                'complexity_score': complexity_score,
                'complexity_level': self._get_complexity_level(complexity_score),
                'required_expertise': required_expertise,
                'estimated_time': estimated_time,
                'confidence_adjustment': confidence_adjustment,
                'complexity_factors': complexity_factors,
                'recommendations': recommendations,
                'analysis_timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            print(f"❌ Error in complexity analysis: {e}")
            return self._get_default_analysis()
    
    def calculate_complexity(self, claim: str) -> float:
        """Calculate complexity score based on various factors"""
        try:
            # Input validation
            if not claim or not isinstance(claim, str):
                claim = str(claim) if claim else "Unknown claim"
            
            score = 0.0
            
            # Factor 1: Length and structure (0-20 points)
            length_score = min(20, len(claim.split()) * 0.5)
            score += length_score
            
            # Factor 2: Technical terminology (0-25 points)
            tech_score = self._calculate_technical_score(claim)
            score += tech_score
            
            # Factor 3: Quantitative claims (0-20 points)
            quant_score = self._calculate_quantitative_score(claim)
            score += quant_score
            
            # Factor 4: Multiple assertions (0-15 points)
            assertion_score = self._calculate_assertion_score(claim)
            score += assertion_score
            
            # Factor 5: Temporal complexity (0-10 points)
            temporal_score = self._calculate_temporal_score(claim)
            score += temporal_score
            
            # Factor 6: Causal relationships (0-10 points)
            causal_score = self._calculate_causal_score(claim)
            score += causal_score
            
            # Normalize to 0-100 scale
            normalized_score = min(100, score)
            
            return round(normalized_score, 2)
            
        except Exception as e:
            print(f"❌ Error calculating complexity score: {e}")
            return 50.0  # Default medium complexity
    
    def determine_domain(self, claim: str) -> str:
        """Determine the primary domain of expertise required"""
        # Input validation
        if not claim or not isinstance(claim, str):
            claim = str(claim) if claim else "Unknown claim"
            
        claim_lower = claim.lower()
        
        # Domain keywords
        domain_keywords = {
            'medical': [
                'kesehatan', 'obat', 'penyakit', 'virus', 'bakteri', 'vaksin',
                'medis', 'dokter', 'rumah sakit', 'terapi', 'diagnosis',
                'gejala', 'infeksi', 'antibiotik', 'vitamin', 'nutrisi'
            ],
            'scientific': [
                'penelitian', 'ilmiah', 'eksperimen', 'laboratorium', 'studi',
                'hipotesis', 'teori', 'bukti', 'analisis', 'metodologi'
            ],
            'economic': [
                'ekonomi', 'keuangan', 'harga', 'inflasi', 'investasi',
                'pasar', 'perdagangan', 'ekspor', 'impor', 'GDP', 'rupiah'
            ],
            'political': [
                'politik', 'pemerintah', 'presiden', 'menteri', 'kebijakan',
                'pemilu', 'partai', 'demokrasi', 'hukum', 'undang-undang'
            ],
            'technology': [
                'teknologi', 'digital', 'internet', 'AI', 'komputer',
                'software', 'aplikasi', 'data', 'algoritma', 'cyber'
            ],
            'historical': [
                'sejarah', 'masa lalu', 'perang', 'kolonial', 'kemerdekaan',
                'budaya', 'tradisi', 'warisan', 'peradaban'
            ],
            'social': [
                'sosial', 'masyarakat', 'budaya', 'komunitas', 'keluarga',
                'pendidikan', 'sekolah', 'universitas', 'agama'
            ]
        }
        
        # Score each domain
        domain_scores = {}
        for domain, keywords in domain_keywords.items():
            score = sum(1 for keyword in keywords if keyword in claim_lower)
            if score > 0:
                domain_scores[domain] = score
        
        # Return domain with highest score, or 'general' if no clear domain
        if domain_scores:
            return max(domain_scores.items(), key=lambda x: x[1])[0]
        else:
            return 'general'
    
    def predict_investigation_time(self, claim: str) -> Dict[str, Any]:
        """Predict investigation time requirements"""
        try:
            # Input validation
            if not claim or not isinstance(claim, str):
                claim = str(claim) if claim else "Unknown claim"
                
            complexity_score = self.calculate_complexity(claim)
            domain = self.determine_domain(claim)
            
            # Base time from domain
            domain_info = self.domain_expertise.get(domain, self.domain_expertise['general'])
            base_time = domain_info['base_time']
            multiplier = domain_info['complexity_multiplier']
            
            # Adjust based on complexity score
            complexity_factor = 1 + (complexity_score / 100)
            
            # Calculate estimated times
            estimated_minutes = base_time * multiplier * complexity_factor
            
            # Breakdown by investigation phase
            research_time = estimated_minutes * 0.4
            analysis_time = estimated_minutes * 0.3
            verification_time = estimated_minutes * 0.2
            reporting_time = estimated_minutes * 0.1
            
            return {
                'total_minutes': round(estimated_minutes, 1),
                'total_formatted': self._format_time(estimated_minutes),
                'breakdown': {
                    'research': round(research_time, 1),
                    'analysis': round(analysis_time, 1), 
                    'verification': round(verification_time, 1),
                    'reporting': round(reporting_time, 1)
                },
                'confidence': self._calculate_time_confidence(complexity_score)
            }
            
        except Exception as e:
            print(f"❌ Error predicting investigation time: {e}")
            return {
                'total_minutes': 10.0,
                'total_formatted': '10 minutes',
                'breakdown': {'research': 4, 'analysis': 3, 'verification': 2, 'reporting': 1},
                'confidence': 'medium'
            }
    
    def suggest_threshold_adjustment(self, claim: str) -> Dict[str, Any]:
        """Suggest confidence threshold adjustments based on complexity"""
        try:
            # Input validation
            if not claim or not isinstance(claim, str):
                claim = str(claim) if claim else "Unknown claim"
                
            complexity_score = self.calculate_complexity(claim)
            base_threshold = 70  # Default threshold
            
            # Adjust based on complexity
            if complexity_score >= 80:
                # Very complex claims need higher confidence
                adjustment = +15
                reason = "Klaim sangat kompleks memerlukan confidence tinggi"
            elif complexity_score >= 60:
                # Moderately complex claims
                adjustment = +10
                reason = "Klaim kompleks memerlukan confidence sedang-tinggi"
            elif complexity_score >= 40:
                # Simple to moderate claims
                adjustment = +5
                reason = "Klaim sederhana dengan confidence normal"
            else:
                # Very simple claims can use lower threshold
                adjustment = 0
                reason = "Klaim sederhana dapat menggunakan threshold standar"
            
            suggested_threshold = base_threshold + adjustment
            
            return {
                'base_threshold': base_threshold,
                'adjustment': adjustment,
                'suggested_threshold': min(95, max(50, suggested_threshold)),
                'reason': reason,
                'confidence_impact': self._assess_confidence_impact(adjustment)
            }
            
        except Exception as e:
            print(f"❌ Error suggesting threshold adjustment: {e}")
            return {
                'base_threshold': 70,
                'adjustment': 0,
                'suggested_threshold': 70,
                'reason': 'Default threshold',
                'confidence_impact': 'neutral'
            }
    
    def _calculate_technical_score(self, claim: str) -> float:
        """Calculate score based on technical terminology"""
        # Input validation
        if not claim or not isinstance(claim, str):
            return 0.0
            
        claim_lower = claim.lower()
        tech_count = 0
        
        # Count high complexity terms
        for term in self.complexity_keywords['high_complexity']:
            if term in claim_lower:
                tech_count += 2
                
        # Count technical terms
        for term in self.complexity_keywords['technical_terms']:
            if term in claim_lower:
                tech_count += 3
                
        return min(25, tech_count * 2)
    
    def _calculate_quantitative_score(self, claim: str) -> float:
        """Calculate score based on quantitative elements"""
        # Input validation
        if not claim or not isinstance(claim, str):
            return 0.0
            
        # Look for numbers, percentages, statistics
        number_pattern = r'\d+[\d\.,]*\s*(?:%|persen|kali|kali lipat|ribu|juta|miliar)'
        matches = re.findall(number_pattern, claim.lower())
        
        # Look for statistical terms
        stat_terms = ['rata-rata', 'median', 'standar deviasi', 'signifikan', 'korelasi']
        stat_count = sum(1 for term in stat_terms if term in claim.lower())
        
        return min(20, len(matches) * 5 + stat_count * 3)
    
    def _calculate_assertion_score(self, claim: str) -> float:
        """Calculate score based on number of assertions"""
        # Input validation
        if not claim or not isinstance(claim, str):
            return 0.0
            
        # Split by conjunctions and count assertions
        conjunctions = ['dan', 'serta', 'juga', 'sedangkan', 'namun', 'tetapi', 'karena']
        assertion_count = 1  # Start with 1 for the base claim
        
        for conj in conjunctions:
            assertion_count += claim.lower().count(conj)
        
        return min(15, assertion_count * 3)
    
    def _calculate_temporal_score(self, claim: str) -> float:
        """Calculate score based on temporal complexity"""
        # Input validation
        if not claim or not isinstance(claim, str):
            return 0.0
            
        temporal_terms = [
            'sejak', 'hingga', 'selama', 'dalam periode', 'tahun lalu',
            'dekade', 'abad', 'masa depan', 'jangka panjang'
        ]
        
        temporal_count = sum(1 for term in temporal_terms if term in claim.lower())
        return min(10, temporal_count * 2)
    
    def _calculate_causal_score(self, claim: str) -> float:
        """Calculate score based on causal relationships"""
        # Input validation
        if not claim or not isinstance(claim, str):
            return 0.0
            
        causal_terms = [
            'menyebabkan', 'mengakibatkan', 'karena', 'akibat',
            'dampak', 'efek', 'pengaruh', 'memicu'
        ]
        
        causal_count = sum(1 for term in causal_terms if term in claim.lower())
        return min(10, causal_count * 2.5)
    
    def _analyze_complexity_factors(self, claim: str) -> Dict[str, Any]:
        """Analyze specific complexity factors"""
        # Input validation
        if not claim or not isinstance(claim, str):
            claim = str(claim) if claim else "Unknown claim"
            
        return {
            'has_numbers': bool(re.search(r'\d+', claim)),
            'has_technical_terms': any(term in claim.lower() for term in self.complexity_keywords['technical_terms']),
            'has_causal_relationships': any(term in claim.lower() for term in ['menyebabkan', 'karena', 'akibat']),
            'multiple_assertions': claim.count(',') + claim.count('dan') + claim.count('serta') > 1,
            'temporal_references': any(term in claim.lower() for term in ['tahun', 'bulan', 'hari', 'masa']),
            'word_count': len(claim.split()),
            'sentence_count': claim.count('.') + claim.count('!') + claim.count('?') + 1
        }
    
    def _generate_recommendations(self, complexity_score: float, domain: str) -> List[str]:
        """Generate investigation recommendations"""
        recommendations = []
        
        if complexity_score >= 80:
            recommendations.extend([
                "Gunakan multiple sources untuk verifikasi",
                "Konsultasi dengan expert domain terkait",
                "Lakukan fact-checking berlapis",
                "Alokasikan waktu investigasi lebih lama"
            ])
        elif complexity_score >= 60:
            recommendations.extend([
                "Cari sumber akademik atau resmi",
                "Verifikasi data statistik yang diklaim",
                "Periksa metodologi penelitian jika ada"
            ])
        elif complexity_score >= 40:
            recommendations.extend([
                "Gunakan sumber terpercaya standar",
                "Lakukan cross-reference basic"
            ])
        else:
            recommendations.append("Investigasi standar sudah memadai")
        
        # Domain-specific recommendations
        domain_recs = {
            'medical': ["Cek guidelines medis resmi", "Konsultasi database medis"],
            'scientific': ["Verifikasi melalui jurnal peer-reviewed", "Cek metodologi penelitian"],
            'economic': ["Gunakan data resmi BPS/BI", "Cek tren historis"],
            'political': ["Verifikasi dengan sumber resmi pemerintah", "Cek multiple media"]
        }
        
        if domain in domain_recs:
            recommendations.extend(domain_recs[domain])
        
        return recommendations
    
    def _get_complexity_level(self, score: float) -> str:
        """Convert complexity score to level"""
        if score >= 80:
            return "very_high"
        elif score >= 60:
            return "high"
        elif score >= 40:
            return "medium"
        elif score >= 20:
            return "low"
        else:
            return "very_low"
    
    def _format_time(self, minutes: float) -> str:
        """Format time in human-readable format"""
        if minutes < 60:
            return f"{int(minutes)} menit"
        else:
            hours = int(minutes // 60)
            mins = int(minutes % 60)
            return f"{hours} jam {mins} menit"
    
    def _calculate_time_confidence(self, complexity_score: float) -> str:
        """Calculate confidence in time estimation"""
        if complexity_score >= 80:
            return "low"  # Very complex claims are hard to estimate
        elif complexity_score >= 60:
            return "medium"
        else:
            return "high"
    
    def _assess_confidence_impact(self, adjustment: int) -> str:
        """Assess impact of threshold adjustment"""
        if adjustment >= 15:
            return "high_impact"
        elif adjustment >= 10:
            return "medium_impact"
        elif adjustment >= 5:
            return "low_impact"
        else:
            return "neutral"
    
    def _get_default_analysis(self) -> Dict[str, Any]:
        """Return default analysis if error occurs"""
        return {
            'complexity_score': 50.0,
            'complexity_level': 'medium',
            'required_expertise': 'general',
            'estimated_time': {
                'total_minutes': 10.0,
                'total_formatted': '10 menit',
                'breakdown': {'research': 4, 'analysis': 3, 'verification': 2, 'reporting': 1},
                'confidence': 'medium'
            },
            'confidence_adjustment': {
                'base_threshold': 70,
                'adjustment': 0,
                'suggested_threshold': 70,
                'reason': 'Default analysis due to error',
                'confidence_impact': 'neutral'
            },
            'complexity_factors': {},
            'recommendations': ["Lakukan investigasi standar"],
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def test_functionality(self) -> bool:
        """Test the complexity analyzer functionality"""
        try:
            test_claims = [
                "Minum kopi baik untuk kesehatan",
                "Penelitian terbaru menunjukkan bahwa 85% pasien diabetes yang mengonsumsi suplemen omega-3 mengalami penurunan kadar gula darah sebesar 15% dalam periode 6 bulan",
                "Pemerintah akan menaikkan harga BBM bulan depan"
            ]
            
            for i, claim in enumerate(test_claims, 1):
                print(f"\n🧪 Test {i}: {claim[:50]}...")
                result = self.analyze_claim_complexity(claim)
                
                if all(key in result for key in ['complexity_score', 'required_expertise', 'estimated_time']):
                    print(f"✅ Complexity: {result['complexity_score']}")
                    print(f"✅ Domain: {result['required_expertise']}")
                    print(f"✅ Time: {result['estimated_time']['total_formatted']}")
                else:
                    print(f"❌ Test {i} failed - missing keys")
                    return False
            
            print("\n✅ All complexity analyzer tests passed!")
            return True
            
        except Exception as e:
            print(f"❌ Complexity analyzer test failed: {e}")
            return False

if __name__ == "__main__":
    # Test the analyzer
    analyzer = ClaimComplexityAnalyzer()
    success = analyzer.test_functionality()
    
    if success:
        print("🎉 Complexity Analyzer ready for integration!")
    else:
        print("❌ Complexity Analyzer needs fixes")
