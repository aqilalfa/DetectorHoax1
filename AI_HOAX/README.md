# 🕵️‍♂️ Sistem Multi-Agent Anti-Hoax Indonesia 

Sistem canggih berbasis AI untuk fact-checking dengan arsitektur multi-agent yang bekerja secara terpadu untuk menganalisis klaim, meneliti bukti, dan menghasilkan laporan komprehensif dalam Bahasa Indonesia.

## ✨ Fitur Utama

- **🤖 Arsitektur Multi-Agent**: AI agents yang terkoordinasi untuk fact-checking komprehensif
- **📊 Analisis Kompleksitas**: Sistem penilaian kompleksitas 0-100 dengan estimasi waktu
- **🔍 Riset Otomatis**: Pencarian web cerdas dan validasi sumber otomatis
- **⚖️ Evaluasi Kredibilitas**: Penilaian reliabilitas sumber dan deteksi bias
- **🧠 Sistem Memori**: Pembelajaran dari investigasi sebelumnya dengan vector storage
- **🇮🇩 Dukungan Bahasa Indonesia**: Laporan fact-check dalam Bahasa Indonesia natif
- **⚡ Pemrosesan Real-time**: Interface Streamlit dengan update progress langsung
- **🎯 Mode Investigasi**: Cepat, Standar, Mendalam, dan Otomatis
- **📈 Analytics**: Dashboard analitik untuk tracking performa

## 🏗️ Arsitektur Sistem

### Core Agents Enhanced v2.0
1. **🎯 Enhanced Project Manager**
   - Koordinasi workflow dan analisis kompleksitas
   - Mode selection otomatis berdasarkan kompleksitas klaim
   - Semantic decomposition dan multi-perspective strategy
   - Confidence threshold adjustment dinamis

2. **🔍 Enhanced Research Agent**
   - Multi-source data collection (Tavily, Wikipedia, DuckDuckGo)
   - URL validation dan content extraction canggih
   - Parallel processing untuk pengumpulan data cepat
   - Domain expertise detection dan specialized search

3. **⚖️ Enhanced Credibility Analyst**
   - Enhanced source reliability evaluation
   - Advanced bias detection dan filtering
   - Multi-layered credibility scoring
   - Evidence synthesis dan consistency checking

4. **📝 Enhanced Report Writer**
   - Comprehensive Indonesian fact-check reports
   - Multi-perspective evidence synthesis
   - Advanced uncertainty quantification
   - Bias-aware assessment dan reporting

### Komponen Pendukung
- **🧠 Memory System**: SQLite + ChromaDB untuk pembelajaran berkelanjutan
- **🔄 Workflow Engine**: Sequential processing dengan error handling
- **🔍 Vector Store**: Semantic search untuk klaim serupa
- **🔇 Warning Suppression**: Operasi bersih tanpa warning yang mengganggu
- **📊 Analytics System**: Advanced analytics dengan insights dashboard

## 📦 Struktur Project

```
AI_HOAX/
├── main_app.py                     # Aplikasi Streamlit utama
├── main.py                         # Entry point alternatif
├── requirements.txt                # Dependencies Python
├── .env                           # Environment variables
├── advanced_warning_suppression.py # Warning management
├── README.md                      # File ini
│
├── agents/                        # Implementasi AI Agents Enhanced v2.0
│   ├── __init__.py
│   ├── complexity_analyzer.py     # Claim complexity scoring
│   ├── enhanced_project_manager.py # Workflow coordination v2.0
│   ├── enhanced_research_agent.py  # Multi-source research v2.0
│   ├── enhanced_credibility_analyst.py # Advanced credibility v2.0
│   ├── enhanced_report_writer.py   # Comprehensive reporting v2.0
│   └── (legacy agents)            # Versi sebelumnya
│
├── graph/                         # Workflow management
│   ├── __init__.py
│   ├── state.py                   # State management dengan datetime support
│   └── workflow.py                # Sequential workflow engine
│
├── memory/                        # Memory dan learning system
│   ├── __init__.py
│   └── memory_system.py           # SQLite + ChromaDB integration
│
├── tools/                         # Custom utilities
│   ├── __init__.py
│   └── custom_tools.py            # Specialized fact-checking tools
│
├── analytics/                     # Advanced analytics system
│   ├── __init__.py
│   └── advanced_analytics.py      # Analytics dan insights dashboard
│
├── memory_data/                   # Persistent data storage
│   ├── fact_check_memory.db       # SQLite database
│   └── chroma_db/                 # Vector database
│
└── vectorstore/                   # Vector embeddings storage
```

## 🛠️ Instalasi & Setup

### Persyaratan Sistem
- Python 3.9+
- Virtual environment (direkomendasikan)
- RAM minimum 4GB (8GB untuk mode Mendalam)

### 1. Clone Repository
```bash
git clone <repository-url>
cd AI_HOAX
```

### 2. Buat Virtual Environment
```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# Linux/Mac:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Konfigurasi Environment
Buat file `.env` dengan API keys:
```env
# LLM API (Required)
GROQ_API_KEY=your_groq_api_key_here

# Search API (Required)
TAVILY_API_KEY=your_tavily_api_key_here

# Optional - untuk fitur tambahan
GOOGLE_API_KEY=your_google_api_key
```

### 5. Jalankan Aplikasi
```bash
streamlit run main_app.py
```

## 🔑 API Keys yang Diperlukan

### API Utama (Wajib)
- **GROQ API**: Untuk LLM processing (Gemma2-9B-IT model)
  - Daftar di: https://console.groq.com/
  - Free tier tersedia
- **Tavily API**: Untuk web search dan research
  - Daftar di: https://app.tavily.com/
  - Free tier tersedia

### API Tambahan (Opsional)
- **Google API**: Untuk enhanced search capabilities

## 💡 Cara Penggunaan

### Penggunaan Dasar
1. **Mulai Aplikasi**: Jalankan `streamlit run main_app.py`
2. **Input Klaim**: Masukkan klaim dalam Bahasa Indonesia atau Inggris
3. **Pilih Mode**: Pilih mode investigasi atau biarkan sistem memilih otomatis
4. **Review Analisis**: Lihat skor kompleksitas dan strategi investigasi
5. **Monitor Progress**: Pantau eksekusi agent secara real-time
6. **Baca Laporan**: Dapatkan hasil fact-check komprehensif
7. **Berikan Feedback**: Bantu sistem belajar dengan thumbs up/down

### Mode Investigasi
- **⚡ Cepat**: 8 sumber, analisis ringan (2-3 menit)
- **🎯 Standar**: 15 sumber, analisis seimbang (3-5 menit)
- **🔍 Mendalam**: 25 sumber, analisis komprehensif (5-10 menit)
- **🤖 Otomatis**: Sistem memilih mode berdasarkan kompleksitas klaim

## 🧠 Fitur-Fitur Canggih

### Analisis Kompleksitas
- **Scoring**: Skala 0-100 berdasarkan multiple factors
- **Time Estimation**: Prediksi durasi investigasi
- **Domain Detection**: Identifikasi area expertise yang diperlukan
- **Confidence Thresholds**: Persyaratan reliabilitas dinamis

### Sistem Memori
- **Similar Claims**: Menemukan investigasi serupa sebelumnya
- **Source Learning**: Meningkatkan penilaian kredibilitas dari waktu ke waktu
- **User Feedback**: Mengintegrasikan rating pengguna untuk akurasi lebih baik
- **Vector Search**: Pencocokan kesamaan semantik

### Quality Control
- **Multi-source Validation**: Membutuhkan multiple sumber kredibel
- **Bias Detection**: Mengidentifikasi potential source bias
- **Consistency Checking**: Verifikasi informasi lintas sumber
- **Evidence Grading**: Kategorisasi kekuatan bukti

### Enhanced Confidence Calculation
- **Baseline Protection**: Mencegah confidence sangat rendah untuk "no evidence"
- **Multi-factor Assessment**: Evidence quality, expert consensus, bias analysis
- **Range Estimation**: Confidence intervals untuk uncertainty quantification
- **Adaptive Thresholds**: Threshold dinamis berdasarkan domain dan complexity

## 📊 Status Sistem

### ✅ Komponen Operasional
- **✅ Enhanced Project Manager v2.0**: Mode selection dan complexity analysis
- **✅ Enhanced Research Pipeline v2.0**: Multi-source collection dan validation  
- **✅ Enhanced Credibility Analysis v2.0**: Advanced scoring dan bias detection
- **✅ Enhanced Report Writer v2.0**: Comprehensive Indonesian reporting
- **✅ Memory Integration**: Learning dan similarity detection
- **✅ Error Handling**: Comprehensive error management
- **✅ Warning Suppression**: Clean operation environment
- **✅ DateTime Handling**: Fixed AttributeError issues
- **✅ Confidence Calculation**: Improved logic untuk edge cases

### 🔧 Recent Fixes (August 2025)
- **Fixed**: Confidence calculation stuck at 14% (enhanced baseline scoring)
- **Fixed**: VerificationResult UnboundLocalError (proper import placement)
- **Fixed**: start_time AttributeError (datetime type consistency)
- **Enhanced**: Evidence quality assessment untuk "no sources" scenarios
- **Improved**: UI error handling dengan graceful fallbacks

## 🔧 Detail Teknis

### Framework & Libraries
- **Frontend**: Streamlit untuk web interface
- **LLM**: Groq dengan Gemma2-9B-IT model
- **Search**: Tavily API untuk web research
- **Database**: SQLite untuk structured data
- **Vector DB**: ChromaDB untuk embeddings
- **Language**: Python 3.9+ dengan async support

### Performa
- **Processing Speed**: 2-5 menit per klaim (tergantung mode)
- **Source Collection**: 8-25 sumber per query (tergantung mode)
- **Credibility Filtering**: 70%+ confidence threshold
- **Memory Efficiency**: Optimized vector storage
- **Scalability**: Mendukung concurrent investigations

### Keamanan & Privacy
- **Data Protection**: Tidak menyimpan data sensitif pengguna
- **API Security**: Secure handling untuk API keys
- **Rate Limiting**: Respect untuk API rate limits
- **Error Sanitization**: Clean error messages tanpa data exposure

## 🔍 Troubleshooting

### Error Umum
1. **API Key Missing**: Pastikan `.env` file dengan GROQ_API_KEY dan TAVILY_API_KEY
2. **Import Error**: Jalankan `pip install -r requirements.txt`
3. **Memory Error**: Gunakan mode Cepat untuk investigasi ringan
4. **Network Timeout**: Periksa koneksi internet dan proxy settings

### Performance Issues
1. **Slow Response**: Pilih mode Cepat atau kurangi complexity threshold
2. **High Memory Usage**: Restart aplikasi secara berkala
3. **API Rate Limits**: Tunggu beberapa menit dan coba lagi

## 🤝 Contributing

Sistem ini adalah production-ready fact-checking system. Untuk modifikasi atau perbaikan:
- Pastikan semua fungsi inti tetap berfungsi
- Pertahankan error handling yang ada
- Jaga kompatibilitas memory system
- Pertahankan dukungan Bahasa Indonesia

## 📄 Lisensi

Educational/Research use. Mohon hormati API rate limits dan terms of service untuk layanan eksternal.

## 📞 Dukungan

Untuk issues teknis:
1. Periksa logs di Streamlit terminal
2. Validasi API keys di `.env` file
3. Cek koneksi internet untuk web research
4. Restart aplikasi jika ada memory issues

---

**Status**: ✅ Production Ready | **Terakhir Updated**: Agustus 2025 | **Versi**: 2.1.0 Enhanced

**⚡ Enhanced Features**: Advanced confidence calculation, improved error handling, comprehensive reporting, multi-mode investigation, memory-based learning.
# DetectorHoax1
