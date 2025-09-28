import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from integrated_chatbot import GroundwaterChatbot
import time

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="INGRES Groundwater Assistant",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Mobile-Optimized CSS
# ---------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }

    .main .block-container {
        padding-top: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 100%;
    }

    /* Header styling */
    .header-box {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        color: #333;
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    .header-box h1 {
        background: linear-gradient(45deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }

    /* Card styling */
    .feature-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        transition: transform 0.3s ease;
    }

    .feature-card:hover {
        transform: translateY(-5px);
    }

    /* User message styling */
    .user-msg {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1.2rem;
        border-radius: 18px 18px 5px 18px;
        margin: 1rem 0;
        margin-left: 10%;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
    }

    /* Response container */
    .response-container {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border: 2px solid rgba(16, 185, 129, 0.2);
        border-left: 4px solid #10b981;
        padding: 1.5rem;
        margin: 1rem 0;
        margin-right: 10%;
        border-radius: 18px 18px 18px 5px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
    }

    .response-header {
        color: #059669;
        font-weight: bold;
        margin-bottom: 1rem;
        font-size: 1.2rem;
    }

    .response-content {
        color: #1f2937;
        line-height: 1.7;
        white-space: pre-wrap;
    }

    /* Input styling */
    .input-container {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    .stTextInput > div > div > input {
        font-size: 1.1rem !important;
        padding: 15px 20px !important;
        border: 2px solid #667eea !important;
        border-radius: 12px !important;
        background: white !important;
        color: #333 !important;
        font-weight: 500 !important;
    }

    .stTextInput > div > div > input:focus {
        outline: none !important;
        border-color: #4f46e5 !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1) !important;
        background: white !important;
        color: #1a1a1a !important;
    }

    .stTextInput > div > div > input::placeholder {
        color: #9ca3af !important;
        opacity: 0.8 !important;
    }

    .stSelectbox > div > div > select {
        border: 2px solid #667eea !important;
        border-radius: 8px !important;
        padding: 8px !important;
        background: white !important;
        color: #333 !important;
        font-weight: 500 !important;
    }

    .stSelectbox > div > div > select:focus {
        outline: none !important;
        border-color: #4f46e5 !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1) !important;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.5rem !important;
        border: none !important;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3) !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px) !important;
    }

    /* Metric styling */
    .metric-card {
        background: rgba(102, 126, 234, 0.1);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }

    /* Comparison section */
    .comparison-container {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Additional input visibility fixes */
    .stTextInput label {
        color: #333 !important;
        font-weight: 600 !important;
        margin-bottom: 8px !important;
    }

    /* Ensure text is always visible */
    input[type="text"] {
        color: #1a1a1a !important;
        background-color: white !important;
        -webkit-text-fill-color: #1a1a1a !important;
    }

    /* Fix for autocomplete styling */
    input:-webkit-autofill,
    input:-webkit-autofill:hover,
    input:-webkit-autofill:focus {
        -webkit-box-shadow: 0 0 0px 1000px white inset !important;
        -webkit-text-fill-color: #1a1a1a !important;
        color: #1a1a1a !important;
    }
    @media (max-width: 768px) {
        .header-box h1 {
            font-size: 1.8rem !important;
        }

        .user-msg, .response-container {
            margin-left: 0 !important;
            margin-right: 0 !important;
        }

        .main .block-container {
            padding-left: 0.5rem;
            padding-right: 0.5rem;
        }

        .feature-card {
            padding: 1rem;
            margin: 0.5rem 0;
        }
    }

    /* Hide streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {visibility: hidden;}
    header {visibility: hidden;}

    /* Loading animation */
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid rgba(102, 126, 234, 0.3);
        border-radius: 50%;
        border-top-color: #667eea;
        animation: spin 1s ease-in-out infinite;
    }

    @keyframes spin {
        to { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# Initialize Session State
# ---------------------------
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'chatbot' not in st.session_state:
    st.session_state.chatbot = None

if 'processing' not in st.session_state:
    st.session_state.processing = False

if 'comparison_mode' not in st.session_state:
    st.session_state.comparison_mode = False


# ---------------------------
# Load Chatbot
# ---------------------------
@st.cache_resource
def load_chatbot():
    try:
        chatbot = GroundwaterChatbot()
        return chatbot, True
    except Exception as e:
        st.error(f"Error loading chatbot: {str(e)}")
        return None, False


if st.session_state.chatbot is None:
    with st.spinner("🔄 Loading INGRES Groundwater Assistant..."):
        chatbot, success = load_chatbot()
        if success:
            st.session_state.chatbot = chatbot

# ---------------------------
# HEADER
# ---------------------------
st.markdown("""
<div class="header-box">
    <h1>💧 INGRES Groundwater Assistant</h1>
    <p style="font-size: 1.1rem; color: #666; margin: 0;">AI-powered analysis of groundwater data across India</p>
    <div style="margin-top: 1rem; font-size: 0.9rem; color: #888;">
        📊 Real-time data • 🏛️ All states covered • 📱 Mobile optimized
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------
# Check chatbot
# ---------------------------
if st.session_state.chatbot is None:
    st.error("🚫 Failed to load chatbot. Please check your data file and reload.")
    st.stop()

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.markdown("### 🎛️ Control Center")

    # Mode selection
    mode = st.radio(
        "Select Mode:",
        ["💬 Chat Mode", "⚖️ Comparison Mode"],
        index=0 if not st.session_state.comparison_mode else 1
    )

    st.session_state.comparison_mode = mode == "⚖️ Comparison Mode"

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    if st.button("🔄 Reload Data"):
        st.cache_resource.clear()
        st.session_state.chatbot = None
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Database Overview")

    if st.session_state.chatbot:
        df = st.session_state.chatbot.df

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 1.5rem; font-weight: 700; color: #667eea;">{len(df):,}</div>
                <div style="color: #666; font-size: 0.9rem;">Records</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 1.5rem; font-weight: 700; color: #667eea;">{df['district'].nunique()}</div>
                <div style="color: #666; font-size: 0.9rem;">Districts</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 1.5rem; font-weight: 700; color: #667eea;">{df['state'].nunique()}</div>
                <div style="color: #666; font-size: 0.9rem;">States</div>
            </div>
            """, unsafe_allow_html=True)

            years = sorted(df['year'].unique())
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 1.2rem; font-weight: 700; color: #667eea;">{years[0]}-{years[-1]}</div>
                <div style="color: #666; font-size: 0.9rem;">Data Period</div>
            </div>
            """, unsafe_allow_html=True)

# ---------------------------
# Main Content Based on Mode
# ---------------------------
if not st.session_state.comparison_mode:
    # CHAT MODE
    st.markdown("### 🚀 Quick Actions")

    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

    quick_actions = [
        ("🚨 Critical Areas", "show critical groundwater areas"),
        ("✅ Safe Areas", "show safe groundwater areas"),
        ("🇮🇳 National Summary", "national groundwater summary"),
        ("📊 Karnataka Example", "groundwater summary of Karnataka")
    ]

    for i, (label, query) in enumerate(quick_actions):
        with [col1, col2, col3, col4][i]:
            if st.button(label, key=f"quick_{i}", use_container_width=True):
                st.session_state.current_query = query

    # INPUT SECTION
    st.markdown("""
    <div class="input-container">
        <h3 style="color: #667eea; margin-bottom: 1rem;">💬 Ask Your Question</h3>
        <p style="color: #666; margin-bottom: 1rem;">Try queries like: "groundwater summary of Gujarat", "critical areas in Punjab", "compare Karnataka and Tamil Nadu"</p>
    </div>
    """, unsafe_allow_html=True)

    user_input = st.text_input(
        "Enter your query:",
        placeholder="e.g., groundwater summary of Karnataka, critical areas in Punjab, compare states",
        key="user_input",
        label_visibility="collapsed"
    )

    col_analyze, col_example = st.columns([3, 1])

    with col_analyze:
        analyze_clicked = st.button("🔍 Analyze Query", type="primary", disabled=st.session_state.processing,
                                    use_container_width=True)

    with col_example:
        if st.button("📝 Try Example", use_container_width=True):
            st.session_state.current_query = "groundwater summary of Gujarat"

else:
    # COMPARISON MODE
    st.markdown("""
    <div class="comparison-container">
        <h3 style="color: #333; margin-bottom: 1.5rem; text-align: center;">⚖️ State/District Comparison Tool</h3>
        <p style="color: #666; text-align: center; margin-bottom: 2rem;">Compare groundwater data between different states or districts</p>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📍 First Location")
            location1 = st.selectbox(
                "Select State/District:",
                options=[""] + sorted(st.session_state.chatbot.df['state'].unique()) if st.session_state.chatbot else [
                    ""],
                key="location1"
            )

        with col2:
            st.markdown("#### 📍 Second Location")
            location2 = st.selectbox(
                "Select State/District:",
                options=[""] + sorted(st.session_state.chatbot.df['state'].unique()) if st.session_state.chatbot else [
                    ""],
                key="location2"
            )

    col_compare, col_preset = st.columns([2, 1])

    with col_compare:
        if st.button("⚖️ Compare Locations", type="primary", disabled=not location1 or not location2,
                     use_container_width=True):
            if location1 and location2:
                query = f"compare {location1} vs {location2} groundwater data"
                st.session_state.current_query = query
                analyze_clicked = True

    with col_preset:
        if st.button("📊 Punjab vs Gujarat", use_container_width=True):
            st.session_state.current_query = "compare Punjab vs Gujarat groundwater data"
            analyze_clicked = True

# ---------------------------
# Process Query
# ---------------------------
query = getattr(st.session_state, 'current_query', user_input if not st.session_state.comparison_mode else "")

if ((analyze_clicked if not st.session_state.comparison_mode else hasattr(st.session_state, 'current_query'))
    or (hasattr(st.session_state,
                'current_query') and st.session_state.current_query)) and not st.session_state.processing:

    if query and query.strip():
        st.session_state.processing = True

        # Show processing indicator
        with st.spinner("🔍 Analyzing your question..."):
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)

            try:
                result = st.session_state.chatbot.handle_query(query)

                new_chat = {
                    'user': query,
                    'bot': result.get("answer", "No data found."),
                    'charts': result.get("charts", []),
                    'timestamp': time.strftime("%H:%M")
                }

                # Prevent duplicates
                if not st.session_state.chat_history or st.session_state.chat_history[-1]['user'] != query:
                    st.session_state.chat_history.append(new_chat)

                # Clear query
                if hasattr(st.session_state, 'current_query'):
                    del st.session_state.current_query

                st.session_state.processing = False
                progress_bar.empty()
                st.rerun()

            except Exception as e:
                st.session_state.processing = False
                progress_bar.empty()
                st.error(f"❌ Error: {str(e)}")

# ---------------------------
# CHAT DISPLAY
# ---------------------------
if st.session_state.chat_history:
    st.markdown("---")
    st.markdown("### 📜 Conversation History")

    # Display all conversations
    for i, chat in enumerate(reversed(st.session_state.chat_history)):
        # User message
        st.markdown(f"""
        <div class="user-msg">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div><strong>🧑 You:</strong> {chat['user']}</div>
                <div style="font-size: 0.8rem; opacity: 0.8;">{chat.get('timestamp', '')}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Bot response
        st.markdown(f"""
        <div class="response-container">
            <div class="response-header">🤖 Assistant Response:</div>
            <div class="response-content">{chat['bot']}</div>
        </div>
        """, unsafe_allow_html=True)

        # Charts
        if chat.get('charts'):
            st.markdown("#### 📊 Analysis Charts")
            for j, chart in enumerate(chat['charts']):
                if chart:
                    st.plotly_chart(chart, use_container_width=True, key=f"chart_{i}_{j}")

        if i < len(st.session_state.chat_history) - 1:
            st.markdown("<hr style='margin: 2rem 0; border: 1px solid rgba(102, 126, 234, 0.2);'>",
                        unsafe_allow_html=True)

else:
    # Show examples when no chat history
    st.markdown("""
    <div class="feature-card">
        <h4 style="color: #333; margin-bottom: 1rem;">💡 Example Queries to Get Started:</h4>
    </div>
    """, unsafe_allow_html=True)

    examples = [
        ("🔍 Groundwater summary of Karnataka", "groundwater summary of Karnataka"),
        ("🚨 Show critical groundwater areas", "show critical groundwater areas"),
        ("✅ Show safe groundwater areas", "show safe groundwater areas"),
        ("🌊 National groundwater summary", "national groundwater summary"),
        ("📈 Punjab groundwater analysis", "groundwater summary of Punjab"),
        ("⚖️ Compare Gujarat vs Rajasthan", "compare Gujarat vs Rajasthan"),
    ]

    example_cols = st.columns(2)
    for i, (display_text, query) in enumerate(examples):
        with example_cols[i % 2]:
            if st.button(display_text, key=f"example_{i}", use_container_width=True):
                st.session_state.current_query = query
                st.rerun()

# ---------------------------
# Enhanced Footer with Tips
# ---------------------------
st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 💡 Tips for Better Results")
    st.info("""
    🔍 **Try these query patterns:**
    - "Groundwater summary of [State Name]"
    - "Critical areas in [Region]" 
    - "Compare [State A] vs [State B]"
    - "Safe groundwater areas"
    - "National groundwater trends"

    📱 **Mobile tip:** Use landscape mode for better chart viewing!
    """)

with col2:
    st.markdown("### 🎯 Quick Stats")
    if st.session_state.chatbot:
        df = st.session_state.chatbot.df

        # Calculate some quick stats
        critical_areas = len(
            df[df['stage_of_extraction_pct_total'] > 100]) if 'stage_of_extraction_pct_total' in df.columns else 0
        safe_areas = len(
            df[df['stage_of_extraction_pct_total'] <= 50]) if 'stage_of_extraction_pct_total' in df.columns else 0

        st.metric("🚨 Critical Areas", f"{critical_areas:,}")
        st.metric("✅ Safe Areas", f"{safe_areas:,}")
        st.metric("📊 Queries Processed", len(st.session_state.chat_history))

# Final footer
st.success(
    "💧 **INGRES Groundwater Assistant** | Data from Central Ground Water Board, India | Powered by AI | 📱 Mobile Optimized")

# ---------------------------
# Auto-refresh for mobile optimization
# ---------------------------
st.markdown("""
<script>
// Mobile-specific optimizations
if (window.innerWidth < 768) {
    // Hide sidebar on mobile after interaction
    setTimeout(function() {
        const sidebar = document.querySelector('[data-testid="stSidebar"]');
        if (sidebar) {
            sidebar.style.transform = 'translateX(-100%)';
        }
    }, 3000);
}

// Auto-scroll to latest message
const messages = document.querySelectorAll('.user-msg, .response-container');
if (messages.length > 0) {
    messages[messages.length - 1].scrollIntoView({ behavior: 'smooth' });
}
</script>
""", unsafe_allow_html=True)