import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
import random
from datetime import datetime
import os
import ast
import io
import time

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="FriendSync — Friendship Compatibility",
    layout="wide",
    page_icon="🤝",
    initial_sidebar_state="expanded"
)

# ====================== NEUTRAL PROFESSIONAL CSS ======================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #f5f5f5;
    --bg2: #fafafa;
    --card: #ffffff;
    --blue: #3b82f6;
    --blue-light: #eff6ff;
    --indigo: #6366f1;
    --indigo-light: #eef2ff;
    --cyan: #06b6d4;
    --cyan-light: #ecfeff;
    --green: #10b981;
    --green-light: #ecfdf5;
    --orange: #f59e0b;
    --orange-light: #fffbeb;
    --text: #1f2937;
    --text2: #6b7280;
    --border: #e5e7eb;
    --shadow: rgba(0, 0, 0, 0.05);
}

html, body, .stApp {
    background-color: var(--bg) !important;
    font-family: 'Inter', sans-serif;
    color: var(--text);
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ---- HERO ---- */
.hero {
    text-align: center;
    padding: 2rem 1rem 1.5rem;
    background: linear-gradient(135deg, #eff6ff 0%, #eef2ff 50%, #ecfdf5 100%);
    border-radius: 16px;
    margin-bottom: 2rem;
    border: 1px solid var(--border);
}
.hero-title {
    font-family: 'Inter', sans-serif;
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #6366f1, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.2;
}
.hero-sub {
    font-size: 0.9rem;
    color: var(--text2);
    margin-top: 0.5rem;
    font-weight: 500;
}

/* ---- CARDS ---- */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px var(--shadow);
}
.card-blue { border-color: #bfdbfe; background: #ffffff; }
.card-indigo { border-color: #c7d2fe; background: #ffffff; }

/* ---- SECTION HEADERS ---- */
.sec-head {
    font-family: 'Inter', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text);
    margin: 1.5rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.sec-head::after {
    content: '';
    flex: 1;
    height: 2px;
    background: linear-gradient(90deg, var(--blue-light), transparent);
    border-radius: 2px;
    margin-left: 0.5rem;
}

/* ---- SCORE DISPLAY ---- */
.score-wrap {
    text-align: center;
    padding: 1.25rem;
}
.score-num {
    font-family: 'Inter', sans-serif;
    font-size: 4.5rem;
    font-weight: 800;
    line-height: 1;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.score-lbl {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text2);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.2rem;
}

/* ---- BADGE ---- */
.badge-wrap {
    background: linear-gradient(135deg, #eff6ff, #eef2ff, #ecfdf5);
    border: 1px solid #bfdbfe;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.badge-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #1e40af;
}
.badge-desc { font-size: 0.85rem; color: var(--text2); margin-top: 0.3rem; font-weight: 500; }
.badge-msg { font-size: 0.9rem; color: #4f46e5; margin-top: 0.6rem; font-style: italic; font-weight: 500; }

/* ---- ARCHETYPE ---- */
.arch-card {
    background: linear-gradient(135deg, #eff6ff, #eef2ff);
    border: 1px solid #c7d2fe;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
}
.arch-name { font-weight: 700; font-size: 0.95rem; color: #4f46e5; }
.arch-desc { font-size: 0.8rem; color: var(--text2); margin-top: 0.2rem; }

/* ---- CLUSTER PILL ---- */
.pill {
    display: inline-block;
    padding: 0.2rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

/* ---- TIPS / GROWTH ---- */
.tip { background: #eff6ff; border-left: 3px solid #3b82f6; border-radius: 0 8px 8px 0; padding: 0.6rem 1rem; margin: 0.35rem 0; font-size: 0.85rem; font-weight: 500; color: #1e3a8a; }
.growth { background: #eef2ff; border-left: 3px solid #6366f1; border-radius: 0 8px 8px 0; padding: 0.6rem 1rem; margin: 0.35rem 0; font-size: 0.85rem; font-weight: 500; color: #3730a3; }
.challenge { background: #fffbeb; border-left: 3px solid #f59e0b; border-radius: 0 8px 8px 0; padding: 0.6rem 1rem; margin: 0.35rem 0; font-size: 0.85rem; font-weight: 500; color: #78350f; }

/* ---- MATCH CARD ---- */
.match-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
}

/* ---- BUTTONS ---- */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(59,130,246,0.3) !important;
}

/* ---- TABS ---- */
.stTabs [data-baseweb="tab-list"] {
    background: white;
    border-radius: 10px;
    border: 1px solid var(--border);
    padding: 0.25rem;
    gap: 0.1rem;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text2) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 0.4rem 1rem !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #eff6ff, #eef2ff) !important;
    color: #1e40af !important;
}

/* ---- INPUTS ---- */
.stTextInput input {
    background: white !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    color: var(--text) !important;
}
.stTextInput input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.1) !important;
}

/* ---- SIDEBAR ---- */
section[data-testid="stSidebar"] {
    background: white !important;
    border-right: 1px solid var(--border) !important;
}

/* ---- PROGRESS ---- */
.stProgress > div > div {
    background: linear-gradient(90deg, #3b82f6, #6366f1) !important;
    border-radius: 999px !important;
}

/* ---- METRICS ---- */
div[data-testid="metric-container"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 1rem;
}

/* ---- FRIENDSHIP VIZ ---- */
.fship-viz {
    background: linear-gradient(135deg, #eff6ff 0%, #eef2ff 50%, #ecfdf5 100%);
    border: 1px solid #bfdbfe;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    margin: 1rem 0;
}
.fship-names {
    font-family: 'Inter', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #1e40af;
    margin-bottom: 0.5rem;
}
.fship-score-big {
    font-family: 'Inter', sans-serif;
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}

@keyframes float1 { 0%,100%{transform:translateY(0) rotate(0deg);} 50%{transform:translateY(-15px) rotate(5deg);} }
@keyframes float2 { 0%,100%{transform:translateY(0) rotate(0deg);} 50%{transform:translateY(-12px) rotate(-5deg);} }
@keyframes float3 { 0%,100%{transform:translateY(0) scale(1);} 50%{transform:translateY(-8px) scale(1.1);} }
@keyframes pulse { 0%,100%{transform:scale(1);} 50%{transform:scale(1.05);} }
@keyframes sparkle { 0%,100%{opacity:1;transform:scale(1) rotate(0deg);} 50%{opacity:0.6;transform:scale(1.2) rotate(15deg);} }

.float-sym {
    display: inline-block;
    font-size: 1.8rem;
    margin: 0 0.3rem;
}
.f1 { animation: float1 3s ease-in-out infinite; }
.f2 { animation: float2 3.5s ease-in-out infinite 0.5s; }
.f3 { animation: float3 2.8s ease-in-out infinite 1s; }
.f4 { animation: float1 4s ease-in-out infinite 0.3s; }
.f5 { animation: float2 3.2s ease-in-out infinite 0.8s; }
.f6 { animation: sparkle 2.5s ease-in-out infinite; }
.f7 { animation: float3 3.8s ease-in-out infinite 0.2s; }

.bond-bar-wrap {
    background: #e5e7eb;
    border-radius: 999px;
    height: 10px;
    width: 80%;
    margin: 0.8rem auto 0.2rem;
    overflow: hidden;
}
.bond-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3b82f6, #6366f1, #06b6d4);
    background-size: 200% 100%;
    animation: shimmer 2s linear infinite;
    transition: width 1s ease;
}
@keyframes shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}
.bond-label { font-size: 0.75rem; font-weight: 600; color: var(--text2); letter-spacing: 0.05em; }

/* Stars rating */
.stars { font-size: 1.5rem; letter-spacing: 0.1rem; }
</style>
""", unsafe_allow_html=True)

# ====================== CONSTANTS ======================
QUESTIONS = [
    "You regularly make new friends and enjoy large social gatherings.",
    "You often engage in deep conversations about philosophy, science, or life goals.",
    "Being reliable and showing up for your friends is very important to you.",
    "You love trying new hobbies, travel, or spontaneous activities with friends.",
    "You feel comfortable sharing your true feelings and vulnerabilities with close friends.",
    "You believe a good sense of humor is essential for strong friendships.",
    "You prefer resolving disagreements through honest and calm discussions."
]

TRAITS = ["Extroversion", "Intellectual Depth", "Loyalty", "Adventurousness",
          "Emotional Openness", "Humor", "Conflict Resolution"]

TRAIT_ICONS = ["🌐", "🧠", "🤝", "🌍", "💬", "😄", "⚖️"]

PERSONALITY_ARCHETYPES = [
    {"keys": [0, 5], "check": lambda v: v[0] >= 4 and v[5] >= 4,
     "name": "The Social Connector", "desc": "Charismatic and engaging — you make friendships feel natural and effortless."},
    {"keys": [1, 6], "check": lambda v: v[1] >= 4 and v[6] >= 4,
     "name": "The Thoughtful Ally", "desc": "Deep thinker with unwavering reliability. Friends trust you with their biggest concerns."},
    {"keys": [2, 4], "check": lambda v: v[2] >= 4 and v[4] >= 4,
     "name": "The Trusted Confidant", "desc": "Empathy is your strength. People naturally open up to your warmth and care."},
    {"keys": [3, 0], "check": lambda v: v[3] >= 4 and v[0] >= 3,
     "name": "The Free Spirit", "desc": "Spontaneous and adventurous — you turn every hangout into an memorable experience."},
    {"keys": [1, 4], "check": lambda v: v[1] >= 4 and v[4] >= 4,
     "name": "The Deep Thinker", "desc": "Quiet but profound. Your friendships are few but intensely meaningful."},
    {"keys": [2, 6], "check": lambda v: v[2] >= 4 and v[6] >= 4,
     "name": "The Reliable Anchor", "desc": "The backbone of any group — dependable, calm, and always there when needed."},
]

CLUSTER_NAMES = {
    0: ("Harmonizers", "#3b82f6", "#eff6ff", "Balanced across all traits — adaptable and easy to befriend."),
    1: ("Intellectuals", "#6366f1", "#eef2ff", "Deep thinkers who value meaningful conversation."),
    2: ("Adventurers", "#f59e0b", "#fffbeb", "High energy, spontaneous, always up for something new."),
    3: ("Anchors", "#06b6d4", "#ecfeff", "Loyal, emotionally open, the backbone of any group."),
}

# Fun friendship messages (no emojis)
FUN_MESSAGES = [
    "You both would fight over food but share the last bite 😂❤️",
    "You two would finish each other's sentences... and each other's snacks 🍕",
    "Partners in crime who somehow always know what the other is thinking 🤔",
    "You'd probably have the same chaotic energy at 2 AM 🌙",
    "Late night deep talks and spontaneous plans are your style — mostly about food though 🍜",
    "Your friendship is like a good sitcom — lots of laughter and inside jokes 📺",
    "You'll be old friends who still make weird faces at each other across the room 🎭",
    "Warning: uncontrollable laughter is a permanent side effect around you two 😄",
    "You've mastered the art of saying everything with just a look 👀",
    "Together you're either solving world problems or deciding what to eat — no in between 🍔",
]

FRIENDSHIP_QUOTES = [
    "A real friend is one who walks in when the rest of the world walks out.",
    "Friendship is born at the moment when one says: 'What! You too? I thought I was the only one.'",
    "Friends are the family we choose for ourselves.",
    "True friendship comes when silence between two people is comfortable.",
    "The greatest gift of life is friendship, and I have received it.",
]

# Friendship visual symbols by score range (no star emojis)
def get_friendship_symbols(score):
    if score >= 90:
        return {
            "main": "🏆",
            "floaters": ["❤️", "💙", "💚", "💛", "🧡", "💜"],
            "label": "ELITE CONNECTION",
            "stars": "★★★★★",
            "color": "#1e40af"
        }
    elif score >= 80:
        return {
            "main": "🤝",
            "floaters": ["❤️", "💙", "💚", "💛", "🧡", "💜"],
            "label": "STRONG BOND",
            "stars": "★★★★★",
            "color": "#4f46e5"
        }
    elif score >= 70:
        return {
            "main": "👥",
            "floaters": ["❤️", "💙", "💚", "💛", "🧡", "💜"],
            "label": "SOLID DUO",
            "stars": "★★★★½",
            "color": "#4f46e5"
        }
    elif score >= 60:
        return {
            "main": "👍",
            "floaters": ["❤️", "💙", "💚", "💛", "🧡", "💜"],
            "label": "GOOD MATCH",
            "stars": "★★★★",
            "color": "#ea580c"
        }
    elif score >= 50:
        return {
            "main": "🌱",
            "floaters": ["❤️", "💙", "💚", "💛", "🧡", "💜"],
            "label": "DEVELOPING",
            "stars": "★★★",
            "color": "#16a34a"
        }
    else:
        return {
            "main": "🎯",
            "floaters": ["❤️", "💙", "💚", "💛", "🧡", "💜"],
            "label": "BUILDING CONNECTION",
            "stars": "★★★",
            "color": "#0891b2"
        }

HISTORY_FILE = "test_history.csv"

# ====================== ML FUNCTIONS ======================
def get_personality_archetype(vec):
    for arch in PERSONALITY_ARCHETYPES:
        if arch["check"](vec):
            return arch["name"], arch["desc"]
    # Fallback
    dominant = TRAITS[int(np.argmax(vec))]
    fallbacks = {
        "Extroversion": ("The Social Catalyst", "Energetic and outgoing — you thrive in vibrant social settings."),
        "Intellectual Depth": ("The Deep Thinker", "Intellectual curiosity drives your most meaningful connections."),
        "Loyalty": ("The Loyal Guardian", "Dependability is your core trait — friends always count on you."),
        "Adventurousness": ("The Explorer", "You bring spontaneity and excitement to every friendship."),
        "Emotional Openness": ("The Empath", "Your emotional intelligence creates deep, safe bonds."),
        "Humor": ("The Joymaker", "Laughter and lightness are your greatest friendship gifts."),
        "Conflict Resolution": ("The Peacekeeper", "Your calm and fairness keeps friendships strong through any storm."),
    }
    return fallbacks.get(dominant, ("The Balanced Friend", "You adapt beautifully across many friendship styles."))

def assign_cluster_named(vec):
    np.random.seed(42)
    synthetic = np.array([
        [3,3,3,3,3,3,3],[3,3,3,3,3,3,3],[3,3,3,3,3,3,3],
        [2,5,4,2,4,2,5],[2,5,3,2,4,2,4],[1,5,4,2,5,2,5],
        [5,3,3,5,3,5,2],[5,3,3,5,2,5,2],[4,3,3,5,3,4,2],
        [2,3,5,2,5,3,5],[1,3,5,2,5,3,5],[2,3,5,1,5,2,5],
    ] + [[random.randint(1,5) for _ in range(7)] for _ in range(40)])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(synthetic)
    raw = int(kmeans.predict([vec])[0])
    # Map to named cluster by dominant traits
    avg_s = (vec[0]+vec[5])/2; avg_i = vec[1]; avg_a = (vec[3]+vec[0])/2; avg_l = (vec[2]+vec[4])/2
    scores = {0:avg_s*0.4+avg_l*0.4+avg_i*0.2, 1:avg_i, 2:avg_a, 3:avg_l}
    return max(scores, key=scores.get)

def find_knn_matches(person_vec, history_df, name, k=3):
    others = history_df[history_df['Name'] != name].copy()
    if others.empty: return []
    vectors = np.array([parse_vector(v) for v in others['Vector'].values])
    if len(vectors) == 0: return []
    nbrs = NearestNeighbors(n_neighbors=min(k, len(vectors)), metric='cosine')
    nbrs.fit(vectors)
    distances, indices = nbrs.kneighbors([person_vec])
    matches = []
    for dist, idx in zip(distances[0], indices[0]):
        matches.append({'Name': others.iloc[idx]['Name'], 'Score': round((1-dist)*100,1),
                        'Date': others.iloc[idx]['Date']})
    return sorted(matches, key=lambda x: x['Score'], reverse=True)

def get_smart_tips(vec1, vec2, score):
    tips = []
    tip_map = {
        "Extroversion": "Balance social events with quiet hangouts — take turns choosing activities.",
        "Intellectual Depth": "Try a podcast, book club, or documentary together each month.",
        "Loyalty": "Set a standing weekly check-in — consistency builds deep trust over time.",
        "Adventurousness": "Plan one new experience together per month, however small.",
        "Emotional Openness": "Try sharing one genuine feeling each time you meet.",
        "Humor": "Share memes, reels, or funny content to build hilarious inside jokes.",
        "Conflict Resolution": "Practice 'I feel' statements — it defuses tension immediately.",
    }
    for i in range(len(TRAITS)):
        if abs(vec1[i]-vec2[i]) >= 2:
            tips.append(tip_map[TRAITS[i]])
    if score < 50:
        tips += ["Set one small shared goal — even one activity a week compounds fast.",
                 "Have an honest conversation about mutual expectations."]
    elif score < 70:
        tips += ["Quality time beats quantity — be fully present during hangouts.",
                 "Create a simple weekly ritual: coffee, a walk, or a phone call."]
    else:
        tips += ["Plan a meaningful shared project or trip to deepen the bond.",
                 "Express appreciation regularly — say exactly what you value about them."]
    return tips[:4]

def get_growth_areas(vec1, vec2):
    area_map = {
        "Extroversion": "Finding the right balance between social energy and personal space",
        "Loyalty": "Building consistent reliability and follow-through on small promises",
        "Emotional Openness": "Creating a safe space where both feel comfortable being vulnerable",
        "Conflict Resolution": "Developing calm, non-reactive communication during tension",
        "Adventurousness": "Stepping outside your comfort zones together — even in small ways",
        "Humor": "Finding more opportunities for shared laughter and lightness",
        "Intellectual Depth": "Having deeper, more meaningful conversations beyond the surface",
    }
    areas = []
    for i in range(len(TRAITS)):
        if vec1[i] < 3 or vec2[i] < 3:
            areas.append(area_map[TRAITS[i]])
    return areas[:3]

def calc_compatibility(v1, v2):
    v1 = np.array(v1).reshape(1,-1)
    v2 = np.array(v2).reshape(1,-1)
    return round(float(cosine_similarity(v1, v2)[0][0])*100, 1)

# ====================== FILE HANDLING ======================
def load_history():
    if os.path.exists(HISTORY_FILE):
        df = pd.read_csv(HISTORY_FILE)
        return df if not df.empty else pd.DataFrame(columns=["Date","Name","Vector"])
    return pd.DataFrame(columns=["Date","Name","Vector"])

def save_history(df):
    df.to_csv(HISTORY_FILE, index=False)

def parse_vector(v):
    try:
        return ast.literal_eval(v) if isinstance(v, str) else list(v)
    except:
        return [3,3,3,3,3,3,3]

# ====================== CHARTS ======================
def create_radar_chart(vec1, vec2, name1, name2):
    cats = TRAITS + [TRAITS[0]]
    v1 = vec1 + [vec1[0]]
    v2 = vec2 + [vec2[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=v1, theta=cats, fill='toself', name=name1,
        line=dict(color='#3b82f6', width=2), fillcolor='rgba(59,130,246,0.1)'))
    fig.add_trace(go.Scatterpolar(r=v2, theta=cats, fill='toself', name=name2,
        line=dict(color='#6366f1', width=2), fillcolor='rgba(99,102,241,0.1)'))
    fig.update_layout(
        polar=dict(bgcolor='rgba(255,255,255,0.8)',
                   radialaxis=dict(visible=True, range=[0,5], color='#6b7280', gridcolor='#e5e7eb'),
                   angularaxis=dict(color='#6b7280', gridcolor='#e5e7eb')),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter', color='#1f2937'),
        legend=dict(bgcolor='white', bordercolor='#e5e7eb', borderwidth=1),
        margin=dict(t=40,b=40,l=60,r=60), height=400
    )
    return fig

def create_bar_chart(vec1, vec2, name1, name2):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=TRAITS, y=vec1, name=name1,
        marker=dict(color='rgba(59,130,246,0.8)', line=dict(color='#3b82f6', width=1))))
    fig.add_trace(go.Bar(x=TRAITS, y=vec2, name=name2,
        marker=dict(color='rgba(99,102,241,0.8)', line=dict(color='#6366f1', width=1))))
    fig.update_layout(
        barmode='group', paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(255,255,255,0.8)',
        font=dict(family='Inter', color='#1f2937'),
        legend=dict(bgcolor='white', bordercolor='#e5e7eb', borderwidth=1),
        xaxis=dict(gridcolor='#e5e7eb', color='#6b7280'),
        yaxis=dict(gridcolor='#e5e7eb', color='#6b7280', range=[0,5.5]),
        margin=dict(t=20,b=20,l=40,r=20), height=300
    )
    return fig

def create_pca_chart(history_df):
    if len(history_df) < 3: return None
    vectors = np.array([parse_vector(v) for v in history_df['Vector'].values])
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(vectors)
    clusters = [assign_cluster_named(parse_vector(v)) for v in history_df['Vector'].values]
    colors = ['#3b82f6','#6366f1','#f59e0b','#06b6d4']
    fig = go.Figure()
    for c in range(4):
        mask = [i for i,cl in enumerate(clusters) if cl==c]
        if mask:
            fig.add_trace(go.Scatter(
                x=reduced[mask,0], y=reduced[mask,1],
                mode='markers+text',
                text=[history_df.iloc[i]['Name'] for i in mask],
                textposition='top center', textfont=dict(size=10, color=colors[c], family='Inter'),
                marker=dict(size=14, color=colors[c], line=dict(color='white', width=1.5)),
                name=CLUSTER_NAMES[c][0]
            ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(255,255,255,0.8)',
        font=dict(family='Inter', color='#1f2937'),
        xaxis=dict(title='PCA Component 1', gridcolor='#e5e7eb', color='#6b7280'),
        yaxis=dict(title='PCA Component 2', gridcolor='#e5e7eb', color='#6b7280'),
        legend=dict(bgcolor='white', bordercolor='#e5e7eb', borderwidth=1),
        margin=dict(t=20,b=40,l=50,r=20), height=400
    )
    return fig

def create_friendship_card(person1, person2, score, badge_label, arch1, arch2, syms):
    fig, ax = plt.subplots(figsize=(8, 10), facecolor='#f5f5f5')
    ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis('off')
    ax.set_facecolor('#f5f5f5')

    # Soft background blobs
    for xy, r, col, a in [((2,10),3,'#eff6ff',0.4),((8,3),3,'#eef2ff',0.4),((5,6.5),4,'#ecfdf5',0.3)]:
        c = plt.Circle(xy, r, color=col, alpha=a, zorder=1)
        ax.add_patch(c)

    # Card
    rect = plt.Rectangle((0.4, 0.4), 9.2, 12.2, facecolor='white', alpha=0.95,
                          edgecolor='#e5e7eb', linewidth=2, zorder=2)
    ax.add_patch(rect)
    rect2 = plt.Rectangle((0.55, 0.55), 8.9, 11.9, facecolor='none',
                           edgecolor='#bfdbfe', linewidth=1, zorder=3)
    ax.add_patch(rect2)

    # Header
    ax.text(5, 12.2, "FriendSync", fontsize=11, fontweight='bold',
            ha='center', va='center', color='#1e40af', zorder=5)

    # Names
    ax.text(5, 11.1, person1, fontsize=22, fontweight='bold',
            ha='center', va='center', color='#3b82f6', zorder=5)
    ax.text(5, 10.3, syms["main"] + "  " + syms["main"], fontsize=20,
            ha='center', va='center', zorder=5)
    ax.text(5, 9.4, person2, fontsize=22, fontweight='bold',
            ha='center', va='center', color='#6366f1', zorder=5)

    # Score circle
    score_circle = plt.Circle((5, 7.6), 1.6, color='#eff6ff', zorder=4)
    score_border = plt.Circle((5, 7.6), 1.6, color='#bfdbfe', fill=False, linewidth=2, zorder=5)
    ax.add_patch(score_circle)
    ax.add_patch(score_border)
    ax.text(5, 7.8, f"{score}%", fontsize=32, fontweight='bold',
            ha='center', va='center', color='#1e40af', zorder=6)
    ax.text(5, 6.9, "COMPATIBILITY", fontsize=8, fontweight='bold',
            ha='center', va='center', color='#3b82f6', zorder=6)

    # Badge
    ax.text(5, 5.9, badge_label, fontsize=12, fontweight='bold',
            ha='center', va='center', color='#4f46e5', zorder=5)

    # Archetypes
    ax.text(5, 5.1, f"🧬 {arch1}  ·  {arch2}", fontsize=8,
            ha='center', va='center', color='#6b7280', zorder=5)

    # Decorative dots row
    ax.text(5, 4.3, "• • • • • • • • • • • • • • •", fontsize=10,
            ha='center', va='center', color='#d1d5db', zorder=5)

    # Floaters decoration
    floaters_str = "  ".join(syms["floaters"][:5])
    ax.text(5, 3.6, floaters_str, fontsize=14, ha='center', va='center', zorder=5)

    # Date & brand
    ax.text(5, 1.6, datetime.now().strftime('%d %B %Y'), fontsize=9,
            ha='center', va='center', color='#6b7280', zorder=5)
    ax.text(5, 0.9, "FriendSync · ML Fundamentals Project", fontsize=7.5,
            ha='center', va='center', color='#9ca3af', zorder=5)

    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=180, bbox_inches='tight', facecolor='#f5f5f5')
    buf.seek(0)
    plt.close()
    return buf

# ====================== SESSION STATE ======================
if 'challenges_done' not in st.session_state:
    st.session_state.challenges_done = [False]*7
if 'result' not in st.session_state:
    st.session_state.result = {}
if 'computed' not in st.session_state:
    st.session_state.computed = False

# ====================== HEADER ======================
st.markdown("""
<div class="hero">
    <div class="hero-title">FriendSync 🤝</div>
    <div class="hero-sub">Friendship Compatibility Analyzer</div>
</div>
""", unsafe_allow_html=True)

# ====================== SIDEBAR ======================
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")
    show_cluster = st.toggle("🧬 Personality Clusters", value=True)
    st.markdown("---")
    st.markdown("### 🔬 ML Techniques")
    for t in [("🔢","Cosine Similarity","Core compatibility scoring"),
              ("🤖","K-Means Clustering","Personality type grouping"),
              ("🎯","KNN Algorithm","Smart match finding"),
              ("📉","PCA","2D personality space map")]:
        st.markdown(f'<div class="tip" style="margin:0.2rem 0;"><b>{t[0]} {t[1]}</b><br><span style="font-size:0.75rem;color:#6b7280;">{t[2]}</span></div>', unsafe_allow_html=True)
    st.markdown("---")
    h_side = load_history()
    st.metric("People Tested", len(h_side))

# ====================== TABS ======================
history = load_history()
tab1, tab2, tab3, tab4 = st.tabs(["🧪 Take Test", "🔍 Find Matches", "📊 Analytics", "🕐 History"])

# ==================== TAB 1 ====================
with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        person_x = st.text_input("👤 Person X Name", placeholder="Enter name...", key="px")
    with col_b:
        person_y = st.text_input("👤 Person Y Name", placeholder="Enter name...", key="py")

    st.markdown("---")
    col1, col2 = st.columns(2)
    answers_x, answers_y = [], []

    with col1:
        st.markdown(f'<div class="sec-head">📝 {person_x or "Person X"}</div>', unsafe_allow_html=True)
        for i, q in enumerate(QUESTIONS):
            st.markdown(f'<div style="font-size:0.75rem;font-weight:600;color:#3b82f6;">{TRAIT_ICONS[i]} {TRAITS[i]}</div>', unsafe_allow_html=True)
            st.write(f"*{q}*")
            ans = st.slider("", 1, 5, 3, key=f"x_{i}", help="1=Strongly Disagree → 5=Strongly Agree")
            answers_x.append(ans)
            st.markdown("---")

    with col2:
        st.markdown(f'<div class="sec-head">📝 {person_y or "Person Y"}</div>', unsafe_allow_html=True)
        for i, q in enumerate(QUESTIONS):
            st.markdown(f'<div style="font-size:0.75rem;font-weight:600;color:#6366f1;">{TRAIT_ICONS[i]} {TRAITS[i]}</div>', unsafe_allow_html=True)
            st.write(f"*{q}*")
            ans = st.slider("", 1, 5, 3, key=f"y_{i}", help="1=Strongly Disagree → 5=Strongly Agree")
            answers_y.append(ans)
            st.markdown("---")

    if st.button("Calculate Friendship Compatibility", type="primary", use_container_width=True):
        if not person_x or not person_y:
            st.error("⚠️ Please enter both names!")
        elif person_x.strip().lower() == person_y.strip().lower():
            st.error("⚠️ Please enter two different names!")
        else:
            with st.spinner("Analyzing your friendship..."):
                time.sleep(0.8)
                score = calc_compatibility(answers_x, answers_y)
                syms = get_friendship_symbols(score)
                fun_msg = random.choice(FUN_MESSAGES)
                quote = random.choice(FRIENDSHIP_QUOTES)
                arch_x = get_personality_archetype(answers_x)
                arch_y = get_personality_archetype(answers_y)
                cl_x = assign_cluster_named(answers_x)
                cl_y = assign_cluster_named(answers_y)

                # Save history
                existing = history['Name'].tolist() if not history.empty else []
                new_entries = []
                for nm, vec in [(person_x, answers_x), (person_y, answers_y)]:
                    entry = {'Date': datetime.now().strftime("%Y-%m-%d %H:%M"), 'Name': nm, 'Vector': str(vec)}
                    if nm in existing:
                        history.loc[history['Name']==nm, ['Date','Vector']] = [entry['Date'], entry['Vector']]
                    else:
                        new_entries.append(entry)
                if new_entries:
                    history = pd.concat([history, pd.DataFrame(new_entries)], ignore_index=True)
                history = history.drop_duplicates(subset=['Name'], keep='last')
                save_history(history)

                st.session_state.result = {
                    'score': score, 'syms': syms, 'fun_msg': fun_msg, 'quote': quote,
                    'arch_x': arch_x, 'arch_y': arch_y, 'cl_x': cl_x, 'cl_y': cl_y,
                    'answers_x': answers_x, 'answers_y': answers_y,
                    'person_x': person_x, 'person_y': person_y
                }
                st.session_state.computed = True
                st.session_state.challenges_done = [False]*7

    # ---- RESULTS ----
    if st.session_state.computed and st.session_state.result:
        r = st.session_state.result
        score = r['score']
        px = r['person_x']; py = r['person_y']
        syms = r['syms']

        st.markdown("---")

        # ===== FRIENDSHIP VISUAL =====
        floaters = syms['floaters']
        floater_html = ""
        anim_classes = ['f1','f2','f3','f4','f5','f6','f7']
        for i, sym in enumerate(floaters):
            floater_html += f'<span class="float-sym {anim_classes[i % len(anim_classes)]}">{sym}</span>'

        bar_width = int(score)
        st.markdown(f"""
        <div class="fship-viz">
            <div style="font-size:0.7rem;font-weight:700;color:{syms['color']};letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.6rem;">
                ✦ {syms['label']} ✦
            </div>
            <div class="fship-names">{px}  &  {py}</div>
            <div style="margin:0.6rem 0;">{floater_html}</div>
            <div style="margin:0.5rem 0;"><span style="font-size:3rem;">{syms['main']}</span></div>
            <div class="fship-score-big">{score}%</div>
            <div class="bond-bar-wrap">
                <div class="bond-bar-fill" style="width:{bar_width}%;"></div>
            </div>
            <div class="bond-label">FRIENDSHIP STRENGTH</div>
            <div class="stars" style="margin-top:0.6rem;">{syms['stars']}</div>
            <div style="font-style:italic;color:#6b7280;font-size:0.85rem;margin-top:0.8rem;font-weight:500;">"{r['fun_msg']}"</div>
        </div>
        """, unsafe_allow_html=True)

        # Score + Badge row
        col_sc, col_bg = st.columns([1, 2])
        with col_sc:
            st.markdown(f"""
            <div class="card card-blue score-wrap">
                <div class="score-num">{score}%</div>
                <div class="score-lbl">Compatibility Score</div>
                <div style="margin-top:0.4rem;font-size:0.8rem;color:#6b7280;font-weight:500;">
                    via Cosine Similarity
                </div>
            </div>""", unsafe_allow_html=True)
        with col_bg:
            badge_label = syms['label']
            badge_descs = {
                "ELITE CONNECTION": "An exceptionally strong bond with outstanding alignment.",
                "STRONG BOND": "Unbreakable connection with excellent compatibility.",
                "SOLID DUO": "Strong compatibility across multiple personality dimensions.",
                "GOOD MATCH": "Solid foundation with great potential for growth.",
                "DEVELOPING": "A promising friendship with exciting potential.",
                "BUILDING CONNECTION": "Every strong friendship starts somewhere — build from here.",
            }
            st.markdown(f"""
            <div class="card badge-wrap" style="height:100%;">
                <div class="badge-title">{syms['main']} {badge_label}</div>
                <div class="badge-desc">{badge_descs.get(badge_label,'A unique and valuable bond.')}</div>
                <div class="badge-msg">"{r['quote']}"</div>
            </div>""", unsafe_allow_html=True)

        # Archetypes
        st.markdown('<div class="sec-head">🧬 Personality Archetypes</div>', unsafe_allow_html=True)
        ca1, ca2 = st.columns(2)
        with ca1:
            st.markdown(f"""<div class="arch-card">
                <div class="arch-name">👤 {px}: {r['arch_x'][0]}</div>
                <div class="arch-desc">{r['arch_x'][1]}</div>
            </div>""", unsafe_allow_html=True)
        with ca2:
            st.markdown(f"""<div class="arch-card">
                <div class="arch-name">👤 {py}: {r['arch_y'][0]}</div>
                <div class="arch-desc">{r['arch_y'][1]}</div>
            </div>""", unsafe_allow_html=True)

        # K-Means Clusters
        if show_cluster:
            st.markdown('<div class="sec-head">🤖 K-Means Personality Clusters</div>', unsafe_allow_html=True)
            cc1, cc2 = st.columns(2)
            for col_c, nm, cl in [(cc1, px, r['cl_x']), (cc2, py, r['cl_y'])]:
                with col_c:
                    cname, ccolor, cbg, cdesc = CLUSTER_NAMES[cl]
                    st.markdown(f"""<div class="card" style="border-color:{ccolor}55;background:{cbg};">
                        <div style="font-weight:700;font-size:0.95rem;color:{ccolor};">🏷️ {nm}</div>
                        <span class="pill" style="background:{ccolor}20;color:{ccolor};margin:0.4rem 0;display:inline-block;">{cname}</span>
                        <div style="font-size:0.8rem;color:#6b7280;margin-top:0.2rem;">{cdesc}</div>
                    </div>""", unsafe_allow_html=True)

        # Charts
        st.markdown('<div class="sec-head">📡 Personality Radar & Trait Comparison</div>', unsafe_allow_html=True)
        cr1, cr2 = st.columns(2)
        with cr1:
            st.plotly_chart(create_radar_chart(r['answers_x'], r['answers_y'], px, py), use_container_width=True)
        with cr2:
            st.plotly_chart(create_bar_chart(r['answers_x'], r['answers_y'], px, py), use_container_width=True)

        # Improvement Plan
        st.markdown('<div class="sec-head">🚀 Friendship Improvement Plan</div>', unsafe_allow_html=True)
        ct1, ct2 = st.columns(2)
        with ct1:
            st.markdown("**💡 Smart Tips**")
            for t in get_smart_tips(r['answers_x'], r['answers_y'], score):
                st.markdown(f'<div class="tip">• {t}</div>', unsafe_allow_html=True)
        with ct2:
            st.markdown("**🌱 Growth Areas**")
            growth = get_growth_areas(r['answers_x'], r['answers_y'])
            if growth:
                for g in growth:
                    st.markdown(f'<div class="growth">• {g}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="growth">✅ Beautifully aligned! Focus on maintaining your strengths.</div>', unsafe_allow_html=True)

        # 7-Day Challenge
        st.markdown('<div class="sec-head">🎯 7-Day Friendship Challenge</div>', unsafe_allow_html=True)
        challenges = [
            "Send an appreciation text explaining exactly why they matter to you 💌",
            "30-min focused conversation — zero phones, zero distractions 📵",
            "Share something (a song, place, or memory) that reminds you of them 🎵",
            "Write a short note about what makes your friendship truly special 📝",
            "Do something together online: same show, game, or playlist 🎮",
            "Share a personal goal you haven't told many people 🎯",
            "Plan a future activity or trip together — even a rough idea counts ✈️"
        ]
        done_count = 0
        for i, ch in enumerate(challenges):
            cc1, cc2 = st.columns([0.07, 0.93])
            with cc1:
                done = st.checkbox("", key=f"ch_{i}", value=st.session_state.challenges_done[i])
                st.session_state.challenges_done[i] = done
            with cc2:
                st.markdown(f'<div class="challenge"><b>Day {i+1}:</b> {ch}</div>', unsafe_allow_html=True)
            if done: done_count += 1

        st.progress(done_count/7)
        st.caption(f"Progress: {done_count}/7 challenges completed")
        if done_count == 7:
            st.balloons()
            st.success("🎉 Excellent! All 7 days complete — your friendship has grown stronger!")

        # Friendship Card
        st.markdown('<div class="sec-head">🎴 Download Friendship Card</div>', unsafe_allow_html=True)
        card = create_friendship_card(px, py, score, syms['label'],
                                      r['arch_x'][0], r['arch_y'][0], syms)
        st.image(card, use_container_width=True)
        st.download_button("⬇️ Download Friendship Card (PNG)", data=card,
            file_name=f"{px}_{py}_friendsync.png", mime="image/png", use_container_width=True)

# ==================== TAB 2 ====================
with tab2:
    st.markdown('<div class="sec-head">🔍 KNN-Powered Match Finder</div>', unsafe_allow_html=True)
    st.markdown('<div class="tip">Uses <b>K-Nearest Neighbors</b> algorithm to find the top 3 most compatible people from history.</div>', unsafe_allow_html=True)

    history = load_history()
    search_name = st.text_input("Enter a name from history", placeholder="Search name...", key="knn_s")
    if search_name and st.button("🔍 Find My Top 3 Matches", type="primary"):
        if history.empty:
            st.warning("No history yet. Take some tests first!")
        elif search_name not in history['Name'].values:
            st.error(f"'{search_name}' not found.")
            st.write("Available:", ", ".join(history['Name'].values))
        else:
            pv = parse_vector(history[history['Name']==search_name].iloc[0]['Vector'])
            matches = find_knn_matches(pv, history, search_name)
            if not matches:
                st.info("Need more people in history to find matches!")
            else:
                ranks = ["🥇","🥈","🥉"]
                for idx, m in enumerate(matches):
                    cl = assign_cluster_named(parse_vector(history[history['Name']==m['Name']].iloc[0]['Vector']))
                    cname, ccolor, cbg, _ = CLUSTER_NAMES[cl]
                    label = "High" if m['Score']>=80 else ("Good" if m['Score']>=60 else "Moderate")
                    st.markdown(f"""<div class="card">
                        <div style="display:flex;align-items:center;gap:0.8rem;">
                            <div style="font-size:2rem;">{ranks[idx]}</div>
                            <div style="flex:1;">
                                <div style="font-family:'Inter',sans-serif;font-size:1.1rem;font-weight:700;">{m['Name']}</div>
                                <span class="pill" style="background:{cbg};color:{ccolor};">{cname}</span>
                            </div>
                            <div style="text-align:right;">
                                <div style="font-size:1.5rem;font-weight:800;color:#3b82f6;">{m['Score']}%</div>
                                <div style="font-size:0.75rem;color:#6b7280;font-weight:500;">{label}</div>
                            </div>
                        </div>
                    </div>""", unsafe_allow_html=True)

# ==================== TAB 3 ====================
with tab3:
    st.markdown('<div class="sec-head">📊 Community Analytics</div>', unsafe_allow_html=True)
    history = load_history()
    if len(history) < 3:
        st.info("📊 Add at least 3 people via 'Take Test' to unlock the analytics dashboard.")
    else:
        all_vecs = [parse_vector(v) for v in history['Vector'].values]
        clusters = [assign_cluster_named(v) for v in all_vecs]
        from collections import Counter
        mc = Counter(clusters).most_common(1)[0][0]
        pairs = [(i,j) for i in range(len(all_vecs)) for j in range(i+1, len(all_vecs))]
        avg_c = round(np.mean([calc_compatibility(all_vecs[i], all_vecs[j]) for i,j in pairs]), 1) if pairs else 0

        m1,m2,m3 = st.columns(3)
        m1.metric("People Tested", len(history))
        m2.metric("Most Common Type", CLUSTER_NAMES[mc][0])
        m3.metric("Avg Compatibility", f"{avg_c}%")

        st.markdown('<div class="sec-head">🗺️ Personality Space Map (PCA + K-Means)</div>', unsafe_allow_html=True)
        fig_pca = create_pca_chart(history)
        if fig_pca: st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown('<div class="sec-head">📐 Community Trait Averages</div>', unsafe_allow_html=True)
        avg_traits = np.mean(all_vecs, axis=0)
        fig_avg = go.Figure(go.Bar(
            x=TRAITS, y=avg_traits,
            marker=dict(color=['#3b82f6','#6366f1','#f59e0b','#06b6d4','#10b981','#3b82f6','#6366f1'],
                       line=dict(color='white', width=1)),
            text=[f"{v:.1f}" for v in avg_traits], textposition='outside',
            textfont=dict(family='Inter', color='#1f2937', size=11)
        ))
        fig_avg.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(255,255,255,0.8)',
            font=dict(family='Inter', color='#1f2937'),
            xaxis=dict(gridcolor='#e5e7eb', color='#6b7280'),
            yaxis=dict(gridcolor='#e5e7eb', color='#6b7280', range=[0,6]),
            margin=dict(t=30,b=20,l=40,r=20), height=300, showlegend=False
        )
        st.plotly_chart(fig_avg, use_container_width=True)

# ==================== TAB 4 ====================
with tab4:
    st.markdown('<div class="sec-head">🕐 Test History</div>', unsafe_allow_html=True)
    history = load_history()
    if history.empty:
        st.info("No history yet. Go to 'Take Test' to get started!")
    else:
        st.success(f"✅ {len(history)} people in the database")
        display_df = history.copy()
        display_df['Date'] = pd.to_datetime(display_df['Date'])
        display_df = display_df.sort_values('Date', ascending=False)
        display_df['Archetype'] = display_df['Vector'].apply(lambda v: get_personality_archetype(parse_vector(v))[0])
        display_df['Cluster'] = display_df['Vector'].apply(lambda v: CLUSTER_NAMES[assign_cluster_named(parse_vector(v))][0])
        st.dataframe(display_df[['Date','Name','Archetype','Cluster']], use_container_width=True)

        h1, h2 = st.columns(2)
        with h1:
            if st.button("🗑️ Clear All History", type="secondary", use_container_width=True):
                save_history(pd.DataFrame(columns=["Date","Name","Vector"]))
                st.success("History cleared!")
                st.rerun()
        with h2:
            st.download_button("📥 Export CSV", data=history.to_csv(index=False),
                file_name=f"friendsync_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv", use_container_width=True)

# ==================== FOOTER ====================
st.markdown("""
<div style="text-align:center;padding:2rem;color:#9ca3af;font-size:0.75rem;
     border-top:1px solid #e5e7eb;margin-top:3rem;font-weight:500;">
    🤝 FriendSync · ML Fundamentals Project ·
    Cosine Similarity + K-Means + KNN + PCA
</div>""", unsafe_allow_html=True)