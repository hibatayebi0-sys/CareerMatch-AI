import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CareerMatch AI", page_icon="🎯", layout="wide")
st.markdown("""
<style>
.hero{padding:2rem;border-radius:18px;background:linear-gradient(120deg,#14213d,#405b9a);color:white}
.hero h1{color:white}.hero p{color:#e8edff}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("careermatch_dataset.csv", sep=";")

df = load_data()
st.markdown('<div class="hero"><h1>🎯 CareerMatch AI</h1><p>Découvrez des métiers proches de vos envies et construisez votre parcours professionnel.</p></div>', unsafe_allow_html=True)
st.write("Un outil d'exploration professionnelle basé sur la similarité des compétences et des missions.")

tab1, tab2, tab3 = st.tabs(["🔎 Recommandations", "🧠 Méthode", "ℹ️ À propos"])
with tab1:
    a,b = st.columns(2)
    with a:
        mbti = st.selectbox("Votre type MBTI (facultatif)", ["Je ne sais pas","INTJ","INTP","ENTJ","ENTP","INFJ","INFP","ENFJ","ENFP","ISTJ","ISFJ","ESTJ","ESFJ","ISTP","ISFP","ESTP","ESFP"])
        metier = st.selectbox("Quel métier vous attire ?", sorted(df.metier.tolist()))
        domaines = st.multiselect("Domaines qui vous intéressent (facultatif)", sorted(df.domaine.unique()))
        competences = st.text_input("Vos compétences (facultatif)", placeholder="Ex. créativité, SQL, communication")
        n = st.slider("Nombre de résultats", 3, 5, 5)
        lancer = st.button("✨ Analyser mon profil", type="primary", use_container_width=True)
    with b:
        st.subheader("Votre parcours commence ici")
        st.metric("Métiers dans le dataset", len(df))
        st.info("Le système compare les descriptions des métiers. Le MBTI est facultatif et ne sert pas à juger vos capacités ou vos chances de réussite.")
        st.caption("Prototype pédagogique : les données seront enrichies et vérifiées avec des sources professionnelles.")
    if lancer:
        corpus = (df.competences.fillna("")+" "+df.taches.fillna("")+" "+df.domaine.fillna("")+" "+df.environnement.fillna("")).tolist()
        vec = TfidfVectorizer()
        X = vec.fit_transform(corpus)
        idx = df.index[df.metier == metier][0]
        sims = cosine_similarity(X[idx], X).ravel()
        user_vec = vec.transform([competences]) if competences.strip() else None
        ranked = []
        for i,row in df.iterrows():
            if i == idx: continue
            score = float(sims[i])
            if domaines and row.domaine in domaines: score += .08
            if user_vec is not None: score += .12*float(cosine_similarity(user_vec, X[i]).ravel()[0])
            ranked.append((i,score,float(sims[i])))
        ranked.sort(key=lambda x:x[1], reverse=True)
        st.divider()
        st.subheader(f"Résultats pour : {metier}")
        st.caption(f"MBTI indiqué : {mbti}. Il n'est pas utilisé comme prédicteur de réussite.")
        for rank,(i,score,similarity) in enumerate(ranked[:n],1):
            row=df.iloc[i]
            with st.container(border=True):
                c1,c2=st.columns([4,1])
                with c1:
                    st.markdown(f"### {rank}. {row.metier}")
                    st.write("**Domaine :** "+row.domaine)
                    st.write("**Compétences :** "+row.competences)
                    st.write("**Missions :** "+row.taches)
                    st.write("**Environnement :** "+row.environnement)
                with c2: st.metric("Similarité",f"{round(similarity*100)}%")
                st.progress(max(0,min(1,similarity)))
                st.caption("Score de ressemblance textuelle, pas probabilité de réussite professionnelle.")
        st.subheader("Prochaine étape")
        st.write("Comparez les compétences du métier choisi avec celles des métiers proposés, puis choisissez une compétence à développer.")
with tab2:
    st.subheader("Comment fonctionne l'algorithme ?")
    st.markdown("""
    1. Charger les descriptions des métiers.
    2. Regrouper compétences, tâches, domaine et environnement.
    3. Transformer les textes en vecteurs avec **TF-IDF**.
    4. Calculer la **similarité cosinus** entre le métier choisi et les autres.
    5. Classer les métiers selon leur proximité textuelle.
    """)
    st.info("Technologies : Python, Pandas, Scikit-learn et Streamlit.")
with tab3:
    st.subheader("À propos de CareerMatch AI")
    st.write("CareerMatch AI est un prototype éducatif qui aide à explorer des métiers proches d'un métier souhaité.")
    st.warning("Le dataset inclus est un jeu de données pédagogique. Avant un usage réel, il faut l'enrichir et vérifier les informations avec des référentiels comme ESCO ou O*NET. Les recommandations sont indicatives et ne remplacent pas un accompagnement professionnel.")
