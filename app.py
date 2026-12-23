# ============================================================
# QUORA INSINCERE QUESTION CLASSIFIER
# STREAMLIT APPLICATION
# ============================================================

import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords


# ============================================================
# NLTK STOPWORDS
# ============================================================

nltk.download(
    "stopwords",
    quiet=True
)

stop_words = set(
    stopwords.words("english")
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Quora Insincere Question Detector",
    page_icon="💡",
    layout="centered"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Poppins:wght@400;600&display=swap'
    );

    .stApp {

        position: relative;

        overflow: hidden;

        font-family:
            'Poppins',
            sans-serif;

        color: #fff;

        background:
            linear-gradient(
                to top,
                #120458,
                #240046,
                #3c096c,
                #5a189a
            );

        min-height: 100vh;

        background-attachment: fixed;
    }


    .stApp::before {

        content: "";

        position: absolute;

        bottom: 0;

        left: 0;

        width: 100%;

        height: 45%;

        background:
            linear-gradient(
                to top,
                #ff007f,
                transparent
            );

        opacity: 0.8;

        animation:
            glowShift
            8s
            ease-in-out
            infinite
            alternate;

        z-index: 0;
    }


    .stApp::after {

        content: "";

        position: absolute;

        bottom: 0;

        width: 100%;

        height: 40%;

        background-image:

            linear-gradient(
                90deg,
                rgba(255, 0, 255, 0.2)
                1px,
                transparent 1px
            ),

            linear-gradient(
                rgba(255, 0, 255, 0.2)
                1px,
                transparent 1px
            );

        background-size:
            40px 40px;

        transform:
            perspective(300px)
            rotateX(70deg);

        animation:
            moveGrid
            12s
            linear
            infinite;

        z-index: 0;
    }


    @keyframes moveGrid {

        from {

            background-position:
                0 0,
                0 0;
        }

        to {

            background-position:
                0 40px,
                40px 0;
        }
    }


    @keyframes glowShift {

        0% {
            opacity: 0.5;
        }

        50% {
            opacity: 0.9;
        }

        100% {
            opacity: 0.5;
        }
    }


    .title {

        text-align: center;

        font-family:
            'Orbitron',
            sans-serif;

        font-size: 48px;

        letter-spacing: 2px;

        font-weight: 800;

        color: #ff66c4;

        text-shadow:
            0 0 20px #ff00ff,
            0 0 40px #ff00ff;

        z-index: 2;

        position: relative;

        margin-top: 20px;
    }


    .subtitle {

        text-align: center;

        color: #ffb3ec;

        font-size: 18px;

        margin-bottom: 35px;

        position: relative;

        z-index: 2;
    }


    textarea {

        background-color:
            rgba(0, 0, 0, 0.5)
        !important;

        color: #ffffff !important;

        border-radius:
            12px !important;

        border:
            1px solid #ff66c4
        !important;

        font-size:
            16px !important;
    }


    div.stButton > button:first-child {

        background:
            linear-gradient(
                90deg,
                #ff006e,
                #ff8fa3,
                #ffbe0b
            );

        color: white;

        font-size: 18px;

        font-weight: bold;

        border-radius: 12px;

        border: none;

        padding: 10px 26px;

        transition:
            all 0.3s ease;

        box-shadow:
            0 0 20px
            rgba(255, 0, 255, 0.4);

        z-index: 2;

        position: relative;
    }


    div.stButton > button:first-child:hover {

        background:
            linear-gradient(
                90deg,
                #ffbe0b,
                #ff8fa3,
                #ff006e
            );

        transform:
            scale(1.1);

        box-shadow:
            0 0 30px
            rgba(255, 0, 255, 0.6);
    }


    .result {

        text-align: center;

        font-size: 26px;

        font-weight: bold;

        border-radius: 15px;

        padding: 15px;

        color: white;

        margin-top: 25px;

        animation:
            pulse
            2s
            infinite;

        z-index: 2;

        position: relative;
    }


    @keyframes pulse {

        0% {

            transform:
                scale(1);

            opacity:
                0.9;
        }

        50% {

            transform:
                scale(1.05);

            opacity:
                1;
        }

        100% {

            transform:
                scale(1);

            opacity:
                0.9;
        }
    }


    .sincere {

        background:
            linear-gradient(
                90deg,
                #00ffcc,
                #00bfa5
            );

        box-shadow:
            0 0 25px #00ffcc;
    }


    .insincere {

        background:
            linear-gradient(
                90deg,
                #ff1744,
                #c51162
            );

        box-shadow:
            0 0 25px #ff0044;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL AND VECTORIZER
# ============================================================

try:

    model = joblib.load(
        "best_quora_model.pkl"
    )

    vectorizer = joblib.load(
        "tfidf_vectorizer.pkl"
    )

except FileNotFoundError:

    st.error(
        "❌ Model files not found. "
        "Please run main.py first."
    )

    st.stop()


# ============================================================
# TEXT CLEANING
# IMPORTANT:
# This MUST match main.py
# ============================================================

def clean_text(text):

    # Convert to string
    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove non-alphabet characters
    text = re.sub(
        r"[^a-z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Remove stopwords
    text = " ".join(
        word
        for word in text.split()
        if word not in stop_words
    )

    return text


# ============================================================
# TITLE
# ============================================================

st.markdown(
    """
    <h1 class='title'>
        💬 Quora Insincere Question Classifier
    </h1>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SUBTITLE
# ============================================================

st.markdown(
    """
    <p class='subtitle'>
        Detect insincere vs sincere Quora questions
        using Machine Learning ⚡
    </p>
    """,
    unsafe_allow_html=True
)


# ============================================================
# INPUT
# ============================================================

user_input = st.text_area(
    "✍ Enter your question:",
    height=120,
    placeholder=
        "Example: What is the best way to learn Python?"
)


# ============================================================
# BUTTON
# ============================================================

analyze_btn = st.button(
    "🚀 Analyze Question"
)


# ============================================================
# PREDICTION
# ============================================================

if analyze_btn:

    if not user_input.strip():

        st.warning(
            "⚠ Please enter a valid question."
        )

    else:

        # ----------------------------------------------------
        # TEXT CLEANING
        # ----------------------------------------------------

        question_clean = clean_text(
            user_input
        )


        # ----------------------------------------------------
        # CHECK EMPTY AFTER CLEANING
        # ----------------------------------------------------

        if not question_clean.strip():

            st.warning(
                "⚠ The question does not contain "
                "enough valid text."
            )

            st.stop()


        # ----------------------------------------------------
        # TF-IDF
        # ----------------------------------------------------

        vectorized_question = (
            vectorizer.transform(
                [question_clean]
            )
        )


        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            vectorized_question
        )[0]


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        if prediction == 1:

            label_text = (
                "🚨 Insincere"
            )

            color_class = (
                "insincere"
            )

        else:

            label_text = (
                "✅ Sincere"
            )

            color_class = (
                "sincere"
            )


        st.markdown(
            f"""
            <div class='result {color_class}'>
                {label_text}
            </div>
            """,
            unsafe_allow_html=True
        )


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        if hasattr(
            model,
            "predict_proba"
        ):

            probabilities = (
                model.predict_proba(
                    vectorized_question
                )[0]
            )

            confidence = (
                probabilities[prediction]
            )


            st.progress(
                float(confidence)
            )


            st.caption(
                f"Model confidence: "
                f"**{confidence:.2%}**"
            )


            # ------------------------------------------------
            # PROBABILITY DETAILS
            # ------------------------------------------------

            with st.expander(
                "View prediction probabilities"
            ):

                st.write(
                    f"✅ Sincere: "
                    f"**{probabilities[0]:.2%}**"
                )

                st.write(
                    f"🚨 Insincere: "
                    f"**{probabilities[1]:.2%}**"
                )


        # ----------------------------------------------------
        # PREPROCESSED TEXT
        # ----------------------------------------------------

        with st.expander(
            "View processed text"
        ):

            st.write(
                question_clean
            )