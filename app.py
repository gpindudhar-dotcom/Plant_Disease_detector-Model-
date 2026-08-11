import os
import joblib
import numpy as np
import streamlit as st

from PIL import Image

from rag_engine import SimpleRAG
from neural_network import neural_network_summary


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Plant Disease AI",
    page_icon="🌱",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #777;
        margin-bottom: 30px;
    }

    .prediction-box {
        padding: 20px;
        border-radius: 15px;
        background-color: #f1f8e9;
        border: 2px solid #8bc34a;
        margin-top: 20px;
    }

    .info-box {
        padding: 18px;
        border-radius: 12px;
        background-color: #f5f5f5;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# LOAD MODEL
# =========================================================

MODEL_PATH = "models/plant_disease_model.pkl"


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# =========================================================
# LOAD RAG
# =========================================================

@st.cache_resource
def load_rag():

    return SimpleRAG("knowledge_base")


rag = load_rag()


# =========================================================
# IMAGE PROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((32, 32))

    image_array = np.array(image)

    image_array = image_array / 255.0

    image_array = image_array.flatten()

    return image_array.reshape(1, -1)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🌱 Plant Disease AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Neural Network Image Classification + Retrieval-Augmented Generation
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("🌿 Navigation")

    page = st.radio(
        "Select Module",
        [
            "🏠 Home",
            "🔬 Disease Detection",
            "💬 Plant Disease RAG",
            "🧠 Neural Network Concepts"
        ]
    )

    st.divider()

    st.info(
        """
        This project demonstrates:

        • Perceptron
        • MLP
        • Activation functions
        • Forward propagation
        • Backpropagation
        • Loss functions
        • Adam optimizer
        • Image classification
        • RAG
        """
    )


# =========================================================
# HOME
# =========================================================

if page == "🏠 Home":

    st.header("Welcome 👋")

    st.write(
        """
        This project uses a **Multilayer Perceptron (MLP) neural network**
        to classify plant leaf images.

        After detecting the disease, the application uses a local
        **Retrieval-Augmented Generation (RAG)** knowledge base to provide
        information about symptoms and management.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Neural Network",
            "MLP"
        )

    with col2:

        st.metric(
            "RAG",
            "Enabled"
        )

    with col3:

        st.metric(
            "Interface",
            "Streamlit"
        )

    st.subheader("System Workflow")

    st.code(
        """
        Leaf Image
             ↓
        Image Preprocessing
             ↓
        MLP Neural Network
             ↓
        Disease Prediction
             ↓
        RAG Retrieval
             ↓
        Disease Information
             ↓
        User
        """
    )


# =========================================================
# DISEASE DETECTION
# =========================================================

elif page == "🔬 Disease Detection":

    st.header("🔬 Plant Disease Detection")

    st.write(
        "Upload a plant leaf image to classify it."
    )

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Uploaded Leaf",
                use_container_width=True
            )

        with col2:

            if model is None:

                st.error(
                    """
                    Model not found.

                    First train the model using:

                    python train_model.py
                    """
                )

            else:

                if st.button(
                    "🔍 Detect Disease",
                    type="primary"
                ):

                    with st.spinner(
                        "Analyzing leaf image..."
                    ):

                        features = preprocess_image(
                            image
                        )

                        prediction = model.predict(
                            features
                        )[0]

                        probabilities = None

                        if hasattr(
                            model,
                            "predict_proba"
                        ):

                            probabilities = (
                                model.predict_proba(
                                    features
                                )[0]
                            )

                        st.markdown(
                            f"""
                            <div class="prediction-box">

                            <h2>Prediction</h2>

                            <h3>🌿 {prediction}</h3>

                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        if probabilities is not None:

                            confidence = (
                                float(
                                    np.max(
                                        probabilities
                                    )
                                )
                                * 100
                            )

                            st.metric(
                                "Confidence",
                                f"{confidence:.2f}%"
                            )

                        st.session_state[
                            "prediction"
                        ] = prediction


# =========================================================
# RAG
# =========================================================

elif page == "💬 Plant Disease RAG":

    st.header("💬 Plant Disease RAG Assistant")

    st.write(
        """
        Ask questions about plant diseases. The system retrieves
        information from the local plant-disease knowledge base.
        """
    )

    if "prediction" in st.session_state:

        st.success(
            f"Latest detected disease: "
            f"**{st.session_state['prediction']}**"
        )

    query = st.text_input(
        "Ask your question",
        placeholder=
        "Example: What are the symptoms of early blight?"
    )

    if st.button(
        "🔎 Search Knowledge Base",
        type="primary"
    ):

        if query.strip():

            with st.spinner(
                "Retrieving information..."
            ):

                answer, documents = rag.answer(
                    query
                )

            st.subheader("Answer")

            st.write(answer)

            st.subheader(
                "📚 Retrieved Sources"
            )

            for document in documents:

                with st.expander(
                    document["filename"]
                ):

                    st.write(
                        "Relevance score:",
                        document["score"]
                    )

                    st.write(
                        document["text"]
                    )

        else:

            st.warning(
                "Please enter a question."
            )


# =========================================================
# NEURAL NETWORK CONCEPTS
# =========================================================

elif page == "🧠 Neural Network Concepts":

    st.header(
        "🧠 Neural Network Fundamentals"
    )

    concepts = neural_network_summary()

    for title, description in concepts.items():

        with st.expander(title):

            st.write(description)


    st.subheader(
        "Neural Network Architecture"
    )

    st.code(
        """
        INPUT LAYER
        ┌──────────────┐
        │ Leaf Pixels  │
        └──────┬───────┘
               ↓
        HIDDEN LAYER 1
        ┌──────────────┐
        │ 128 neurons  │
        │ ReLU         │
        └──────┬───────┘
               ↓
        HIDDEN LAYER 2
        ┌──────────────┐
        │ 64 neurons   │
        │ ReLU         │
        └──────┬───────┘
               ↓
        OUTPUT LAYER
        ┌──────────────┐
        │ Disease      │
        │ Classes      │
        └──────────────┘
        """
    )


    st.subheader(
        "Forward Propagation"
    )

    st.code(
        """
        Input
          ↓
        Weighted Sum
          ↓
        ReLU
          ↓
        Hidden Layer
          ↓
        Output
          ↓
        Prediction
        """
    )


    st.subheader(
        "Backward Propagation"
    )

    st.code(
        """
        Prediction
             ↓
        Calculate Loss
             ↓
        Calculate Gradient
             ↓
        Update Weights
             ↓
        Repeat
        """
    )


    st.subheader(
        "Training Components"
    )

    data = {
        "Component": [
            "Activation",
            "Loss",
            "Optimizer",
            "Hidden Layers"
        ],

        "Used": [
            "ReLU",
            "Log Loss",
            "Adam",
            "128 → 64"
        ]
    }

    st.table(data)