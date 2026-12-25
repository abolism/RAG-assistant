"""Run the question-answering demo or a small labeled retrieval check."""
import argparse
import json
from pathlib import Path

from evaluate import Evaluation
from generator import Generator
from retriever import HybridRetriever, Retriever, chunk_text


NOTES = {
    "gradient": (
        "Gradient Descent is an optimization algorithm used to minimize loss functions. It "
        "updates parameters θ by moving in the opposite direction of the gradient: θ = θ - η "
        "* ∇L(θ), where η is the learning rate."
    ),
    "cnn": (
        "Convolutional Neural Networks (CNNs) are specialized for image processing. They use "
        "convolutional layers with filters/kernels to capture spatial features, followed by "
        "pooling layers for dimensionality reduction."
    ),
    "rnn": (
        "Recurrent Neural Networks (RNNs) are designed for sequential data. The hidden state "
        "h_t is updated as h_t = f(Wxh * x_t + Whh * h_{t-1}). However, RNNs suffer from "
        "vanishing gradients, which LSTMs and GRUs solve."
    ),
    "dropout": (
        "Dropout is a regularization technique where units are randomly set to zero during "
        "training. This prevents overfitting by ensuring the network does not rely on "
        "specific neurons."
    ),
    "batch_norm": (
        "Batch Normalization normalizes activations across the batch, improving training "
        "stability. It computes: y = (x - μ) / √(σ² + ε) * γ + β, where μ and σ² are batch "
        "mean and variance."
    ),
    "attention": (
        "Transformers use self-attention mechanisms. The scaled dot-product attention is: "
        "Attention(Q,K,V) = softmax(QK^T / √d_k) V. Multi-head attention allows the model to "
        "attend to different representations simultaneously."
    ),
    "loss": (
        "Cross-entropy loss is widely used for classification tasks. For true label y and "
        "prediction p, the loss is: L = -Σ y_i log(p_i)."
    ),
    "overfitting": (
        "Overfitting occurs when the model performs well on training data but poorly on test "
        "data. Common solutions include regularization, dropout, early stopping, and more "
        "data."
    ),
    "autoencoder": (
        "Autoencoders are neural networks trained to reconstruct input data. They consist of "
        "an encoder that compresses input into a latent space, and a decoder that "
        "reconstructs the input from the latent representation."
    ),
    "multimodal": (
        "A growing direction in generative modeling is multimodality, where models learn "
        "joint distributions over different data types, such as text, images, and audio. By "
        "aligning modalities in a shared latent space, these models can perform tasks like "
        "text-to-image synthesis, audio-driven animation, and cross-modal retrieval. Recent "
        "advances, including CLIP-guided diffusion and large-scale multimodal transformers, "
        "have shown remarkable capability in generating coherent and semantically aligned "
        "outputs across diverse data forms."
    ),
    "gan": (
        "GANs (Generative Adversarial Networks) consist of a generator G and a discriminator "
        "D. The generator tries to fool the discriminator, while the discriminator "
        "distinguishes real from fake samples. They are trained in a minimax game: min_G "
        "max_D V(D,G) = E[log D(x)] + E[log(1 - D(G(z)))]"
    ),
}

QUERIES = [
    "Explain gradient descent and its update rule.",
    "How do CNNs reduce dimensionality?",
    "Why do RNNs suffer from vanishing gradients?",
    "What is dropout and why is it useful?",
    "Write the formula for batch normalization.",
    "Explain the attention mechanism in transformers.",
    "When is cross-entropy loss used?",
    "How can we prevent overfitting?",
    "What are autoencoders used for?",
    "What is the objective function of GANs?"
]

# These labels refer to the short notes alone, independently of generated answers.
CHECKS = [
    {"query": "Explain gradient descent and its update rule.", "relevant_ids": ["gradient"]},
    {"query": "How do CNNs reduce dimensionality?", "relevant_ids": ["cnn"]},
    {"query": "How can we prevent overfitting?", "relevant_ids": ["dropout", "overfitting"]},
]


def build_retriever(mode, corpus):
    if mode == "hybrid":
        return HybridRetriever(list(corpus.values()))
    dense = Retriever()
    # Both modes must index the same passages, without splitting them again.
    size = max(len(passage.split()) for passage in corpus.values())
    dense.add_documents(list(corpus.values()), ids=list(corpus), chunk_size=size, overlap=0)
    return dense


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--evaluate", action="store_true", help="Score retrieval on labeled notes")
    args = parser.parse_args(argv)

    corpus = NOTES.copy()
    if not args.evaluate:
        sample = Path(__file__).with_name("sample_text.txt").read_text(encoding="utf-8")
        for i, passage in enumerate(chunk_text(sample, chunk_size=100, overlap=15)):
            corpus[f"sample-{i}"] = passage

    retriever = build_retriever(args.retriever, corpus)
    if args.evaluate:
        report = Evaluation(retriever, None, CHECKS, corpus=corpus).evaluate(k=2)
        print(json.dumps(report, indent=2))
        return

    generator = Generator()
    for query in QUERIES:
        passages = retriever.retrieve(query, 2)
        print("\nQuery:", query)
        for passage, score in passages:
            print(f"Retrieved ({score:.4f}): {passage}")
        print("Answer:", generator.generate(query, passages))


if __name__ == "__main__":
    main()
