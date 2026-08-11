import os
import re
import math
from collections import Counter


class SimpleRAG:

    def __init__(self, knowledge_base_path="knowledge_base"):

        self.knowledge_base_path = knowledge_base_path

        self.documents = []

        self.load_documents()


    # -----------------------------------------------------
    # Load Knowledge Base
    # -----------------------------------------------------

    def load_documents(self):

        if not os.path.exists(self.knowledge_base_path):
            os.makedirs(self.knowledge_base_path)

        for filename in os.listdir(self.knowledge_base_path):

            if filename.endswith(".txt"):

                file_path = os.path.join(
                    self.knowledge_base_path,
                    filename
                )

                with open(
                    file_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    text = file.read()

                self.documents.append({
                    "filename": filename,
                    "text": text
                })


    # -----------------------------------------------------
    # Tokenizer
    # -----------------------------------------------------

    def tokenize(self, text):

        return re.findall(
            r"\b[a-zA-Z]{3,}\b",
            text.lower()
        )


    # -----------------------------------------------------
    # Similarity
    # -----------------------------------------------------

    def similarity(self, query, document):

        query_words = Counter(
            self.tokenize(query)
        )

        document_words = Counter(
            self.tokenize(document)
        )

        score = 0

        for word in query_words:

            if word in document_words:

                score += (
                    query_words[word]
                    *
                    document_words[word]
                )

        return score


    # -----------------------------------------------------
    # Retrieve
    # -----------------------------------------------------

    def retrieve(self, query, top_k=3):

        results = []

        for document in self.documents:

            score = self.similarity(
                query,
                document["text"]
            )

            results.append({
                "filename": document["filename"],
                "text": document["text"],
                "score": score
            })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return results[:top_k]


    # -----------------------------------------------------
    # Generate RAG Response
    # -----------------------------------------------------

    def answer(self, query):

        retrieved_documents = self.retrieve(query)

        if not retrieved_documents:

            return (
                "No information was found "
                "in the knowledge base."
            ), []


        useful_documents = [
            doc for doc in retrieved_documents
            if doc["score"] > 0
        ]

        if not useful_documents:

            return (
                "I could not find relevant information "
                "in the plant disease knowledge base."
            ), retrieved_documents


        answer_parts = []

        for doc in useful_documents:

            answer_parts.append(
                doc["text"]
            )

        answer = "\n\n".join(answer_parts)

        return answer, retrieved_documents